"""Prometheus /metrics parser for llama-server (b12905+) -> live speed, prefix cache, spec-decode stats.

Verified against tools/server/server-task.cpp in ggml-org/llama.cpp b12905.
No proxy sits in the request path: all values come directly from server counter deltas.
"""

from __future__ import annotations

import re
import time
from collections import deque

_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    samples: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if not match:
            continue
        name, label_text, value_text = match.groups()
        try:
            value = float(value_text)
        except ValueError:
            continue
        if value != value:  # NaN
            continue
        labels = {key: val.replace('\\"', '"') for key, val in _LABEL.findall(label_text or "")}
        samples.setdefault(name, []).append((labels, value))
    return samples


def _total(samples: dict, *names: str) -> float | None:
    for name in names:
        rows = samples.get(name)
        if rows:
            return sum(value for _, value in rows)
    return None


def _by_label(samples: dict, label: str, *names: str) -> dict[str, float]:
    for name in names:
        rows = samples.get(name)
        if rows:
            out: dict[str, float] = {}
            for labels, value in rows:
                key = labels.get(label, "")
                out[key] = out.get(key, 0.0) + value
            return out
    return {}


COUNTER_KEYS = (
    "prompt_tokens_processed",
    "prompt_tokens_cached",
    "prompt_seconds",
    "generation_tokens",
    "decode_seconds",
    "drafts",
    "draft_tokens",
    "accepted_tokens",
)


def extract(samples: dict) -> dict:
    """Flatten the llama-server --metrics families used by the dashboard."""
    per_pos_raw = _by_label(samples, "position", "llamacpp:spec_decode_num_accepted_tokens_per_pos_total")
    per_pos: dict[int, float] = {}
    for key, value in per_pos_raw.items():
        try:
            per_pos[int(key)] = value
        except ValueError:
            continue

    def number(*names: str) -> float:
        return _total(samples, *names) or 0.0

    # llamacpp:prompt_tokens_total counts newly evaluated prompt tokens only (excluding cache hits).
    prompt_new = number("llamacpp:prompt_tokens_total")
    prompt_cached = number("llamacpp:prompt_tokens_cached_total")
    return {
        "running": number("llamacpp:requests_processing"),
        "waiting": number("llamacpp:requests_deferred"),
        "n_tokens_max": number("llamacpp:n_tokens_max"),
        "prompt_tokens_processed": prompt_new,
        "prompt_tokens_cached": prompt_cached,
        "prompt_tokens_total": prompt_new + prompt_cached,
        "prompt_seconds": number("llamacpp:prompt_seconds_total"),
        "generation_tokens": number("llamacpp:tokens_predicted_total"),
        "decode_seconds": number("llamacpp:tokens_predicted_seconds_total"),
        "prompt_tps_gauge": number("llamacpp:prompt_tokens_seconds"),
        "decode_tps_gauge": number("llamacpp:predicted_tokens_seconds"),
        "drafts": number("llamacpp:spec_decode_num_drafts_total"),
        "draft_tokens": number("llamacpp:spec_decode_num_draft_tokens_total"),
        "accepted_tokens": number("llamacpp:spec_decode_num_accepted_tokens_total"),
        "accepted_per_pos": per_pos,
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator and denominator > 0 else None


class Tracker:
    """Turn successive /metrics snapshots into live rates and per-request rows."""

    SPEED_WINDOW_SECONDS = 3.0

    def __init__(self, max_requests: int = 60, context_limit: int = 65536) -> None:
        self.context_limit = max(1, context_limit)
        self.requests: deque[dict] = deque(maxlen=max_requests)
        self.request_seq = 0
        self._previous: dict | None = None
        self._mark: dict | None = None
        self._was_running = False
        self._window: deque[tuple[float, float]] = deque()
        self._activity = "idle"
        self._activity_since = time.time()
        self._ttft_sum = 0.0
        self._ttft_count = 0
        self.latest: dict | None = None

    def reset(self, context_limit: int | None = None) -> None:
        if context_limit:
            self.context_limit = max(1, context_limit)
        self._previous = None
        self._mark = None
        self._was_running = False
        self._window.clear()
        self._ttft_sum = 0.0
        self._ttft_count = 0
        self.latest = None
        self._set_activity("idle", time.time())

    def _set_activity(self, activity: str, now: float) -> None:
        if activity != self._activity:
            self._activity = activity
            self._activity_since = now

    def update(self, snapshot: dict, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        previous = self._previous
        if previous is not None and any(
            snapshot[k] < previous[k] for k in COUNTER_KEYS if k in snapshot and k in previous
        ):
            previous = None
            self._window.clear()
            self._was_running = False
            self._ttft_sum = 0.0
            self._ttft_count = 0
        if previous is None or self._mark is None:
            self._mark = dict(snapshot)

        self._window.append((now, snapshot["generation_tokens"]))
        while len(self._window) > 2 and now - self._window[0][0] > self.SPEED_WINDOW_SECONDS:
            self._window.popleft()
        oldest_time, oldest_tokens = self._window[0]
        span = now - oldest_time
        speed = (snapshot["generation_tokens"] - oldest_tokens) / span if span > 0 else 0.0
        generated = snapshot["generation_tokens"] - previous["generation_tokens"] if previous else 0.0

        running = snapshot["running"] > 0
        if running:
            self._set_activity("decode" if generated > 0 or speed > 0 else "prefill", now)
        else:
            self._set_activity("idle", now)

        gen_delta_mark = snapshot["generation_tokens"] - self._mark["generation_tokens"]
        prompt_delta_mark = snapshot["prompt_tokens_total"] - self._mark["prompt_tokens_total"]
        if (self._was_running and not running and (gen_delta_mark > 0 or prompt_delta_mark > 0)) or (
            not running and not self._was_running and gen_delta_mark > 0 and previous is not None
        ):
            self._record_request(snapshot, now)
            self._mark = dict(snapshot)

        self._was_running = running
        self._previous = dict(snapshot)

        kv_est = min(1.0, snapshot["n_tokens_max"] / self.context_limit) if self.context_limit else 0.0
        drafts = snapshot["drafts"]
        draft_tokens = snapshot["draft_tokens"]
        accepted = snapshot["accepted_tokens"]
        prompt_total = snapshot["prompt_tokens_total"]
        cached = snapshot["prompt_tokens_cached"]
        per_pos_pct = [
            {"pos": pos, "rate": round(snapshot["accepted_per_pos"][pos] / drafts, 4)}
            for pos in sorted(snapshot["accepted_per_pos"])
        ] if drafts > 0 and snapshot["accepted_per_pos"] else []

        self.latest = {
            "t": round(now, 3),
            "activity": self._activity,
            "activity_since": round(self._activity_since, 3),
            "activity_seconds": round(now - self._activity_since, 1),
            "running": int(snapshot["running"]),
            "waiting": int(snapshot["waiting"]),
            "tps": round(speed, 1),
            "prompt_tps": round(snapshot["prompt_tps_gauge"], 1),
            "decode_tps": round(snapshot["decode_tps_gauge"], 1),
            "kv": round(kv_est, 4),
            "n_tokens_max": int(snapshot["n_tokens_max"]),
            "cache_hit_rate": round(_ratio(cached, prompt_total) or 0.0, 4) if prompt_total > 0 else None,
            "draft_accept_rate": round(_ratio(accepted, draft_tokens) or 0.0, 4) if draft_tokens > 0 else None,
            "tokens_per_round": round(1.0 + accepted / drafts, 2) if drafts > 0 else None,
            "per_pos": per_pos_pct,
        }
        return self.latest

    def _record_request(self, snapshot: dict, now: float) -> None:
        mark = self._mark
        assert mark is not None
        prompt_new = max(0.0, snapshot["prompt_tokens_processed"] - mark["prompt_tokens_processed"])
        cached = max(0.0, snapshot["prompt_tokens_cached"] - mark["prompt_tokens_cached"])
        prompt_total = prompt_new + cached
        output = max(0.0, snapshot["generation_tokens"] - mark["generation_tokens"])
        prefill_s = max(0.0, snapshot["prompt_seconds"] - mark["prompt_seconds"])
        decode_s = max(0.0, snapshot["decode_seconds"] - mark["decode_seconds"])
        drafts = max(0.0, snapshot["drafts"] - mark["drafts"])
        accepted = max(0.0, snapshot["accepted_tokens"] - mark["accepted_tokens"])
        if prefill_s > 0:
            self._ttft_sum += prefill_s
            self._ttft_count += 1
        self.request_seq += 1
        self.requests.append({
            "seq": self.request_seq,
            "t": round(now, 3),
            "count": 1,
            "prompt_tokens": int(round(prompt_total)),
            "prompt_new": int(round(prompt_new)),
            "cached_tokens": int(round(cached)),
            "output_tokens": int(round(output)),
            "ttft_s": round(prefill_s, 2) if prefill_s > 0 else None,
            "prefill_tps": round(prompt_new / prefill_s, 1) if prefill_s > 0 and prompt_new > 0 else None,
            "decode_tps": round(output / decode_s, 1) if decode_s > 0 and output > 0 else None,
            "tokens_per_round": round(1.0 + accepted / drafts, 2) if drafts > 0 else None,
        })

    def totals(self) -> dict | None:
        if self._previous is None:
            return None
        s = self._previous
        drafts = s["drafts"]
        draft_tokens = s["draft_tokens"]
        accepted = s["accepted_tokens"]
        prompt_total = s["prompt_tokens_total"]
        cached = s["prompt_tokens_cached"]
        per_pos_list: list[float] = []
        if drafts > 0 and s["accepted_per_pos"]:
            max_pos = max(s["accepted_per_pos"])
            per_pos_list = [
                round(min(1.0, s["accepted_per_pos"].get(pos, 0.0) / drafts), 4)
                for pos in range(max_pos + 1)
            ]
        prefill_tps_avg = (
            round(s["prompt_tokens_processed"] / s["prompt_seconds"], 1)
            if s["prompt_seconds"] > 0 and s["prompt_tokens_processed"] > 0
            else (round(s["prompt_tps_gauge"], 1) if s["prompt_tps_gauge"] > 0 else None)
        )
        return {
            "requests": self.request_seq,
            "prompt_tokens": int(prompt_total),
            "prompt_tokens_cached": int(cached),
            "generation_tokens": int(s["generation_tokens"]),
            "ttft_avg_s": round(self._ttft_sum / self._ttft_count, 2) if self._ttft_count else None,
            "prefill_tps_avg": prefill_tps_avg,
            "prefix_hit_rate": round(cached / prompt_total, 4) if prompt_total > 0 else None,
            "accept_length": round(1.0 + accepted / drafts, 2) if drafts > 0 else None,
            "accept_rate": round(accepted / draft_tokens, 4) if draft_tokens > 0 else None,
            "accept_per_pos": per_pos_list,
            "deferred": int(s["waiting"]),
            "drafts": int(drafts),
            "draft_tokens": int(draft_tokens),
            "accepted_tokens": int(accepted),
        }
