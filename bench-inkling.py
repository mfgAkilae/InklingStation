#!/usr/bin/env python3
"""Coding and agent benchmark harness for Inkling 2 Mini on llama-server (b12905+).

Measures the four workloads that matter most for local agentic coding:
1. Sanity and repetition-loop check (catches wrong GGUF layout or outdated builds immediately)
2. Short code generation (greedy vs. Inkling default sampling T=1.0, top_p=1.0)
3. Code edit / refactoring (measures real ngram-mod + DFlash2/DSpark draft acceptance on edits)
4. Cold prefill + warm prefix-cache tool turn (16K/32K/64K context + follow-up turn)

Usage:
  python bench-inkling.py --label rtx5090-q4xl-dflash2 --ctx-probe 32768
  python bench-inkling.py --label rx6800xt-iq3-dflash2 --ctx-probe 16384
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from inkling_station import metrics as mparser

CODE_EDIT_SOURCE = """\
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CacheBlock:
    block_id: int
    tokens: int
    pinned: bool = False
    hits: int = 0


class PrefixPool:
    def __init__(self, capacity_tokens: int) -> None:
        self.capacity_tokens = capacity_tokens
        self._blocks: dict[int, CacheBlock] = {}

    def used_tokens(self) -> int:
        return sum(b.tokens for b in self._blocks.values())

    def insert(self, block: CacheBlock) -> bool:
        if block.tokens > self.capacity_tokens:
            return False
        while self.used_tokens() + block.tokens > self.capacity_tokens:
            victim = self._pick_victim()
            if victim is None:
                return False
            del self._blocks[victim]
        self._blocks[block.block_id] = block
        return True

    def _pick_victim(self) -> int | None:
        candidates = [b for b in self._blocks.values() if not b.pinned]
        if not candidates:
            return None
        candidates.sort(key=lambda b: (b.hits, b.block_id))
        return candidates[0].block_id

    def touch(self, block_id: int) -> CacheBlock | None:
        blk = self._blocks.get(block_id)
        if blk is None:
            return None
        updated = CacheBlock(blk.block_id, blk.tokens, blk.pinned, blk.hits + 1)
        self._blocks[block_id] = updated
        return updated
"""


def fetch_metrics(base: str) -> dict:
    with urllib.request.urlopen(base + "/metrics", timeout=10) as resp:
        text = resp.read().decode("utf-8", "replace")
    return mparser.extract(mparser.parse_prometheus(text))


def make_code_context(approx_tokens: int) -> str:
    """Generate deterministic code-like long context (~4 chars/token)."""
    block = (
        "def compute_window_score_{i}(entries: list[dict], threshold: float = 0.75) -> dict:\n"
        "    matched = [e['id'] for e in entries if e.get('score', 0.0) >= threshold]\n"
        "    total_weight = sum(float(e.get('weight', 1.0)) for e in entries if e['id'] in matched)\n"
        "    return {{'module': {i}, 'count': len(matched), 'weight': round(total_weight, 4)}}\n\n"
    )
    target_chars = approx_tokens * 4
    chunks: list[str] = []
    size = 0
    idx = 0
    while size < target_chars:
        part = block.format(i=idx)
        chunks.append(part)
        size += len(part)
        idx += 1
    chunks.append("TARGET_SENTINEL_VALUE = 'INKLING-STATION-OK-42'\n")
    return "".join(chunks)


def stream_chat(base: str, model: str, messages: list[dict], *, max_tokens: int,
                temperature: float, top_p: float = 1.0, reasoning_effort: str = "low") -> dict:
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "reasoning_effort": reasoning_effort,
    }
    m0 = fetch_metrics(base)
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    content = []
    reasoning = []
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    if t_first is None:
                        t_first = time.monotonic()
                    reasoning.append(delta.get("reasoning_content") or delta.get("reasoning"))
                if delta.get("content"):
                    if t_first is None:
                        t_first = time.monotonic()
                    content.append(delta["content"])
    t_end = time.monotonic()
    m1 = fetch_metrics(base)

    gen = max(0.0, m1["generation_tokens"] - m0["generation_tokens"])
    if usage and usage.get("completion_tokens"):
        gen = float(usage["completion_tokens"])
    prompt_new = max(0.0, m1["prompt_tokens_processed"] - m0["prompt_tokens_processed"])
    prompt_cached = max(0.0, m1["prompt_tokens_cached"] - m0["prompt_tokens_cached"])
    drafts = max(0.0, m1["drafts"] - m0["drafts"])
    draft_tok = max(0.0, m1["draft_tokens"] - m0["draft_tokens"])
    acc_tok = max(0.0, m1["accepted_tokens"] - m0["accepted_tokens"])
    ttft = (t_first or t_end) - t0
    decode_s = max(0.001, t_end - (t_first or t0))
    answer = "".join(content)

    # Simple gibberish/repetition-loop detector (catches wrong GGUF layouts or old llama.cpp builds)
    repeated_loop = bool(re.search(r"(.{12,})\1{4,}", answer))

    return {
        "prompt_new": int(round(prompt_new)),
        "prompt_cached": int(round(prompt_cached)),
        "completion_tokens": int(round(gen)),
        "ttft_s": round(ttft, 3),
        "total_s": round(t_end - t0, 2),
        "prefill_tok_s": round(prompt_new / ttft, 1) if ttft > 0.01 and prompt_new > 0 else None,
        "decode_tok_s": round(gen / decode_s, 1) if gen > 0 else None,
        "gross_tok_s": round(gen / max(0.001, t_end - t0), 1) if gen > 0 else None,
        "draft_acceptance": round(acc_tok / draft_tok, 3) if draft_tok > 0 else None,
        "tokens_per_round": round(1.0 + acc_tok / drafts, 2) if drafts > 0 else None,
        "loop_warning": repeated_loop,
        "answer_head": answer[:140].replace("\n", " "),
        "answer_full": answer,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark harness for Inkling 2 Mini on llama-server")
    ap.add_argument("--base", default="http://127.0.0.1:8001", help="Base URL of llama-server")
    ap.add_argument("--model", default="inkling-2-mini", help="Model ID")
    ap.add_argument("--label", default="inkling-run", help="Benchmark run label")
    ap.add_argument("--ctx-probe", type=int, default=16384, help="Token size for cold/warm prefill probe")
    ap.add_argument("--effort", default="none", help="reasoning_effort for speed probes (default: none)")
    ap.add_argument("--out", default="", help="Output JSON path (default: logs/bench-<label>.json)")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else Path("logs") / f"bench-{args.label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []

    def record(name: str, rep: dict) -> dict:
        row = {"test": name, **{k: v for k, v in rep.items() if k != "answer_full"}}
        results.append(row)
        print(f"[{name:18s}] prompt={row['prompt_new']}+{row['prompt_cached']}c  out={row['completion_tokens']}  "
              f"TTFT={row['ttft_s']}s  prefill={row['prefill_tok_s']}  decode={row['decode_tok_s']} tok/s  "
              f"tpr={row['tokens_per_round']}  loop={row['loop_warning']}", flush=True)
        return rep

    print(f"=== Inkling 2 Mini Benchmark ({args.label}) against {args.base}", flush=True)

    # 1. Warmup + sanity check
    sanity = stream_chat(
        args.base, args.model,
        [{"role": "user", "content": "Reply with exactly: OK-INKLING-2-MINI"}],
        max_tokens=32, temperature=0.0, reasoning_effort="none",
    )
    if "OK-INKLING" not in sanity["answer_full"] or sanity["loop_warning"]:
        print(f"WARNING: sanity check unexpected: {sanity['answer_head']!r}", flush=True)

    # 2. Short code generation (greedy vs default sampling)
    short_prompt = (
        "Write a self-contained Python module implementing an LRU+LFU hybrid cache with TTL expiry, "
        "type hints, and 5 unit tests using unittest. Output clean code only."
    )
    record("short-code-greedy", stream_chat(
        args.base, args.model, [{"role": "user", "content": short_prompt}],
        max_tokens=512, temperature=0.0, reasoning_effort=args.effort,
    ))
    record("short-code-t1", stream_chat(
        args.base, args.model, [{"role": "user", "content": short_prompt}],
        max_tokens=512, temperature=1.0, top_p=1.0, reasoning_effort=args.effort,
    ))

    # 3. Code edit / refactoring (measures ngram-mod + DFlash2/DSpark speedup on edits)
    edit_prompt = (
        "Refactor the following Python code to add thread-safety with threading.RLock and a stats() method "
        "returning hit_rate and eviction_count. Preserve all existing methods and signatures and print the full updated file:\n\n"
        f"```python\n{CODE_EDIT_SOURCE}```"
    )
    record("code-edit-refactor", stream_chat(
        args.base, args.model, [{"role": "user", "content": edit_prompt}],
        max_tokens=600, temperature=0.0, reasoning_effort=args.effort,
    ))

    # 4. Cold prefill + warm tool-turn reuse (SWA-1024 + prefix checkpoint test)
    if args.ctx_probe > 0:
        big_code = make_code_context(args.ctx_probe)
        sys_msg = {"role": "system", "content": "You are a precise code analysis assistant."}
        user_1 = {"role": "user", "content": f"Index this repository snapshot and return ONLY the value of TARGET_SENTINEL_VALUE:\n\n{big_code}"}
        cold = record(f"cold-{args.ctx_probe // 1024}k", stream_chat(
            args.base, args.model, [sys_msg, user_1],
            max_tokens=96, temperature=0.0, reasoning_effort="none",
        ))
        # Follow-up turn sharing the exact prefix plus a short tool-style follow-up
        warm_msgs = [
            sys_msg,
            user_1,
            {"role": "assistant", "content": cold["answer_full"] or "INKLING-STATION-OK-42"},
            {"role": "user", "content": "Now write a 25-line Python helper that aggregates the return dicts of compute_window_score_0..9."},
        ]
        record(f"warm-turn-{args.ctx_probe // 1024}k", stream_chat(
            args.base, args.model, warm_msgs,
            max_tokens=384, temperature=0.0, reasoning_effort=args.effort,
        ))

    payload = {
        "label": args.label,
        "model": args.model,
        "base": args.base,
        "ctx_probe": args.ctx_probe,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_path = out_path.with_suffix(".md")
    lines = [
        f"# Inkling 2 Mini Benchmark - {args.label}",
        "",
        f"Timestamp: `{payload['timestamp']}` · Server: `{args.base}` · Model: `{args.model}`",
        "",
        "| Test | Prompt (new + cached) | Output | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Tok/round | Acceptance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        acc = "-" if r["draft_acceptance"] is None else f"{r['draft_acceptance'] * 100:.0f} %"
        tpr = "-" if r["tokens_per_round"] is None else f"{r['tokens_per_round']:.2f}x"
        pf = "-" if r["prefill_tok_s"] is None else f"{r['prefill_tok_s']:.1f}"
        dec = "-" if r["decode_tok_s"] is None else f"{r['decode_tok_s']:.1f}"
        lines.append(
            f"| {r['test']} | {r['prompt_new']} + {r['prompt_cached']} | {r['completion_tokens']} "
            f"| {r['ttft_s']} | {pf} | {dec} | {tpr} | {acc} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"=== Saved: {out_path} and {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
