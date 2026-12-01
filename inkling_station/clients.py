"""Idempotente Registrierung von Inkling 2 Mini in OpenCode und Pi (und damit T3 Code).

Beide Writer schreiben atomar mit Readback und legen vor der ersten Aenderung ein Backup an.
Inkling 2 Mini unterstuetzt laut chat_template.jinja alle 7 Stufen:
none, minimal, low, medium, high, xhigh, max (keine 'developer'-Rolle).
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

from .config import MODEL_ID, OUTPUT_LIMIT, VALID_REASONING_EFFORTS

PROVIDER_ID = "inkling-amd"
PROVIDER_NAME = "Inkling Station (RX 6800 XT)"
MODEL_SLUG = f"{PROVIDER_ID}/{MODEL_ID}"
PLACEHOLDERS = {"EMPTY", "dummy", "not-needed", "lm-studio", "ollama", "local"}
_CREDENTIAL_KEY = re.compile(
    r"(?:x[-_])?api[_-]?key|password|secret|token|(?:auth|access|refresh|id)[_-]?token|"
    r"client[_-]?secret|private[_-]?key|authorization|cookies?|set[-_]cookies?",
    re.I,
)


def model_name(context: int, variant: str = "") -> str:
    label = f"Inkling 2 Mini {variant}".strip()
    return f"{label} - {context // 1024}K (RX 6800 XT)"


def opencode_path() -> Path:
    profile = os.environ.get("USERPROFILE") or str(Path.home())
    return Path(profile) / ".config" / "opencode" / "opencode.json"


def pi_path() -> Path:
    agent_dir = os.environ.get("PI_CODING_AGENT_DIR")
    if agent_dir:
        return Path(agent_dir) / "models.json"
    profile = os.environ.get("USERPROFILE") or str(Path.home())
    return Path(profile) / ".pi" / "agent" / "models.json"


def has_plaintext_credential(value) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if _CREDENTIAL_KEY.fullmatch(key) and isinstance(item, str) and item \
                    and not item.startswith(("{env:", "{file:")) and item not in PLACEHOLDERS:
                return True
            if has_plaintext_credential(item):
                return True
    if isinstance(value, list):
        return any(has_plaintext_credential(item) for item in value)
    return False


def _load(path: Path) -> tuple[dict, str]:
    if not path.exists():
        return {}, ""
    text = path.read_text(encoding="utf-8-sig")
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: Root muss ein JSON-Objekt sein")
    return value, text


def _child(parent: dict, key: str) -> dict:
    value = parent.get(key)
    if value is None:
        value = {}
        parent[key] = value
    if not isinstance(value, dict):
        raise ValueError(f"'{key}' muss ein JSON-Objekt sein")
    return value


def _write(path: Path, original_text: str, updated: dict, trailing_newline: bool) -> str | None:
    backup = None
    if original_text:
        backup_path = path.with_name(f"{path.name}.bak-inkling-{datetime.now():%Y%m%d}")
        if not backup_path.exists():
            backup_path.write_text(original_text, encoding="utf-8", newline="")
            backup = str(backup_path)
    rendered = json.dumps(updated, ensure_ascii=False, indent=2) + ("\n" if trailing_newline else "")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(rendered)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    if json.loads(path.read_text(encoding="utf-8")) != updated:
        raise RuntimeError(f"{path.name}: Readback stimmt nicht mit geschriebenem JSON ueberein")
    return backup


def apply_opencode(config: dict, base_url: str, context: int, variant: str = "", vision: bool = False) -> dict:
    updated = copy.deepcopy(config)
    provider = _child(_child(updated, "provider"), PROVIDER_ID)
    provider["npm"] = "@ai-sdk/openai-compatible"
    provider["name"] = PROVIDER_NAME
    _child(provider, "options")["baseURL"] = base_url
    entry = _child(_child(provider, "models"), MODEL_ID)
    entry["name"] = model_name(context, variant)
    entry["reasoning"] = True
    _child(entry, "options").setdefault("reasoningEffort", "medium")
    variants = _child(entry, "variants")
    for level in VALID_REASONING_EFFORTS:
        v = _child(variants, level)
        v["reasoningEffort"] = level
        v.pop("disabled", None)
    limit = _child(entry, "limit")
    limit["context"] = context
    if not isinstance(limit.get("output"), int):
        limit["output"] = OUTPUT_LIMIT
    if vision:
        entry["attachment"] = True
    return updated


def apply_pi(config: dict, base_url: str, context: int, variant: str = "", vision: bool = False) -> dict:
    updated = copy.deepcopy(config)
    updated.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
    provider = _child(_child(updated, "providers"), PROVIDER_ID)
    provider["name"] = PROVIDER_NAME
    provider["baseUrl"] = base_url
    provider["api"] = "openai-completions"
    provider.setdefault("apiKey", "local")
    compat = _child(provider, "compat")
    compat["supportsReasoningEffort"] = True
    compat["thinkingFormat"] = "openai"
    compat["supportsDeveloperRole"] = False  # Inkling chat_template kennt nur system/user/assistant/tool
    compat["maxTokensField"] = "max_tokens"
    compat["supportsStore"] = False
    models = provider.get("models")
    if models is None:
        models = []
        provider["models"] = models
    if not isinstance(models, list):
        raise ValueError("'models' muss eine Liste sein")
    entry = next((item for item in models if isinstance(item, dict) and item.get("id") == MODEL_ID), None)
    if entry is None:
        entry = {"id": MODEL_ID}
        models.append(entry)
    entry["name"] = model_name(context, variant)
    entry["reasoning"] = True
    entry["thinkingLevelMap"] = {
        "off": "none",
        "minimal": "minimal",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "xhigh",
        "max": "max",
    }
    entry["input"] = ["text", "image"] if vision else ["text"]
    entry["cost"] = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
    entry["contextWindow"] = context
    entry["maxTokens"] = OUTPUT_LIMIT
    return updated


def sync_all(base_url: str, context: int, variant: str = "", vision: bool = False, write: bool = True) -> dict:
    """Prueft oder schreibt OpenCode- und Pi-Configs im QwenStation-UI-Format."""
    report: dict[str, dict] = {}
    for key, label, path, updater in (
        ("opencode", "OpenCode", opencode_path(), apply_opencode),
        ("pi", "Pi", pi_path(), apply_pi),
    ):
        try:
            exists = path.exists()
            current, raw = _load(path)
            updated = updater(current, base_url, context, variant, vision)
            if updated == current and exists:
                report[key] = {
                    "client": label,
                    "status": "ok",
                    "detail": f"Registered ({context // 1024}K context)",
                    "path": str(path),
                }
            elif not write:
                report[key] = {
                    "client": label,
                    "status": "outdated" if exists else "missing",
                    "detail": "Will be updated on start" if exists else "Will be created on start",
                    "path": str(path),
                }
            else:
                backup = _write(path, raw, updated, trailing_newline=(raw.endswith("\n") if raw else True))
                detail = f"Updated ({context // 1024}K context)"
                if backup:
                    detail += ", backup saved"
                report[key] = {
                    "client": label,
                    "status": "ok",
                    "detail": detail,
                    "path": str(path),
                    "backup": backup,
                }
        except Exception as exc:
            report[key] = {
                "client": label,
                "status": "error",
                "detail": str(exc),
                "path": str(path),
            }
    return report


def register_all(base_url: str, context: int, variant: str = "", vision: bool = False) -> dict:
    return sync_all(base_url, context, variant, vision, write=True)
