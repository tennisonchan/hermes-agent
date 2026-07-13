from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Protocol

from .config import InterpreterConfig
from .models import CandidateItem, MeetingPacket, SourceRef
from .normalizer import normalize_text


class CandidateInterpreter(Protocol):
    def interpret(self, packet: MeetingPacket) -> list[CandidateItem]:
        ...


class LLMInterpreter:
    def __init__(
        self,
        config: InterpreterConfig,
        *,
        model: str | None = None,
        provider: str | None = None,
        runner=subprocess.run,
    ):
        self.config = config
        self.model = model or config.model
        self.provider = provider or config.provider
        self.runner = runner

    def interpret(self, packet: MeetingPacket) -> list[CandidateItem]:
        prompt = build_interpreter_prompt(packet, max_chars=self.config.max_transcript_chars)
        command = [sys.executable, "-m", "hermes_cli.intelligence.interpreter_worker"]
        if self.model:
            command.extend(["--model", self.model])
        if self.provider:
            command.extend(["--provider", self.provider])
        env = os.environ.copy()
        env.pop("HERMES_KANBAN_TASK", None)
        completed = self.runner(command, input=prompt, capture_output=True, text=True, timeout=300, env=env)
        if completed.returncode != 0:
            raise RuntimeError((completed.stderr or completed.stdout or "Hermes interpreter failed").strip())
        return parse_interpreter_response(completed.stdout, packet)


def build_interpreter_prompt(packet: MeetingPacket, *, max_chars: int) -> str:
    transcript = "\n".join(
        f"[{idx}] {block.speaker or 'speaker'}"
        f"{f' @{block.start_seconds:g}s' if block.start_seconds is not None else ''}: {block.text}"
        for idx, block in enumerate(packet.transcript_blocks)
    )
    notes = "\n".join(f"[note:{idx}] {block.text}" for idx, block in enumerate(packet.note_blocks))
    content = (notes + "\n\n" + transcript).strip()
    if len(content) > max_chars:
        content = content[:max_chars] + "\n[TRUNCATED]"
    return (
        "Extract candidate work from this meeting. Return strict JSON only with an "
        "object containing an `items` array. Each item must have: stable_id, kind "
        "(action_item|bug|feature_request|decision|context|reminder), title, summary, "
        "reason, confidence (low|medium|high), sensitivity (normal|possibly_sensitive|private), "
        "and source_refs. Each source ref must include provider, external_id, and when possible "
        "timestamp or span. Do not invent acceptance criteria or implementation plans unless the "
        "meeting explicitly contains them.\n\n"
        f"Provider: {packet.provider}\n"
        f"External ID: {packet.external_id}\n"
        f"Source URL: {packet.source_url or ''}\n"
        f"Title: {packet.title}\n\n"
        f"{content}\n"
    )


def parse_interpreter_response(text: str, packet: MeetingPacket) -> list[CandidateItem]:
    raw = _loads_json_object(text)
    items = raw.get("items") if isinstance(raw, dict) else []
    if not isinstance(items, list):
        return []
    parsed = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        title = normalize_text(item.get("title"))
        summary = normalize_text(item.get("summary"))
        if not title or not summary:
            continue
        refs = _parse_refs(item.get("source_refs"), packet)
        parsed.append(
            CandidateItem(
                kind=_coerce_choice(
                    item.get("kind"),
                    {"action_item", "bug", "feature_request", "decision", "context", "reminder"},
                    "action_item",
                ),
                title=title,
                summary=summary,
                reason=normalize_text(item.get("reason")) or "Mentioned in meeting.",
                source_refs=refs,
                confidence=_coerce_choice(item.get("confidence"), {"low", "medium", "high"}, "medium"),
                sensitivity=_coerce_choice(item.get("sensitivity"), {"normal", "possibly_sensitive", "private"}, "normal"),
                stable_id=normalize_text(item.get("stable_id")) or f"item-{idx}",
            )
        )
    return parsed


def _loads_json_object(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end >= start:
        stripped = stripped[start : end + 1]
    value = json.loads(stripped)
    return value if isinstance(value, dict) else {}


def _parse_refs(raw_refs: object, packet: MeetingPacket) -> tuple[SourceRef, ...]:
    refs = []
    if isinstance(raw_refs, list):
        for item in raw_refs:
            if not isinstance(item, dict):
                continue
            refs.append(
                SourceRef(
                    provider=normalize_text(item.get("provider")) or packet.provider,
                    external_id=normalize_text(item.get("external_id")) or packet.external_id,
                    timestamp=_coerce_float(item.get("timestamp")),
                    span=normalize_text(item.get("span")) or None,
                    url=normalize_text(item.get("url")) or packet.source_url,
                )
            )
    if not refs:
        refs.append(SourceRef(provider=packet.provider, external_id=packet.external_id, url=packet.source_url))
    return tuple(refs)


def _coerce_float(value: object) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_choice(value: object, allowed: set[str], default: str) -> str:
    text = normalize_text(value).lower()
    return text if text in allowed else default
