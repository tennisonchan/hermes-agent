from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from hermes_cli.config import load_config


@dataclass(frozen=True)
class IntelligenceLinearConfig:
    team_key: str | None = None
    project_name: str | None = None
    state_name: str = "Triage"
    issue_label_names: tuple[str, ...] = ("hermes-intelligence",)


@dataclass(frozen=True)
class IntelligenceSlackConfig:
    channel: str | None = None
    review_before_linear: bool = False


@dataclass(frozen=True)
class InterpreterConfig:
    provider: str | None = None
    model: str | None = None
    max_transcript_chars: int = 120000
    temperature: float = 0.0
    force_reinterpret: bool = False


@dataclass(frozen=True)
class SourceConfig:
    enabled: bool = False
    base_url: str | None = None


@dataclass(frozen=True)
class IntelligenceConfig:
    enabled: bool = False
    poll_interval_seconds: int = 600
    default_sources: tuple[str, ...] = ("granola", "grain")
    participant_emails: tuple[str, ...] = ()
    create_linear: bool = False
    linear: IntelligenceLinearConfig = IntelligenceLinearConfig()
    slack: IntelligenceSlackConfig = IntelligenceSlackConfig()
    interpreter: InterpreterConfig = InterpreterConfig()
    sources: dict[str, SourceConfig] | None = None

    def source_config(self, name: str) -> SourceConfig:
        return (self.sources or {}).get(name, SourceConfig())


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _as_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _as_identifier(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).upper()
    return str(value).strip() or None


def _as_str_tuple(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return default
    normalized = tuple(str(item).strip() for item in values if str(item).strip())
    return normalized or default


def _as_email_tuple(value: Any) -> tuple[str, ...]:
    values = _as_str_tuple(value, ())
    return tuple(dict.fromkeys(item.casefold() for item in values))


def load_intelligence_config(raw_config: dict[str, Any] | None = None) -> IntelligenceConfig:
    cfg = raw_config if raw_config is not None else load_config()
    raw = cfg.get("intelligence") if isinstance(cfg, dict) else {}
    raw = raw if isinstance(raw, dict) else {}

    raw_linear = raw.get("linear") if isinstance(raw.get("linear"), dict) else {}
    linear = IntelligenceLinearConfig(
        team_key=_as_identifier(raw_linear.get("team_key")),
        project_name=str(raw_linear.get("project_name")).strip() if raw_linear.get("project_name") else None,
        state_name=str(raw_linear.get("state_name") or "Triage").strip() or "Triage",
        issue_label_names=_as_str_tuple(raw_linear.get("issue_label_names"), ("hermes-intelligence",)),
    )

    raw_slack = raw.get("slack") if isinstance(raw.get("slack"), dict) else {}
    slack = IntelligenceSlackConfig(
        channel=str(raw_slack.get("channel")).strip() if raw_slack.get("channel") else None,
        review_before_linear=_as_bool(raw_slack.get("review_before_linear"), False),
    )

    raw_interpreter = raw.get("interpreter") if isinstance(raw.get("interpreter"), dict) else {}
    interpreter = InterpreterConfig(
        provider=str(raw_interpreter.get("provider")).strip() if raw_interpreter.get("provider") else None,
        model=str(raw_interpreter.get("model")).strip() if raw_interpreter.get("model") else None,
        max_transcript_chars=_as_int(raw_interpreter.get("max_transcript_chars"), 120000),
        temperature=float(raw_interpreter.get("temperature") or 0),
        force_reinterpret=_as_bool(raw_interpreter.get("force_reinterpret"), False),
    )

    raw_sources = raw.get("sources") if isinstance(raw.get("sources"), dict) else {}
    sources = {}
    for name in ("granola", "grain"):
        item = raw_sources.get(name) if isinstance(raw_sources.get(name), dict) else {}
        env_base = os.getenv(f"{name.upper()}_API_BASE_URL", "").strip() or None
        sources[name] = SourceConfig(
            enabled=_as_bool(item.get("enabled"), False),
            base_url=str(item.get("base_url")).strip() if item.get("base_url") else env_base,
        )

    return IntelligenceConfig(
        enabled=_as_bool(raw.get("enabled"), False),
        poll_interval_seconds=_as_int(raw.get("poll_interval_seconds"), 600),
        default_sources=_as_str_tuple(raw.get("default_sources"), ("granola", "grain")),
        participant_emails=_as_email_tuple(raw.get("participant_emails")),
        create_linear=_as_bool(raw.get("create_linear"), False),
        linear=linear,
        slack=slack,
        interpreter=interpreter,
        sources=sources,
    )
