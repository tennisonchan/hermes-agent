from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from hermes_cli.intelligence.config import IntelligenceSlackConfig
from hermes_cli.intelligence.models import PlannedLinearIssue, SinkWrite


SLACK_API_URL = "https://slack.com/api"
APPROVE_ACTION_ID = "hermes_intelligence_approve"
EDIT_ACTION_ID = "hermes_intelligence_edit"
REJECT_ACTION_ID = "hermes_intelligence_reject"
EDIT_MODAL_CALLBACK_ID = "hermes_intelligence_edit_modal"
SANITIZED_MESSAGE = "Hermes removed this meeting candidate because it contained sensitive credential material."
MAX_SOURCE_URL_LENGTH = 800


class SlackReviewSink:
    def __init__(
        self,
        config: IntelligenceSlackConfig,
        *,
        bot_token: str | None = None,
        transport: Any | None = None,
    ):
        self.config = config
        self.bot_token = bot_token or os.getenv("SLACK_BOT_TOKEN", "")
        self.transport = transport or _post_slack_api

    def post_review(self, plan: PlannedLinearIssue) -> SinkWrite:
        if not self.config.channel:
            raise RuntimeError("intelligence.slack.channel is required for Slack review")
        payload = {
            "channel": self.config.channel,
            "text": f"Hermes meeting candidate: {plan.title}",
            "blocks": build_review_blocks(plan),
            "unfurl_links": False,
            "unfurl_media": False,
        }
        data = self.transport(self.bot_token, "chat.postMessage", payload)
        channel = str(data.get("channel") or self.config.channel)
        ts = str(data.get("ts") or "")
        if not ts:
            raise RuntimeError("Slack chat.postMessage did not return a message timestamp")
        return SinkWrite(
            sink="slack_review",
            candidate_key=plan.candidate_key,
            external_id=f"{channel}:{ts}",
            external_url=f"https://slack.com/app_redirect?channel={channel}&message_ts={ts}",
            status="created",
        )

    def sanitize_message(self, external_id: str) -> None:
        channel, separator, ts = str(external_id).partition(":")
        if not separator or not channel or not ts:
            raise ValueError("Slack review external_id must be channel:timestamp")
        try:
            self.transport(
                self.bot_token,
                "chat.update",
                {
                    "channel": channel,
                    "ts": ts,
                    "text": SANITIZED_MESSAGE,
                    "blocks": [
                        {
                            "type": "context",
                            "elements": [{"type": "mrkdwn", "text": SANITIZED_MESSAGE}],
                        }
                    ],
                },
            )
        except RuntimeError as exc:
            if "message_not_found" not in str(exc):
                raise


def build_review_blocks(plan: PlannedLinearIssue) -> list[dict[str, Any]]:
    candidate = plan.candidate
    summary = _truncate(candidate.summary, 900)
    reason = _truncate(candidate.reason, 700)
    body = (
        f"{_recording_source_line(plan)}\n"
        f"*{_escape(plan.title)}*\n"
        f"*Kind:* `{candidate.kind}`  *Confidence:* `{candidate.confidence}`  "
        f"*Sensitivity:* `{candidate.sensitivity}`\n"
        f"*Summary:* {_escape(summary)}\n"
        f"*Reason:* {_escape(reason)}"
    )
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": body}},
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Approve"},
                    "style": "primary",
                    "action_id": APPROVE_ACTION_ID,
                    "value": plan.candidate_key,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Edit"},
                    "action_id": EDIT_ACTION_ID,
                    "value": plan.candidate_key,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Reject"},
                    "style": "danger",
                    "action_id": REJECT_ACTION_ID,
                    "value": plan.candidate_key,
                },
            ],
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": f"Create when ready: `hermes intelligence approve {plan.candidate_key}`",
                }
            ],
        },
    ]


def _recording_source_line(plan: PlannedLinearIssue) -> str:
    source_url = _safe_slack_url(plan.source_url)
    meeting_title = _escape_link_label(plan.meeting_title or "Untitled meeting")
    if source_url:
        return f"*Recording:* <{source_url}|{meeting_title}>"
    provider = _escape_source_reference(plan.source_provider or "unknown")
    external_id = _escape_source_reference(plan.source_external_id or "unknown")
    return (
        f"*Recording:* {_escape(plan.meeting_title or 'Untitled meeting')} "
        f"({provider}:{external_id}; link unavailable)"
    )


def _safe_slack_url(value: str | None) -> str | None:
    text = str(value or "").strip()
    parsed = urllib.parse.urlsplit(text)
    if len(text) > MAX_SOURCE_URL_LENGTH or parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return text.replace("<", "%3C").replace(">", "%3E").replace("|", "%7C")


def _escape_source_reference(value: str) -> str:
    return _escape(value).replace("`", "'")


def build_edit_modal(review, *, channel: str, ts: str) -> dict[str, Any]:
    candidate = review.plan.candidate
    metadata = {
        "candidate_key": review.candidate_key,
        "channel": channel,
        "ts": ts,
    }
    return {
        "type": "modal",
        "callback_id": EDIT_MODAL_CALLBACK_ID,
        "private_metadata": json.dumps(metadata, sort_keys=True),
        "title": {"type": "plain_text", "text": "Edit meeting task"},
        "submit": {"type": "plain_text", "text": "Save"},
        "close": {"type": "plain_text", "text": "Cancel"},
        "blocks": [
            _edit_input("title", "Title", review.plan.title, max_length=200),
            _edit_input("summary", "Summary", candidate.summary, multiline=True),
            _edit_input("reason", "Why this is a task", candidate.reason, multiline=True),
        ],
    }


def parse_edit_submission(view: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    try:
        metadata = json.loads(view.get("private_metadata") or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("Slack edit modal metadata is invalid") from exc
    values = view.get("state", {}).get("values", {})
    fields = {}
    for name in ("title", "summary", "reason"):
        fields[name] = str(values.get(name, {}).get("value", {}).get("value") or "").strip()
    return metadata, fields


def build_resolved_blocks(
    message: dict[str, Any],
    status: str,
    *,
    link_url: str | None = None,
    link_label: str | None = None,
) -> list[dict[str, Any]]:
    blocks = [block for block in message.get("blocks", []) if block.get("type") == "section"]
    if not blocks:
        blocks = [
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "Hermes meeting candidate"},
            }
        ]
    rendered_status = _escape(status)
    safe_url = _safe_slack_url(link_url)
    if safe_url and link_label:
        rendered_status = f"{rendered_status} <{safe_url}|{_escape_link_label(link_label)}>"
    elif link_label:
        rendered_status = f"{rendered_status} {_escape(link_label)}"
    return blocks + [
        {
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": rendered_status}],
        }
    ]


def _edit_input(
    block_id: str,
    label: str,
    initial_value: str,
    *,
    multiline: bool = False,
    max_length: int = 3000,
) -> dict[str, Any]:
    return {
        "type": "input",
        "block_id": block_id,
        "label": {"type": "plain_text", "text": label},
        "element": {
            "type": "plain_text_input",
            "action_id": "value",
            "initial_value": _truncate(initial_value, max_length),
            "multiline": multiline,
            "max_length": max_length,
        },
    }


def _post_slack_api(bot_token: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not bot_token:
        raise RuntimeError("SLACK_BOT_TOKEN is required for Slack review")
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(f"{SLACK_API_URL}/{method}", data=body, method="POST")
    request.add_header("Authorization", f"Bearer {bot_token}")
    request.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed Slack HTTPS endpoint.
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Slack API returned HTTP {exc.code}: {text[:300]}") from exc
    if not data.get("ok"):
        raise RuntimeError(f"Slack API {method} failed: {data.get('error') or 'unknown_error'}")
    return data


def _escape(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_link_label(value: str) -> str:
    return _escape(value).replace("|", "&#124;")


def _truncate(value: str, limit: int) -> str:
    text = value.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."
