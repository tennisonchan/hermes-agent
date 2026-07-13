from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from hermes_cli.intelligence.models import SourceRecording, SourceRecordingRef
from hermes_cli.intelligence.normalizer import normalize_text, parse_datetime

from .base import JsonHttpClient, coerce_items


class GrainAdapter:
    source_name = "grain"

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None, client: Any | None = None):
        token = api_key or os.getenv("GRAIN_WORKSPACE_API_KEY", "")
        self.client = client or JsonHttpClient(
            base_url or "https://api.grain.com/_/public-api/v2",
            token,
            default_headers={"Public-Api-Version": "2025-10-31"},
        )

    def list_completed(self, *, since: datetime | None = None, limit: int = 20) -> list[SourceRecordingRef]:
        body: dict[str, Any] = {"include": {"participants": True}}
        if since:
            body["filter"] = {"after_datetime": since.astimezone(timezone.utc).isoformat()}
        payload = self.client.post_json("/recordings", body)
        refs = []
        for item in coerce_items(payload):
            external_id = normalize_text(item.get("id") or item.get("recording_id") or item.get("uuid"))
            if not external_id:
                continue
            completed = parse_datetime(item.get("end_datetime"))
            if completed is None:
                continue
            refs.append(
                SourceRecordingRef(
                    provider=self.source_name,
                    external_id=external_id,
                    completed_at=completed,
                    title=normalize_text(item.get("title") or item.get("name")),
                )
            )
            if len(refs) >= limit:
                break
        return refs

    def fetch(self, ref: SourceRecordingRef) -> SourceRecording:
        payload = self.client.post_json(f"/recordings/{ref.external_id}", {"include": {"participants": True}})
        transcript = self.client.get_json(f"/recordings/{ref.external_id}/transcript.json")
        if isinstance(payload, dict):
            payload = {**payload, "transcript": _transcript_entries(transcript)}
        return SourceRecording(provider=self.source_name, external_id=ref.external_id, raw=payload)


def _transcript_entries(payload: Any) -> list[dict[str, Any]]:
    entries = payload if isinstance(payload, list) else coerce_items(payload)
    normalized = []
    for item in entries:
        text = item.get("text") or item.get("transcript") or item.get("content")
        if not text:
            continue
        normalized.append(
            {
                "text": text,
                "speaker": item.get("speaker") or item.get("speaker_name") or item.get("author"),
                "start_time": item.get("start_time") or item.get("start_seconds") or item.get("timestamp"),
            }
        )
    return normalized
