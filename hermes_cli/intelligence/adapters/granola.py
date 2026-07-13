from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from hermes_cli.intelligence.models import SourceRecording, SourceRecordingRef
from hermes_cli.intelligence.normalizer import normalize_text, parse_datetime

from .base import JsonHttpClient, coerce_items


class GranolaAdapter:
    source_name = "granola"

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None, client: Any | None = None):
        token = api_key or os.getenv("GRANOLA_API_KEY", "")
        self.client = client or JsonHttpClient(base_url or "https://public-api.granola.ai/v1", token)

    def list_completed(self, *, since: datetime | None = None, limit: int = 20) -> list[SourceRecordingRef]:
        params = {}
        if since:
            params["created_after"] = since.astimezone(timezone.utc).isoformat()
        payload = self.client.get_json("/notes", params)
        refs = []
        for item in coerce_items(payload)[:limit]:
            external_id = normalize_text(item.get("id") or item.get("external_id") or item.get("uuid"))
            if not external_id:
                continue
            completed = parse_datetime(item.get("completed_at") or item.get("updated_at") or item.get("created_at"))
            refs.append(
                SourceRecordingRef(
                    provider=self.source_name,
                    external_id=external_id,
                    completed_at=completed,
                    title=normalize_text(item.get("title") or item.get("name")),
                )
            )
        return refs

    def fetch(self, ref: SourceRecordingRef) -> SourceRecording:
        payload = self.client.get_json(f"/notes/{ref.external_id}", {"include": "transcript"})
        return SourceRecording(provider=self.source_name, external_id=ref.external_id, raw=payload)
