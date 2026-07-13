from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any, Protocol

from hermes_cli.intelligence.models import SourceRecording, SourceRecordingRef


class MeetingSourceAdapter(Protocol):
    source_name: str

    def list_completed(self, *, since: datetime | None = None, limit: int = 20) -> list[SourceRecordingRef]:
        ...

    def fetch(self, ref: SourceRecordingRef) -> SourceRecording:
        ...


class JsonHttpClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        auth_header: str = "Authorization",
        default_headers: dict[str, str] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.auth_header = auth_header
        self.default_headers = default_headers or {}

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request_json("GET", path, params=params)

    def post_json(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request_json("POST", path, json_body=body or {})

    def request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any] | list[Any]:
        query = ""
        if params:
            cleaned = {k: v for k, v in params.items() if v is not None}
            query = "?" + urllib.parse.urlencode(cleaned) if cleaned else ""
        data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
        request = urllib.request.Request(f"{self.base_url}{path}{query}", data=data, method=method)
        request.add_header(self.auth_header, f"Bearer {self.token}")
        request.add_header("Accept", "application/json")
        for key, value in self.default_headers.items():
            request.add_header(key, value)
        if json_body is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - configured HTTPS API URL.
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"source API returned HTTP {exc.code}: {body[:300]}") from exc


def coerce_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("items", "data", "recordings", "meetings", "notes"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []
