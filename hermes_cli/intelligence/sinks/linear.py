from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from hermes_cli.intelligence.config import IntelligenceLinearConfig
from hermes_cli.intelligence.models import MeetingParticipant, PlannedLinearIssue, SinkWrite


LINEAR_GRAPHQL_URL = "https://api.linear.app/graphql"
SANITIZED_ISSUE_TITLE = "[Removed sensitive meeting candidate]"
SANITIZED_ISSUE_DESCRIPTION = "Hermes removed this issue because it contained sensitive credential material."
RATE_LIMIT_RETRY_DELAYS = (1.0, 2.0)


class LinearRateLimitError(RuntimeError):
    """Linear rejected a GraphQL request because the authenticated actor is rate limited."""


class LinearSink:
    def __init__(
        self,
        config: IntelligenceLinearConfig,
        *,
        api_key: str | None = None,
        transport: Any | None = None,
        sleeper: Any | None = None,
    ):
        self.config = config
        self.api_key = api_key or os.getenv("LINEAR_API_KEY", "")
        self.transport = transport or _post_graphql
        self.sleeper = sleeper or time.sleep

    def _request(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        for delay in (*RATE_LIMIT_RETRY_DELAYS, None):
            try:
                return self.transport(self.api_key, query, variables)
            except LinearRateLimitError:
                if delay is None:
                    raise
                self.sleeper(delay)
        raise AssertionError("unreachable")

    def validate_target(self) -> dict[str, str | None]:
        if not self.config.team_key:
            raise RuntimeError("intelligence.linear.team_key is required for Linear writes")
        data = self._request(
            _TARGET_QUERY,
            {"teamKey": self.config.team_key, "stateName": self.config.state_name},
        )
        teams = (((data.get("teams") or {}).get("nodes")) or []) if isinstance(data, dict) else []
        team = teams[0] if teams else {}
        states = (((team.get("states") or {}).get("nodes")) or []) if isinstance(team, dict) else []
        if not team.get("id"):
            raise RuntimeError(f"Linear team not found: {self.config.team_key}")
        state = next((s for s in states if s.get("name") == self.config.state_name), None)
        if not state:
            raise RuntimeError(f"Linear state not found for team {self.config.team_key}: {self.config.state_name}")
        project_id = None
        if self.config.project_name:
            projects = (((team.get("projects") or {}).get("nodes")) or []) if isinstance(team, dict) else []
            project = next((p for p in projects if p.get("name") == self.config.project_name), None)
            if not project:
                raise RuntimeError(f"Linear project not found: {self.config.project_name}")
            project_id = project.get("id")
        return {"team_id": team.get("id"), "state_id": state.get("id"), "project_id": project_id}

    def existing_issue_for_marker(self, candidate_key: str) -> SinkWrite | None:
        issue = self._existing_issue_for_marker(candidate_key)
        if issue is None:
            return None
        return self._sink_write_for_issue(candidate_key, issue, status="existing")

    def _existing_issue_for_marker(self, candidate_key: str) -> dict[str, Any] | None:
        marker = f"hermes-intel:candidate_key={candidate_key}"
        data = self._request(_SEARCH_QUERY, {"marker": marker})
        nodes = (((data.get("issues") or {}).get("nodes")) or []) if isinstance(data, dict) else []
        for issue in nodes:
            if marker not in str(issue.get("description") or ""):
                continue
            if issue.get("identifier") or issue.get("id"):
                return issue
        return None

    def create_issue(self, plan: PlannedLinearIssue) -> SinkWrite:
        existing_issue = self._existing_issue_for_marker(plan.candidate_key)
        if existing_issue:
            subscriber_ids = self.resolve_subscriber_ids(plan.participants)
            self._ensure_subscribers(existing_issue, subscriber_ids)
            return self._sink_write_for_issue(plan.candidate_key, existing_issue, status="existing")
        target = self.validate_target()
        input_payload = {
            "teamId": target["team_id"],
            "stateId": target["state_id"],
            "title": plan.title,
            "description": plan.body,
        }
        if target.get("project_id"):
            input_payload["projectId"] = target["project_id"]
        subscriber_ids = self.resolve_subscriber_ids(plan.participants)
        if subscriber_ids:
            input_payload["subscriberIds"] = subscriber_ids
        label_ids = self.resolve_label_ids(target["team_id"], plan.labels)
        if label_ids:
            input_payload["labelIds"] = label_ids
        data = self._request(_CREATE_QUERY, {"input": input_payload})
        issue = (((data.get("issueCreate") or {}).get("issue")) or {}) if isinstance(data, dict) else {}
        identifier = issue.get("identifier") or issue.get("id")
        if not identifier:
            raise RuntimeError("Linear issueCreate did not return an issue identifier")
        return SinkWrite(
            sink="linear",
            candidate_key=plan.candidate_key,
            external_id=str(identifier),
            external_url=issue.get("url"),
            status="created",
        )

    def _ensure_subscribers(self, issue: dict[str, Any], subscriber_ids: list[str]) -> None:
        if not subscriber_ids:
            return
        existing = self._existing_subscriber_ids(issue)
        merged = existing + [user_id for user_id in subscriber_ids if user_id not in existing]
        if merged == existing:
            return
        issue_id = str(issue.get("id") or "")
        if not issue_id:
            raise RuntimeError("Existing Linear issue did not return an issue id for subscriber update")
        data = self._request(
            _UPDATE_SUBSCRIBERS_MUTATION,
            {"id": issue_id, "input": {"subscriberIds": merged}},
        )
        if not ((data.get("issueUpdate") or {}).get("success")):
            raise RuntimeError("Linear issue subscriber update failed")

    def _existing_subscriber_ids(self, issue: dict[str, Any]) -> list[str]:
        issue_id = str(issue.get("id") or "")
        connection = issue.get("subscribers") or {}
        existing = [str(node.get("id")) for node in (connection.get("nodes") or []) if node.get("id")]
        page_info = connection.get("pageInfo") or {}
        while page_info.get("hasNextPage"):
            after = page_info.get("endCursor")
            if not issue_id or not after:
                raise RuntimeError("Linear subscriber pagination did not return an issue id and cursor")
            data = self._request(
                _ISSUE_SUBSCRIBERS_QUERY,
                {"id": issue_id, "after": after},
            )
            connection = (((data.get("issue") or {}).get("subscribers")) or {}) if isinstance(data, dict) else {}
            for node in connection.get("nodes") or []:
                user_id = str(node.get("id") or "")
                if user_id and user_id not in existing:
                    existing.append(user_id)
            page_info = connection.get("pageInfo") or {}
        return existing

    @staticmethod
    def _sink_write_for_issue(candidate_key: str, issue: dict[str, Any], *, status: str) -> SinkWrite:
        identifier = issue.get("identifier") or issue.get("id")
        return SinkWrite(
            sink="linear",
            candidate_key=candidate_key,
            external_id=str(identifier),
            external_url=issue.get("url"),
            status=status,
        )

    def resolve_subscriber_ids(self, participants: tuple[MeetingParticipant, ...]) -> list[str]:
        if not participants:
            return []
        nodes = self._workspace_users()
        emails: dict[str, set[str]] = {}
        names: dict[str, set[str]] = {}
        first_names: dict[str, set[str]] = {}
        for user in nodes:
            user_id = str(user.get("id") or "")
            if not user_id or user.get("active") is False:
                continue
            email = _normalize_email(user.get("email"))
            if email:
                emails.setdefault(email, set()).add(user_id)
            for value in (user.get("name"), user.get("displayName")):
                name = _normalize_name(value)
                if name:
                    names.setdefault(name, set()).add(user_id)
                    first_names.setdefault(name.split(" ", 1)[0], set()).add(user_id)

        matched: list[str] = []
        for participant in participants:
            user_id = _unique_match(emails.get(_normalize_email(participant.email)))
            if user_id is None:
                participant_name = _normalize_name(participant.name)
                user_id = _unique_match(names.get(participant_name))
                if user_id is None and participant_name and not _normalize_email(participant.email):
                    user_id = _unique_match(first_names.get(participant_name.split(" ", 1)[0]))
            if user_id and user_id not in matched:
                matched.append(user_id)
        return matched

    def _workspace_users(self) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        after = None
        while True:
            data = self._request(_USERS_QUERY, {"after": after})
            connection = (data.get("users") or {}) if isinstance(data, dict) else {}
            nodes.extend(node for node in (connection.get("nodes") or []) if isinstance(node, dict))
            page_info = connection.get("pageInfo") or {}
            if not page_info.get("hasNextPage"):
                return nodes
            after = page_info.get("endCursor")
            if not after:
                raise RuntimeError("Linear user pagination did not return an end cursor")

    def sanitize_issue(self, external_id: str) -> None:
        data = self._request(_ISSUE_FOR_SANITIZE_QUERY, {"id": external_id})
        issue = (data.get("issue") or {}) if isinstance(data, dict) else {}
        issue_id = issue.get("id")
        if not issue_id:
            return
        updated = self._request(
            _SANITIZE_ISSUE_MUTATION,
            {
                "id": issue_id,
                "input": {
                    "title": SANITIZED_ISSUE_TITLE,
                    "description": SANITIZED_ISSUE_DESCRIPTION,
                },
            },
        )
        if not ((updated.get("issueUpdate") or {}).get("success")):
            raise RuntimeError(f"Linear issue sanitization failed: {external_id}")
        archived = self._request(_ARCHIVE_ISSUE_MUTATION, {"id": issue_id})
        if not ((archived.get("issueArchive") or {}).get("success")):
            raise RuntimeError(f"Linear issue archive failed: {external_id}")

    def resolve_label_ids(self, team_id: str, label_names: tuple[str, ...]) -> list[str]:
        names = [name.strip() for name in label_names if name and name.strip()]
        if not names:
            return []
        try:
            data = self._request(_LABELS_QUERY, {"teamId": team_id})
        except LinearRateLimitError:
            raise
        except Exception:
            return []
        nodes = (((data.get("team") or {}).get("labels") or {}).get("nodes") or []) if isinstance(data, dict) else []
        existing = {str(node.get("name")): node.get("id") for node in nodes if node.get("name") and node.get("id")}
        label_ids: list[str] = []
        for name in names:
            if existing.get(name):
                label_ids.append(existing[name])
                continue
            created = self._create_label(team_id, name)
            if created:
                label_ids.append(created)
        return label_ids

    def _create_label(self, team_id: str, name: str) -> str | None:
        try:
            data = self._request(_CREATE_LABEL_QUERY, {"teamId": team_id, "name": name})
        except LinearRateLimitError:
            raise
        except Exception:
            return None
        label = (((data.get("issueLabelCreate") or {}).get("issueLabel")) or {}) if isinstance(data, dict) else {}
        label_id = label.get("id")
        return str(label_id) if label_id else None


def _post_graphql(api_key: str, query: str, variables: dict[str, Any]) -> dict[str, Any]:
    if not api_key:
        raise RuntimeError("LINEAR_API_KEY is required for Linear writes")
    body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    request = urllib.request.Request(LINEAR_GRAPHQL_URL, data=body, method="POST")
    request.add_header("Authorization", api_key)
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed Linear HTTPS endpoint.
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        if _has_rate_limit_error(_parse_json_object(text)):
            raise LinearRateLimitError("Linear GraphQL rate limited") from exc
        raise RuntimeError(f"Linear GraphQL returned HTTP {exc.code}: {text[:300]}") from exc
    if payload.get("errors"):
        if _has_rate_limit_error(payload):
            raise LinearRateLimitError("Linear GraphQL rate limited")
        raise RuntimeError(f"Linear GraphQL errors: {payload['errors']}")
    return payload.get("data") or {}


def _parse_json_object(text: str) -> dict[str, Any]:
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _has_rate_limit_error(payload: dict[str, Any]) -> bool:
    return any(
        isinstance(error, dict)
        and isinstance(error.get("extensions"), dict)
        and error["extensions"].get("code") == "RATELIMITED"
        for error in payload.get("errors") or []
    )


def _normalize_email(value: Any) -> str:
    return str(value or "").strip().casefold()


def _normalize_name(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _unique_match(user_ids: set[str] | None) -> str | None:
    if not user_ids or len(user_ids) != 1:
        return None
    return next(iter(user_ids))


_TARGET_QUERY = """
query HermesIntelTarget($teamKey: String!, $stateName: String!) {
  teams(filter: { key: { eq: $teamKey } }, first: 1) {
    nodes {
      id
      key
      states(filter: { name: { eq: $stateName } }) { nodes { id name } }
      projects { nodes { id name } }
    }
  }
}
"""

_SEARCH_QUERY = """
query HermesIntelExisting($marker: String!) {
  issues(filter: { description: { contains: $marker } }, first: 10) {
    nodes {
      id
      identifier
      url
      description
      subscribers(first: 250) {
        nodes { id }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""

_CREATE_QUERY = """
mutation HermesIntelCreate($input: IssueCreateInput!) {
  issueCreate(input: $input) {
    success
    issue { id identifier url }
  }
}
"""

_USERS_QUERY = """
query HermesIntelUsers($after: String) {
  users(first: 250, after: $after, includeDisabled: false) {
    nodes { id name displayName email active }
    pageInfo { hasNextPage endCursor }
  }
}
"""

_ISSUE_SUBSCRIBERS_QUERY = """
query HermesIntelIssueSubscribers($id: String!, $after: String) {
  issue(id: $id) {
    subscribers(first: 250, after: $after) {
      nodes { id }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""

_UPDATE_SUBSCRIBERS_MUTATION = """
mutation HermesIntelSubscribers($id: String!, $input: IssueUpdateInput!) {
  issueUpdate(id: $id, input: $input) { success issue { id } }
}
"""

_ISSUE_FOR_SANITIZE_QUERY = """
query HermesIntelIssueForSanitize($id: String!) {
  issue(id: $id) { id identifier }
}
"""

_SANITIZE_ISSUE_MUTATION = """
mutation HermesIntelSanitize($id: String!, $input: IssueUpdateInput!) {
  issueUpdate(id: $id, input: $input) { success }
}
"""

_ARCHIVE_ISSUE_MUTATION = """
mutation HermesIntelArchive($id: String!) {
  issueArchive(id: $id) { success }
}
"""

_LABELS_QUERY = """
query HermesIntelLabels($teamId: String!) {
  team(id: $teamId) {
    labels(first: 100) {
      nodes { id name }
    }
  }
}
"""

_CREATE_LABEL_QUERY = """
mutation HermesIntelCreateLabel($teamId: String!, $name: String!) {
  issueLabelCreate(input: { teamId: $teamId, name: $name }) {
    success
    issueLabel { id name }
  }
}
"""
