from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from hermes_cli.intelligence.config import IntelligenceLinearConfig
from hermes_cli.intelligence.models import PlannedLinearIssue, SinkWrite


LINEAR_GRAPHQL_URL = "https://api.linear.app/graphql"
SANITIZED_ISSUE_TITLE = "[Removed sensitive meeting candidate]"
SANITIZED_ISSUE_DESCRIPTION = "Hermes removed this issue because it contained sensitive credential material."


class LinearSink:
    def __init__(
        self,
        config: IntelligenceLinearConfig,
        *,
        api_key: str | None = None,
        transport: Any | None = None,
    ):
        self.config = config
        self.api_key = api_key or os.getenv("LINEAR_API_KEY", "")
        self.transport = transport or _post_graphql

    def validate_target(self) -> dict[str, str | None]:
        if not self.config.team_key:
            raise RuntimeError("intelligence.linear.team_key is required for Linear writes")
        data = self.transport(
            self.api_key,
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
        marker = f"hermes-intel:candidate_key={candidate_key}"
        data = self.transport(self.api_key, _SEARCH_QUERY, {"marker": marker})
        nodes = (((data.get("issues") or {}).get("nodes")) or []) if isinstance(data, dict) else []
        for issue in nodes:
            if marker not in str(issue.get("description") or ""):
                continue
            identifier = issue.get("identifier") or issue.get("id")
            if identifier:
                return SinkWrite(
                    sink="linear",
                    candidate_key=candidate_key,
                    external_id=str(identifier),
                    external_url=issue.get("url"),
                    status="existing",
                )
        return None

    def create_issue(self, plan: PlannedLinearIssue) -> SinkWrite:
        existing = self.existing_issue_for_marker(plan.candidate_key)
        if existing:
            return existing
        target = self.validate_target()
        input_payload = {
            "teamId": target["team_id"],
            "stateId": target["state_id"],
            "title": plan.title,
            "description": plan.body,
        }
        if target.get("project_id"):
            input_payload["projectId"] = target["project_id"]
        label_ids = self.resolve_label_ids(target["team_id"], plan.labels)
        if label_ids:
            input_payload["labelIds"] = label_ids
        data = self.transport(self.api_key, _CREATE_QUERY, {"input": input_payload})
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

    def sanitize_issue(self, external_id: str) -> None:
        data = self.transport(self.api_key, _ISSUE_FOR_SANITIZE_QUERY, {"id": external_id})
        issue = (data.get("issue") or {}) if isinstance(data, dict) else {}
        issue_id = issue.get("id")
        if not issue_id:
            return
        updated = self.transport(
            self.api_key,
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
        archived = self.transport(self.api_key, _ARCHIVE_ISSUE_MUTATION, {"id": issue_id})
        if not ((archived.get("issueArchive") or {}).get("success")):
            raise RuntimeError(f"Linear issue archive failed: {external_id}")

    def resolve_label_ids(self, team_id: str, label_names: tuple[str, ...]) -> list[str]:
        names = [name.strip() for name in label_names if name and name.strip()]
        if not names:
            return []
        try:
            data = self.transport(self.api_key, _LABELS_QUERY, {"teamId": team_id})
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
            data = self.transport(self.api_key, _CREATE_LABEL_QUERY, {"teamId": team_id, "name": name})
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
        raise RuntimeError(f"Linear GraphQL returned HTTP {exc.code}: {text[:300]}") from exc
    if payload.get("errors"):
        raise RuntimeError(f"Linear GraphQL errors: {payload['errors']}")
    return payload.get("data") or {}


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
    nodes { id identifier url description }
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
