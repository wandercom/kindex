"""Linear adapter — ingest issues and projects from Linear."""

import json
import os
import urllib.request
from typing import TYPE_CHECKING

from .base import AdapterMeta, AdapterOption, IngestResult
from ..privacy import redacting_print as print

if TYPE_CHECKING:
    from ..store import Store


LINEAR_GRAPHQL_URL = "https://api.linear.app/graphql"


def is_linear_available() -> bool:
    """Check if Linear API key is available."""
    return bool(os.environ.get("LINEAR_API_KEY"))


def _linear_query(query: str, variables: dict | None = None) -> dict | None:
    """Execute a Linear GraphQL query."""
    api_key = os.environ.get("LINEAR_API_KEY")
    if not api_key:
        return None

    payload = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    # In-process: the key travels in a request header, never on a curl
    # command line where every local process can read it.
    request = urllib.request.Request(
        LINEAR_GRAPHQL_URL,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": api_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def ingest_issues(store: "Store", team: str | None = None,
                  limit: int = 50, verbose: bool = False,
                  *, errors: list[str] | None = None) -> int:
    """Ingest Linear issues as knowledge nodes."""
    # Linear's GraphQL API caps page size at 250 and errors on larger
    # `first` values (an "unlimited" limit would otherwise break the call).
    limit = min(limit, 250)

    query = """
    query($first: Int, $filter: IssueFilter) {
        issues(first: $first, filter: $filter, orderBy: updatedAt) {
            nodes {
                id
                identifier
                title
                description
                state { name }
                labels { nodes { name } }
                assignee { name }
                createdAt
                updatedAt
                url
                project { name }
            }
        }
    }
    """

    variables = {"first": limit}
    if team:
        variables["filter"] = {"team": {"key": {"eq": team}}}

    data = _linear_query(query, variables)
    payload = data.get("data") if isinstance(data, dict) else None
    connection = payload.get("issues") if isinstance(payload, dict) else None
    issues = connection.get("nodes") if isinstance(connection, dict) else None
    if errors is not None and (not isinstance(issues, list) or data.get("errors")):
        errors.append("linear: fetching issues failed")
    if not isinstance(issues, list):
        return 0

    count = 0

    for issue in issues:
        node_id = f"linear-{issue['identifier']}"

        if store.get_node(node_id):
            continue

        title = f"{issue['identifier']}: {issue['title']}"
        body = (issue.get("description") or "")[:2000]
        label_data = issue.get("labels", {})
        nodes = label_data.get("nodes", []) if isinstance(label_data, dict) else None
        if not isinstance(nodes, list):
            if errors is not None:
                errors.append(f"linear: issue {issue['identifier']} has invalid labels")
            continue
        labels = [label["name"] for label in nodes]
        assignee = (issue.get("assignee") or {}).get("name", "")
        state = (issue.get("state") or {}).get("name", "")
        project = (issue.get("project") or {}).get("name", "")

        status = "active"
        if state.lower() in ("done", "closed", "cancelled", "canceled"):
            status = "archived"

        domains = ["linear"] + labels
        if project:
            domains.append(project.lower().replace(" ", "-"))

        store.add_node(
            node_id=node_id,
            title=title,
            content=body,
            node_type="document",
            domains=domains,
            status=status,
            prov_who=[assignee.lower().replace(" ", "-")] if assignee else [],
            prov_source=issue.get("url", ""),
            prov_activity="linear-ingest",
            extra={"identifier": issue["identifier"], "state": state,
                   "project": project, "labels": labels},
        )
        count += 1
        if verbose:
            print(f"  Linear: {title}")

    return count


# ── Adapter protocol wrapper ────────────────────────────────────────


class LinearAdapter:
    meta = AdapterMeta(
        name="linear",
        description="Ingest issues from Linear",
        requires_auth=True,
        auth_hint="Set LINEAR_API_KEY env var",
        options=[
            AdapterOption("team", "Linear team key to filter by"),
        ],
    )

    def is_available(self) -> bool:
        return is_linear_available()

    def ingest(self, store, *, limit=50, since=None, verbose=False, **kwargs):
        team = kwargs.get("team")
        result = IngestResult()
        result.created = ingest_issues(
            store, team=team, limit=limit, verbose=verbose, errors=result.errors
        )
        return result


adapter = LinearAdapter()
