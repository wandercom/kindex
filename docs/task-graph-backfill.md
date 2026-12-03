# Evidence-based task graph backfill

`python -m kindex.task_backfill` inventories a selected graph and applies a
reviewed plan of evidence-bearing task links and verified completions. It is
read-only by default. The plan and inventory can contain private task text, so
keep them outside the repository when working with a personal graph.

## Inventory

```bash
python -m kindex.task_backfill --data-dir ~/.kindex --actor <agent> --inventory \
  > /tmp/kindex-task-inventory.json
```

The inventory includes open and in-progress tasks, their task versions and
claims, task-model dependencies, and graph neighbors in both directions. Each
neighbor records whether its edge points into or out of the task. Inventory is
read-only and does not classify tasks as complete.

## Read-only evidence discovery

Discovery gathers candidates without writing a plan or changing the graph.
It reads exact Linear/GitHub references from task text and graph neighbors,
searches indexed task/session/coordination history (including exact task-ID
mentions), and runs bounded symbol/subject searches. External state comes only
from an optional timestamped JSON snapshot; this CLI does not make network calls
or read raw transcript files.

```bash
python -m kindex.task_backfill --data-dir ~/.kindex --discover \
  --task-id 0123456789ab --source-snapshot /tmp/source-snapshot.json
```

The v1 snapshot has `version: 1`, an RFC 3339 `captured_at`, `linear_issues`
and `github_prs` arrays. Linear rows identify the exact `identifier` and
`https://linear.app/.../issue/<IDENTIFIER>` URL. GitHub rows identify the exact
`repository`, `number`, and pull URL. Each row carries its observed state and
optional `observed_at`; mismatched identifiers, duplicate identities,
contradictory observations, and observations older than 48 hours are unresolved.
The output includes qualified source identity, task/scope, routes, source state,
observation/record timestamps, and bounded redacted excerpts. Repeated matches
to one qualified source add routes, not authority.

Limits are 250 tasks per run, four indexed searches per task, eight hits per
search, and 80 evidence records per task. Subject hits, merged PRs, and Done
issues are contextual evidence. Completion requires a task-specific reviewed
scope receipt; supersession requires an explicitly verified Kindex decision.
Otherwise discovery reports acted-on/still-open or unknown. Keep snapshots and
outputs private when they contain personal graph content.

## Reviewed plan

Each entry binds to an exact task ID and version. Evidence records identify an
authoritative Linear issue or GitHub pull request by URL, observed state, exact
outcome, and observation time. Link reasons explain why that evidence connects
the task to the target node. A completion additionally states that the exact
scope matches and the task outcome is satisfied.

```json
{
  "version": 1,
  "entries": [{
    "task_id": "0123456789ab",
    "expected_version": 2,
    "evidence": [{
      "id": "linear:TOOL-123",
      "source": "linear",
      "locator": "https://linear.app/wander/issue/TOOL-123",
      "state": "Done",
      "outcome": "The exact task outcome was implemented and verified.",
      "observed_at": "2026-11-30T12:00:00Z"
    }],
    "links": [{
      "target_id": "abcdef012345",
      "relationship": "relates_to",
      "evidence_refs": ["linear:TOOL-123"],
      "reason": "The issue records the task's accepted implementation outcome."
    }],
    "completion": {
      "evidence_refs": ["linear:TOOL-123"],
      "scope_matches": true,
      "outcome_satisfied": true,
      "rationale": "The issue scope and requested task outcome match exactly."
    }
  }]
}
```

Implementation to-dos require Linear `Done` or a merged GitHub PR. A canceled
issue or closed-but-unmerged PR is rejected. The plan author must verify the
source's exact scope and terminal state before setting completion assertions;
the runner preserves source references in edge provenance.

A discussion to-do may use `mode: "captured_by_owner"` when a Kindex decision
records its exact outcome and an active Linear issue owns the remaining work.
Include that decision as `source: "kindex_decision"` with its `kindex://node/…`
locator, and name the active issue evidence in `owner_ref`. This closes only the
discussion to-do; it does not claim the owner's implementation is complete.

Use `completion.resolution: "superseded"` only when a recorded Kindex decision
explicitly replaces the task. Supersession marks the task `cancelled`, while a
verified outcome or captured discussion marks it `done`. Both write a bounded,
idempotent `backfill_resolutions` receipt into task metadata with the rationale
and selected evidence, so discovery links, prior-work evidence, supersession,
and verified completion remain distinguishable after the plan file is gone.

## Review and apply

```bash
python -m kindex.task_backfill /tmp/backfill-plan.json \
  --data-dir ~/.kindex --actor <agent>
python -m kindex.task_backfill /tmp/backfill-plan.json \
  --data-dir ~/.kindex --actor <agent> --apply
```

The apply pass rechecks task version, live claim state, targets, and decision
evidence under a write transaction for each entry. It skips terminal, changed,
claimed, or invalid entries; it does not force claims. A failure rolls back all
links and task changes for that entry. `depends_on` links to task nodes also
update the task's canonical dependency list, run the normal cycle check, and
write a directed graph edge.

New links use the normal graph edge weight. Enriching an existing edge appends
an idempotent evidence record while preserving its prior provenance, weight,
and timestamps. Existing reverse edges retain their own metadata; missing
reverse edges are created only for bidirectional relationships. The dry-run
counts only eligible links and completions; apply output reports those planned
counts separately from links actually added or enriched. Replaying the same
plan does not add duplicate provenance or change existing edge metadata.

Plans use strict Pydantic validation. Evidence URLs must identify an exact
Linear issue or GitHub PR; Kindex decision IDs must exactly match their
`kindex://node/<id>` locators. Captured-by-owner completion requires a recorded
decision plus a Linear issue in an explicitly active state. Evidence fields
and per-edge provenance are size-bounded. Keep the inventory, reviewed plan,
and command output private when the graph is private.
