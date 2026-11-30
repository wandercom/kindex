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
claims, and existing graph neighbors. It does not classify tasks as complete.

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

## Review and apply

```bash
python -m kindex.task_backfill /tmp/backfill-plan.json \
  --data-dir ~/.kindex --actor <agent>
python -m kindex.task_backfill /tmp/backfill-plan.json \
  --data-dir ~/.kindex --actor <agent> --apply
```

The apply pass rechecks task version and live claim state. It skips terminal,
changed, claimed, or invalid-target entries; it does not force claims. Existing
edges are left intact and a repeated plan does not duplicate them. Keep the
inventory, reviewed plan, and command output private when the graph is private.
