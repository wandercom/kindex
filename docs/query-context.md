# Read-only query context and optional handoff

`kin context-query` and the full MCP server's `query_context` prepare exact
current stored-source context from one selected read-only graph. Retained
handoff is optional and has an additional declared byte cost. This operation
makes no delivery/use, action-permission, authenticated-author or future-validity
claim. A stored document can itself be derived; this is not a reconstructed
original external source chain.

```sh
kin context-query 'current deployment policy' --source-bytes 8192 --client codex
kin context-query 'current deployment policy' --source-bytes 8192 --client codex \
  --include-handoff --evidence-session-id SESSION_ID --handoff-bytes 4096
kin context-query 'current deployment policy' --source-bytes 8192 --client codex \
  --include-handoff --evidence-session-id SESSION_ID --handoff-bytes 4096 \
  --selection explicit_selected --evidence-id EVIDENCE_UUID
```

Use the existing configuration, profile, data-directory and project options to
select the graph. The new CLI operation uses canonical configuration
`_project_path` when present, otherwise canonical real cwd. Exact source and
original session project ownership must match. A native session started in a
different exact subdirectory does not silently become repository-root-owned;
query-context adapters do not support selecting that nested owner when native
configuration discovery selects the repository root. `--project-path` controls
configuration lookup; it does not override the resulting query-context owner.
The native `kin evidence` and `kin tag` commands instead use their exact current
working directory for session ownership, even with `--project-path`. Run those
commands from the owning directory. Do not rewrite historical owners to make a
root-scoped query accept them.

A matching preexisting profile stamp, persisted graph identity and current
schema are required. The adapters open the selected Store with `read_only=True`,
`migrate=False`, `manage_project_storage=False`. Missing graphs/stamps/schema
fail without a writable fallback or initialization. Ordinary SQLite read-only
WAL coordination remains supported; this operation does not use `immutable=1`.
No-profile explicitly selected graphs are supported.

`--client` is a trusted local operator scoping choice. It must agree with any
`KIN_CLIENT` / `KINDEX_CLIENT` configured process binding. Recognized aliases are
normalized; unknown, empty, `plain` and conflicting choices fail. With no client
binding, the explicit conservative mode is `unscoped_only`, which excludes
client-restricted sources. MCP accepts no client or project override; it derives
both from trusted server/request context. These names identify adapter families,
not authenticated individual agents or a multi-user ACL.

Explicit `client:` and `agent:` restrictions and native bare `antigravity` /
`opencode` scope tags are enforced. Native bare topical `claude`, `codex`,
`gemini`, `cursor` and `ag` tags retain their existing meaning. Malformed tags and
unknown explicit restrictions fail closed. Source project/client scope is
checked before text or identifying diagnostics. Original session ownership and
every current pin source use the same filter, including explicitly selected
pins. Current client descriptor and normalized/raw scope-tag hashes are bound
separately; old capture metadata never claimed to bind historical client tags.
Sources must have explicit, nonempty `extra.project_path` metadata matching the
selected project and pass native current verification, status, time and trust
checks. Client tags must be a list of strings; provenance authors, when present,
must also have the declared list shape. Legacy unscoped sources and malformed
scalar fields are not automatically repaired or admitted by this operation.

The library interface is:

```python
from kindex.query_context import TrustedClientScope, prepare_query_context

result = prepare_query_context(
    readonly_store,
    query="current deployment policy",
    project_path="/selected/project",
    client_scope=TrustedClientScope(mode="client", client="codex"),
    retrieval_max_bytes=8192,
    include_handoff=True,
    evidence_session_id="original-stable-session-id",
    handoff_max_bytes=4096,
)
```

Supply a native validated read-only Store. `open_query_store(config)` provides
non-stamping adapter setup and validates the persisted graph/profile. A profiled
lazy Store that could attempt native profile stamping is rejected before
preparation. An already owned read transaction is preserved; otherwise the
operation owns and closes its one coherent read snapshot. No source, capture,
receipt, access clock, feedback, configuration or health record is written.

Native CLI/MCP privacy controls remain active. If their egress redaction would
change any part of the prepared exact response, this operation fails explicitly
under the current egress privacy policy. It does not return rewritten source text
with stale byte counts, offsets or hashes. This check applies to library output
as well, keeping adapter behavior consistent. Native redaction patterns may also
match harmless text; those false-positive matches can cause the same explicit
refusal. The operation does not weaken the privacy policy to avoid them.
The MCP handler intentionally reports a generic unavailable tool error for
request/preparation refusals; it does not return private database paths, SQL or
source details in diagnostics. Strict framework argument errors remain distinct.

A query is nonempty and at most 4096 UTF-8 bytes. `top_k` / `--top-k` is a strict
integer from 1 through 10 (default 6). Both byte ceilings are strict integers
from 0 through 16384. Boolean or coerced numeric inputs are rejected.
CLI `--source-bytes` is intentionally required so the caller chooses a source
budget; the library and MCP defaults remain 8192 bytes. Evidence
IDs are canonical UUID strings, unique and limited to twelve. A handoff always
requires the original stable session ID, even with zero handoff bytes. Unknown
MCP arguments, JSON-stringified lists and coerced primitive values are rejected
by this new tool's own strict framework argument model before its handler.

Native source ranking runs once with RRF, vectors disabled, one graph hop and
trusted current sources at one evaluation time (`--at` / `evaluation_time` may
supply timezone-aware RFC3339). Only returned project/client-admitted candidates
provide source bytes, in native order. This wrapper neither refills from the
corpus nor promises cross-SQLite-version tie stability. Incidental native
wall-clock age, attached unknowns and detailed fence records are excluded.

Whole exact source bodies are preferred when their complete entries fit.
Otherwise blank-line paragraphs become UTF-8-safe windows of at most 768 raw
bytes. Positive overlap counts distinct casefolded Unicode alphanumeric query
tokens. Score descending, then original byte offset, chooses up to two fitting
windows per source; emitted windows keep document order. Literal bytes and
half-open offsets stay exact. Whole entries fit or are omitted, with backfill.
This heuristic is bounded selection, not a completeness guarantee.

The baseline is prepared independently of handoff and preserves its exact text,
hash, order, omissions and source budget when handoff is enabled. Default
`query_candidates` handoff selects original captures whose current sources occur
in the admitted native candidates; it imposes no lexical overlap test on the
span. A low-overlap exception can qualify, as can an irrelevant span from a broad
matched source. `evidence_ids=None` scans the bounded register; `[]` selects none.
`explicit_selected` requires nonempty IDs and separately labels caller relevance
selection, including sources outside native candidates. It grants no broader
project/client/trust/authority scope or automatic recall claim.

Original full capture/receipt validation, current body/metadata/time/trust checks
and exact prerequisite action matching remain in force. Stale or unauthorized
history does not enter the new context. Fully duplicate pins are omitted as
`already_in_baseline` only when the same source/metadata version and entire
capture interval are contained in an actually emitted baseline interval. Partial
overlap never truncates a retained pin. Corrupt or unavailable handoff, unknown
IDs and wrong session ownership retain the prepared baseline and expose a typed
handoff disposition without historical contents. Denied scope details are
counts, or a generic reason for an explicitly requested evidence ID.
If a requested ID list mixes valid and unknown IDs, the entire handoff is empty
and unavailable. Only bounded omissions for the requested unknown IDs are
returned; valid retained spans are not partially delivered. The independently
prepared source baseline remains unchanged.

Both components count their complete canonical escaped JSON envelopes, including
warning, scope, full metadata, source/span hashes, separators and literals. No
budget is borrowed, subtracted or transferred between components. Empty text has
zero bytes and its own matching SHA256; structured omissions remain available.
Retrieval text uses `kindex.query_sources` version 1; handoff text uses
`kindex.query_handoff` version 1 and visibly declares its selection route. Each
entry includes current client binding. Compact handoff entries also retain
capture/evidence/record/span/source bindings and full metadata; full native
locators and persisted receipts remain available through historical inspection.

The response format is `kindex.query_context`, version 1, with query, evaluation
time, selected scope, retrieval, handoff, status and `delivery`/`use` both
`not_observed`. Components include text, exact bytes/hash, structured included
spans, bounded omission records/counts and selection. Retrieval exposes only
admitted scoped candidates and native ranks; handoff status distinguishes
`disabled`, `prepared`, `partial` and `unavailable`. Overall `partial` preserves
successful baseline preparation when a requested piece is omitted/denied or
handoff is unavailable. No hit can be a prepared empty result. Checksums are
local consistency commitments, not signatures. Re-prepare before operational use
when state may have changed; a later denial cannot prove an earlier consumer
received a correction or undo its beliefs.

Existing search/context/resume APIs, old evidence projection format and all
hooks retain their defaults. This feature supports explicit CLI and full MCP
preparation only; MCP-lite and automatic hook delivery are outside this pilot.

## Selected evidence manifest

Use this when you already have the original session ID and the evidence UUIDs
for a review packet. It checks that each retained span still matches the
current version in one selected local graph. It never searches for relevant
facts, ranks results, retrieves text for the caller or trains the graph.
Fetch any authorized content separately.

```sh
kin context-evidence --evidence-session-id "$SESSION_ID" \
  --evidence-id "$FIRST_UUID" --evidence-id "$SECOND_UUID" \
  --manifest-bytes 4096 --client codex
```

The full MCP tool is
`context_evidence_manifest(evidence_session_id, evidence_ids, manifest_max_bytes=4096)`.
Supply a JSON array of 1–12 unique, canonical lowercase UUID strings. The
original stable session ID must be nonblank and at most 256 UTF-8 bytes.
The ceiling is an integer from 512 to 8192 bytes. Omit it for 4096.

The CLI uses the same `--config`, `--profile`, `--data-dir`, `--project-path`
and process client binding as `context-query`. A supplied `--client` must agree
with `KIN_CLIENT` and `KINDEX_CLIENT` after alias normalization. Without a client,
both the session and the source must be free of client restrictions. The
project binding still applies. MCP takes project and client from the trusted
host. It rejects all other arguments, including a time, project, client or
database override. There is no MCP-lite, remote or automatic hook operation.

```python
from contextlib import closing

from kindex.evidence_manifest import prepare_evidence_manifest
from kindex.query_context import open_query_store, resolve_client_scope


def review_packet(config, project_path, session_id, evidence_ids):
    with closing(open_query_store(config)) as store:
        return prepare_evidence_manifest(
            store,
            project_path=project_path,
            client_scope=resolve_client_scope(explicit="codex"),
            evidence_session_id=session_id,
            evidence_ids=evidence_ids,
        )
```

The library takes a trusted client descriptor and a native read-only Store.
It preserves a borrowed read transaction. The same persisted graph, locator,
profile, original session, canonical project and current client scope must
match. The service checks the register and receipts, then verifies only the
requested sources at one UTC instant. Each must have an explicit `public` or
`team` audience and project binding, be active, verified and unexpired, and
pass native trust checks. Quarantined or unaccepted captures, Kinbase imports
and `prerequisite_context` records cannot qualify. The privacy filter withholds
the selection if it would rewrite exact source or capture data or the result.

| Outcome | Meaning |
|---|---|
| `complete` | One entry per requested UUID in lexical order. The entire frame fits. |
| `incomplete` | No entries. Missing, changed, corrupt, restricted and over-budget selections have the same result at the same instant for the same count. |
| Refused | Invalid request or unavailable graph. No manifest. The CLI exits 2 and MCP reports a generic tool error. |

Both manifest statuses have CLI exit code 0. Check the status **and** compare
the returned IDs to your exact selection. A complete selection says nothing
about other evidence or repository coverage.

The JSON fields are `schema` (`kindex.selected_evidence_manifest/1`), `status`,
`evaluated_at`, `requested_count`, `entries` and `manifest_sha256`. Each entry
contains only `evidence_id`, `node_id`, `source_sha256`, `metadata_sha256`,
`span_sha256`, `start_byte` and `end_byte`. The source hash covers the full
current UTF-8 body. The metadata hash uses the native evidence snapshot.
The span hash covers exactly the retained half-open byte range
`[start_byte, end_byte)`.

To verify `manifest_sha256` on a parsed manifest, omit that field and hash the
canonical UTF-8 bytes of the remaining object.

```python
import hashlib
import json

payload = dict(manifest)
expected = payload.pop("manifest_sha256")
wire = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
if hashlib.sha256(wire.encode("utf-8")).hexdigest() != expected:
    raise ValueError("Evidence manifest digest mismatch")
```

The complete wire object uses that same serialization, including the digest.
The CLI appends one LF outside the byte budget and hash. MCP returns the
same JSON payload. The minimum budget fits the empty diagnostic. Compare
the ordered entries across complete observations for version equality,
since `evaluated_at` and the outer hash may change.

The digest detects local payload changes only. Client scope is a local
selection convention. Keep team evidence with the configured trusted consumer.
The manifest establishes no identity, disclosure permission, signature,
authorship, source authority, Git or code proof, production freshness,
prerequisite satisfaction, delivery, use or review decision.
