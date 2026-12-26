# Local draft channel-plan editor

This standalone tool manages **proposed metadata only**. It never opens an existing
Kindex graph, changes membership/permission, sends a question, authenticates a
principal, calls System One or a provider, or grants authority. Do not enter
credential values, private corpus content, or customer data into declarations.

In an installed Kindex package, use `python3 -m kindex.channel_plan` with the same arguments. From a source checkout, use the script below.

Create an explicit private owner-local directory (mode 0700); use its canonical
absolute path with the exact basename `channel-plan.json`. Do not point the tool
at Personal/Repo/Company graph storage.

```sh
python3 src/kindex/channel_plan.py --file /absolute/private/channel-plan.json init --workspace fixture
python3 src/kindex/channel_plan.py --file /absolute/private/channel-plan.json create \
  --expected-generation 1 --scope-kind channel --scope-id channel-a \
  --kind topic --id topic-a --label 'Fixture topic' --source-ref source-a \
  --classification restricted
python3 src/kindex/channel_plan.py --file /absolute/private/channel-plan.json list
python3 src/kindex/channel_plan.py --file /absolute/private/channel-plan.json rename \
  --expected-generation 2 --scope-kind channel --scope-id channel-a \
  --id topic-a --expected-version 1 --label 'Updated fixture'
python3 src/kindex/channel_plan.py --file /absolute/private/channel-plan.json archive \
  --expected-generation 3 --scope-kind channel --scope-id channel-a \
  --id topic-a --expected-version 2
python3 src/kindex/channel_plan.py --file /absolute/private/channel-plan.json export
```

Kinds: channel, topic, decider. Scopes: personal, repo, company, channel.
Classification: restricted, company-shareable, public. All are proposed
declarations; a label never opens a scope, publishes a fact, or designates an
actual decider. Source reference is an opaque draft identifier, never permission.

Writes are serialized per private directory using an advisory local lock. Actual
current generation and existing record version must match before a replacement.
Successful changes increment generation; edits increment record version. Immutable
identity, scope, kind, source and classification cannot be changed. Archive keeps
a tombstone and IDs cannot be reused. The store is bounded (256 records including
tombstones). Replacement is written and synchronized in the same directory. An
unexpected I/O error is a refusal/unknown outcome, not a guarantee of no effect;
inspect the exact manifest before retrying. No automatic retry.

List and export are read-only. List omits archived records unless
`--include-archived`; digest always identifies the actual complete manifest.
The output always marks status draft, authority none, graph/external effects zero.
The source-only fixture in `channel_fixture.py` separately demonstrates deterministic
scope/projection behavior. Actual graph integration, current membership/provenance,
trusted System One restriction and approval require separate qualified work.
