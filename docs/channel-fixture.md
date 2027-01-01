# Channel, topic and decider metadata fixture

A standalone local source-only demonstration for the next restricted channel scope.
This does not open Kindex Personal, Repo, or Kinbase Company graphs. It does not
authenticate actors, write a real store, grant actual access, or deliver decisions.
All identifiers and examples are synthetic; do not supply real customer or secret
data.

```sh
python3 src/kindex/channel_fixture.py --catalog
printf '%s\n' '{"actor":"admin-a","op":"list","scope":"channel-a"}' | python3 src/kindex/channel_fixture.py
```

Supported one-object-per-line operations: list; create (kind/id/label/sourceRef/
classification); rename (id/expectedVersion/label); archive (id/expectedVersion);
project (id/destination/screen). Every operation includes actor and scope. The
catalog supplies fixture actor and scope IDs. Start the same process to exercise
successive lifecycle actions. State is bounded, in-memory, and reset on exit.

Membership is immutable and outside metadata. The fixture admin may manage records
only in channel-a, with the source and restricted classification fixed. Each
successful edit advances the version; archive retains the identity, prevents reuse,
and removes it from active lists. A decider record describes metadata only, not an
actual authority. Restricted records cannot cross into Company or another channel.
A public Company record may be referenced from another scope only if the actor
independently has both scopes; the source identity is retained and no data is copied.

The synthetic screen is a fixture stand-in for a System One verdict. An allow
outcome cannot create access; deny/unknown hold, quarantine returns no records,
and no screen changes memberships or records. Malformed inputs and unavailable
scopes never echo denied identifiers. All outputs report zero external effects,
authority granted, and secret reads.

Actual production integration requires separate reviewed scope identity, membership,
source/destination provenance, publication/disclosure policy, storage, and
independent authorization and lifecycle qualification. The existing Personal/Repo/
Company stores and their boundaries are untouched. No live grant or provider call
is enabled by this demonstration.
