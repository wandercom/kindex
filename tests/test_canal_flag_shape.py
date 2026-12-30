"""The metadata digest binds the value but does not validate its type."""

import random

import pytest

from kindex import correction_references as refs


def _source(node_id, extra):
    body = f"Passage {node_id}"
    metadata = refs._metadata({"title": node_id, "type": "concept", "domains": [], "extra": extra})
    return {
        "body": body,
        "metadata": metadata,
        "applicability": "current",
        "reference": {
            "node_id": node_id,
            "graph_id": "00000000-0000-4000-8000-000000000001",
            "profile": "",
            "partition_id": "current",
            "body_sha256": refs._h(body.encode()),
            "metadata_sha256": refs._frame("metadata", metadata),
        },
    }


def _encodings(sources):
    full = refs._evidence_empty()
    full["sources"] = sources
    yield refs._j(full).decode()
    # Force shared encoding even for one source or when it saves no bytes.
    common = refs._metadata_common([row["metadata"] for row in sources])
    rows = []
    for source in sources:
        row = source.copy()
        row["metadata_delta"] = refs._metadata_delta(row.pop("metadata"), common)
        rows.append(row)
    yield refs._j({
        **full, "sources": rows, "metadata_common": common,
        "metadata_encoding": "recursive-common-with-source-delta/1",
    }).decode()


def _reject(sources):
    for text in _encodings(sources):
        with pytest.raises(refs.ReferenceError) as error:
            refs.decode_evidence_text(text)
        assert error.value.code == "invalid_evidence_text"


@pytest.mark.parametrize("seed,bad", enumerate(["false", "true", 0, 1, None, [], {}, "", 0.0, [False]]))
def test_referent_stale_shape(seed, bad):
    rng = random.Random(seed)
    first, second = rng.sample(range(1000), 2)
    neighbor = _source(f"lock-{second}", {})
    for extra in ({}, {"referent_stale": False}, {"referent_stale": True}):
        source = _source(f"lock-{first}", extra)
        for text in _encodings([neighbor, source]):
            assert refs._j(refs.decode_evidence_text(text)["sources"]) == refs._j([neighbor, source])
        source["reference"]["metadata_sha256"] = "0" * 64
        _reject([source])

    source = _source(f"lock-{first}", {"referent_stale": False})
    metadata = source["metadata"]
    metadata["extra"]["referent_stale"] = bad
    source["reference"]["metadata_sha256"] = refs._frame("metadata", metadata)
    # The flag can be common to the export or present only in a source delta.
    _reject([source])
    _reject([source, neighbor])
    _reject([neighbor, source])
