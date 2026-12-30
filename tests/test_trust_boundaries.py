"""Admission and omission contracts for trusted recall."""

from datetime import datetime, timezone, tzinfo

import pytest

from kindex.config import Config
from kindex.store import InvalidIntervalError, Store
from kindex.trust import (
    TrustDecision,
    filter_trusted_nodes,
    node_trust_decision,
    normalize_rfc3339,
)


AT = datetime(2026, 4, 15, 12, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path)))
    yield graph
    graph.close()


def verified_node(store, node_id):
    store.add_node(f"Claim {node_id}", node_id=node_id)
    store.verify_node(
        node_id,
        verified_by="fixture reviewer",
        prov_method="manual",
        verified_at="2026-04-15T11:00:00Z",
    )
    return store.get_node(node_id)


class NoOffset(tzinfo):
    def utcoffset(self, dt):
        return None


@pytest.mark.parametrize("zone", [None, NoOffset()], ids=["no-tzinfo", "no-offset"])
def test_naive_datetime_rejected_for_normalization_and_evaluation(store, zone):
    naive = AT.replace(tzinfo=zone)
    node = verified_node(store, "claim")
    with pytest.raises(InvalidIntervalError):
        normalize_rfc3339(naive, field="valid_at")
    with pytest.raises(InvalidIntervalError):
        node_trust_decision(store, node, at=naive)
    with pytest.raises(InvalidIntervalError):
        filter_trusted_nodes(store, [], at=naive)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"extra": {"kinbase": {}}}, "unverified"),
        ({"prov_method": None}, "unverified"),
        ({"prov_method": "   "}, "unverified"),
        ({"verified_by": "   "}, "unverified"),
        ({"verified_at": "2026-02-30T11:00:00Z"}, "unverified"),
        ({"extra": '{"referent_stale": true}'}, "stale_referent"),
    ],
)
def test_verification_and_staleness_denials(store, changes, reason):
    node = verified_node(store, "claim")
    node.update(changes)
    assert node_trust_decision(store, node, at=AT) == TrustDecision(False, reason)


def test_missing_provenance_method_is_unverified(store):
    node = verified_node(store, "claim")
    del node["prov_method"]
    assert node_trust_decision(store, node, at=AT) == TrustDecision(False, "unverified")


@pytest.mark.parametrize(
    ("field", "reason"),
    [("valid_at", "not_yet_valid"), ("invalid_at", "invalidated")],
)
def test_corrupt_interval_cannot_suppress_eligible_node(store, field, reason):
    eligible = verified_node(store, "eligible")
    verified_node(store, "corrupt")
    # Simulate damaged stored data that the normal verification API rejects.
    store.conn.execute(
        f"UPDATE nodes SET {field} = ? WHERE id = ?", ("malformed", "corrupt")
    )
    store.conn.commit()
    corrupt = store.get_node("corrupt")
    store.add_edge("eligible", "corrupt", edge_type="contradicts")

    assert node_trust_decision(store, corrupt, at=AT) == TrustDecision(False, reason)
    survivors, omissions = filter_trusted_nodes(store, [corrupt, eligible], at=AT)
    assert survivors == [eligible]
    assert omissions[reason] == 1


def test_reciprocal_contradictions_report_one_conflict(store):
    left = verified_node(store, "left")
    verified_node(store, "right")
    store.add_edge("left", "right", edge_type="contradicts", bidirectional=True)

    assert node_trust_decision(store, left, at=AT) == TrustDecision(
        False, "mutual_contradiction", ("right",)
    )


@pytest.mark.parametrize("ids", [(), ("second", "first")], ids=["empty", "fully-trusted"])
def test_no_omissions_preserves_order_and_all_denial_counts(store, ids):
    nodes = [verified_node(store, node_id) for node_id in ids]
    survivors, omissions = filter_trusted_nodes(store, nodes, at=AT)
    assert tuple(node["id"] for node in survivors) == ids
    assert survivors == nodes
    assert omissions == {
        "inactive": 0,
        "unverified": 0,
        "not_yet_valid": 0,
        "invalidated": 0,
        "stale_referent": 0,
        "mutual_contradiction": 0,
    }
