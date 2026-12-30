"""Boundary cases for durable references and graph node metadata."""

from uuid import UUID

import pytest
from pydantic import ValidationError

from kindex.models import DurableSourceRef, Edge, SkillNode, TopicNode


@pytest.fixture
def source_fields(tmp_path):
    return {
        "version": 1,
        "node_id": "node-1",
        "graph_id": "12345678-1234-4234-8234-123456789abc",
        "db_path": str(tmp_path / "graph.db"),
    }


def test_valid_durable_source_ref(source_fields):
    ref = DurableSourceRef(**source_fields)

    assert ref.version == 1
    assert ref.node_id == source_fields["node_id"]
    assert ref.graph_id == UUID(source_fields["graph_id"])
    assert ref.db_path == source_fields["db_path"]


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("version", 2),
        ("node_id", ""),
        ("graph_id", "invalid-uuid"),
        ("db_path", "relative/graph.db"),
    ],
)
def test_durable_source_ref_rejects_invalid_field(source_fields, field, invalid_value):
    source_fields[field] = invalid_value

    with pytest.raises(ValidationError) as exc:
        DurableSourceRef(**source_fields)

    assert [error["loc"] for error in exc.value.errors()] == [(field,)]


def test_topic_finds_second_connection():
    topic = TopicNode(
        connects_to=[
            Edge(target="first", weight=0.25, reason="Background"),
            Edge(target="second", weight=0.75, reason="Supporting evidence"),
        ]
    )

    edge = topic.edge_to("second")

    assert edge is not None
    assert edge.target == "second"
    assert edge.weight == 0.75
    assert edge.reason == "Supporting evidence"


def test_topic_frontmatter_preserves_edge_reason_and_null_custom_field():
    topic = TopicNode(
        connects_to=[Edge(target="example", reason="Illustrates the concept")],
        custom_note=None,
    )

    frontmatter = topic.frontmatter_dict()

    assert frontmatter["connects_to"][0]["reason"] == "Illustrates the concept"
    assert frontmatter["custom_note"] is None


def test_skill_frontmatter_preserves_edge_weight():
    skill = SkillNode(connects_to=[Edge(target="example", weight=0.875)])

    assert skill.frontmatter_dict()["connects_to"][0]["weight"] == 0.875
