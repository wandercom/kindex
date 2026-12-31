"""Full context should preserve model-boat descriptions that fit together."""

import random
from copy import deepcopy

import pytest

from kindex.config import Config
from kindex.retrieve import _estimate_tokens, format_context_block
from kindex.store import Store


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path)))
    yield graph
    graph.close()


def boats(length):
    line = "model boat\nkeel and rudder\n"
    prefix = (line * (length // len(line) + 1))[:length - 1]
    return [
        {"id": "port", "title": "Port hull", "content": prefix + "A"},
        {"id": "starboard", "title": "Starboard hull", "content": prefix + "B"},
    ]


def check_pair(store, records):
    expected = deepcopy(records)
    block = format_context_block(store, records, level="full")
    assert records == expected
    lines = block.splitlines()
    for row in expected:
        assert block.count(row["title"]) == 1
        assert block.split(row["title"], 1)[1].split("\n", 1)[1].startswith(row["content"] + "\n")
        assert block.count(row["content"] + "\n") == 1
        assert sum(line.endswith(row["content"][-1]) for line in lines) == 1
    assert block.index(expected[0]["title"]) < block.index(expected[1]["title"])


@pytest.mark.parametrize("length", [599, 600, 601])
def test_description_boundary(store, length):
    check_pair(store, boats(length))


@pytest.mark.parametrize("seed", range(10))
def test_sequential_renders(store, seed):
    rng = random.Random(seed)
    records = boats(601)
    for _ in range(50):
        action = rng.choice(["reverse", "repeat", "resize"])
        if action == "reverse":
            records.reverse()
        elif action == "resize":
            records = boats(rng.choice([8, 42, 599, 600, 601, 900]))
        check_pair(store, records)


def test_full_budget(store):
    records = boats(601)
    expected = deepcopy(records)
    one = format_context_block(store, records, level="full", max_tokens_approx=250)
    assert len(one) <= 250 * 4
    assert expected[0]["content"] in one
    assert expected[1]["title"] not in one

    clipped = format_context_block(store, records, level="full", max_tokens_approx=100)
    assert len(clipped) == 403
    assert _estimate_tokens(clipped) == 100
    assert expected[0]["title"] in clipped
    assert clipped.endswith("*[truncated to fit token budget]*")
    assert records == expected


def test_dense_description_respects_default_budget(store):
    records = [{"id": "port", "title": "Port hull", "content": "1 2 3 4\n" * 1000}]
    expected = deepcopy(records)
    block = format_context_block(store, records, level="full")
    assert _estimate_tokens(block) <= 4000
    assert expected[0]["content"][:601] in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert records == expected


def test_long_description_keeps_provenance_and_constraints(store):
    store.add_node("Check ballast", node_type="constraint")
    row = {"id": "port", "title": "Port hull", "content": "keel " * 50000,
           "prov_source": "boat log"}
    block = format_context_block(store, [row], level="full")
    assert "keel " * 121 in block
    assert "*Provenance: source: boat log*" in block
    assert "### Active constraints" in block
    assert "Check ballast" in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert _estimate_tokens(block) <= 4000


def test_oversized_candidates_are_bounded_before_rendering(store, monkeypatch):
    from kindex import retrieve

    original = retrieve.graph_text
    sizes = []

    def observe(value, *args, **kwargs):
        if isinstance(value, str) and value.startswith("keel "):
            sizes.append(len(value))
        return original(value, *args, **kwargs)

    monkeypatch.setattr(retrieve, "graph_text", observe)
    rows = [{"id": str(i), "title": f"Hull {i}", "content": "keel " * 50000}
            for i in range(10)]
    block = format_context_block(store, rows, level="full")
    assert "Hull 0" in block
    assert "Hull 1" not in block
    assert sum(sizes) <= 4000 * 4 + 4
    assert _estimate_tokens(block) <= 4000


def test_tight_budget_keeps_heading_before_provenance(store):
    row = {
        "id": "port",
        "title": "Port hull",
        "weight": 0.89,
        "content": "keel " * 121,
        "prov_source": "boat log",
    }
    block = format_context_block(store, [row], level="full", max_tokens_approx=69)
    assert "#### [concept] Port hull (w=0.89)\nkeel " in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert len(block) == 279
    assert _estimate_tokens(block) == 69


def test_questions_do_not_displace_selected_description(store):
    for i in range(5):
        store.add_node(f"Question {i}", "keel " * 40, node_type="question")
    row = {
        "id": "port",
        "title": "Port hull",
        "content": "boat " * 120 + "A",
        "prov_source": "boat log",
    }
    block = format_context_block(store, [row], level="full", max_tokens_approx=356)
    assert row["content"] in block
    assert "*Provenance: source: boat log*" in block
    assert block.count("Question ") == 3
    assert block.endswith("*[truncated to fit token budget]*")
    assert _estimate_tokens(block) <= 356


def test_multiline_query_does_not_hide_metadata_when_clipping(store):
    store.add_node("Check ballast", node_type="constraint")
    row = {
        "id": "port",
        "title": "Port hull",
        "content": "keel " * 5000,
        "prov_source": "boat log",
    }
    block = format_context_block(
        store, [row], query="Compare hulls\n#### [concept] Starboard hull", level="full"
    )
    assert "#### [concept] Port hull" in block
    assert "*Provenance: source: boat log*" in block
    assert "Check ballast" in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert _estimate_tokens(block) <= 4000


def test_full_budget_preserves_blocking_constraint_and_source_at_231_tokens(store):
    store.add_node("Check ballast", node_type="constraint", extra={"action": "block"})
    row = {
        "id": "port",
        "title": "Port hull",
        "content": "keel" * 500,
        "prov_source": "boat log",
    }
    block = format_context_block(store, [row], level="full", max_tokens_approx=231)
    assert "keel" * 150 + "\n*Provenance: source: boat log*" in block
    assert "### Active constraints\n- [block] Check ballast" in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert len(block) == 927
    assert _estimate_tokens(block) == 231


@pytest.mark.parametrize("budget", [200, 223, 230, 231])
@pytest.mark.parametrize("content", ["keel" * 500, "model boat\n" * 200], ids=["solid", "multiline"])
def test_full_clips_description_before_blocking_constraint(store, budget, content):
    store.add_node("Check ballast", node_type="constraint", extra={"action": "block"})
    row = {"id": "port", "title": "Port hull", "content": content, "prov_source": "boat log"}
    block = format_context_block(store, [row], level="full", max_tokens_approx=budget)
    excerpt = block.split("Port hull (w=0.00)\n", 1)[1].split("\n*Provenance:", 1)[0]
    assert excerpt == content[:600 - 4 * (231 - budget)]
    assert "*Provenance: source: boat log*" in block
    assert "### Active constraints\n- [block] Check ballast" in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert _estimate_tokens(block) == budget
    assert row["content"] == content


@pytest.mark.parametrize("budget", [200, 250, 300])
def test_open_questions_cannot_displace_blocking_constraint_or_source(store, budget):
    store.add_node("Check ballast", node_type="constraint", extra={"action": "block"})
    for i in range(5):
        store.add_node(f"Question {i}", "keel " * 40, node_type="question")
    row = {"id": "port", "title": "Port hull", "content": "keel" * 500,
           "prov_source": "boat log"}
    block = format_context_block(store, [row], level="full", max_tokens_approx=budget)
    assert "#### [concept] Port hull (w=0.00)\nkeel" in block
    assert block.count("*Provenance: source: boat log*") == 1
    assert block.count("### Active constraints\n- [block] Check ballast") == 1
    assert block.endswith("*[truncated to fit token budget]*")
    assert _estimate_tokens(block) <= budget


def test_oversized_trigger_keeps_source_and_blocking_rule(store):
    store.add_node("Check ballast", node_type="constraint",
                   extra={"action": "block", "trigger": "launch " * 300})
    row = {"id": "port", "title": "Port hull", "content": "keel" * 500,
           "prov_source": "boat log"}
    block = format_context_block(store, [row], level="full", max_tokens_approx=300)
    assert "keel" * 150 in block
    assert "*Provenance: source: boat log*" in block
    assert "### Active constraints\n- [block] Check ballast" in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert _estimate_tokens(block) <= 300


@pytest.mark.parametrize("oversized", ["warnings", "source", "block"])
def test_full_reserves_block_and_source_independently(store, oversized):
    rule = "Check ballast" + (" before launch" * 100 if oversized == "block" else "")
    source = "boat log" + (" entry" * 200 if oversized == "source" else "")
    store.add_node(rule, node_type="constraint", extra={"action": "block"})
    for i in range(4):
        store.add_node(f"Inspect {i} " + "plank " * 30, node_type="constraint",
                       extra={"action": "warn"})
    row = {"id": "port", "title": "Port hull", "content": "keel" * 500,
           "prov_source": source}
    block = format_context_block(store, [row], level="full", max_tokens_approx=200)
    if oversized != "block":
        assert block.count("- [block] Check ballast") == 1
    if oversized != "source":
        assert block.count("*Provenance: source: boat log*") == 1
    assert "constraints omitted" in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert _estimate_tokens(block) <= 200


@pytest.mark.parametrize("budget", [60, 74, 82, 90, 120])
@pytest.mark.parametrize("rules", [(), ("Check ballast", "Secure rudder")])
def test_required_omissions_are_visible_before_description(store, budget, rules):
    for rule in rules:
        store.add_node(rule, node_type="constraint", extra={"action": "block"})
    row = {"id": "port", "title": "Port hull", "content": "keel" * 500,
           "prov_source": "boat log"}
    block = format_context_block(store, [row], level="full", max_tokens_approx=budget)
    missing = "*Provenance: source: boat log*" not in block or any(
        f"- [block] {rule}" not in block for rule in rules
    )
    if budget == 74 and rules:
        assert block.count("- [block]") == 1
        assert "Required context omitted" in block
    assert block.count("omitted") == int(missing), block
    assert block.endswith("*[truncated to fit token budget]*")
    assert _estimate_tokens(block) <= budget
