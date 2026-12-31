"""Sharp-s source spelling survives cue rebuilds and database reopens."""

import random
from contextlib import closing
from itertools import product

import pytest

from kindex.config import Config
from kindex.recall_cues import build_cues, cue_candidates
from kindex.retrieve import hybrid_search
from kindex.store import Store


def ids(store, query, **kwargs):
    return [key for key, _ in cue_candidates(store, query, **kwargs)]


def check_reads(store, exact):
    for _ in range(3):
        assert ids(store, "Weiß") == [exact, "plain"]
        assert ids(store, "Weiß", limit=1) == [exact]
        assert ids(store, "WEIẞ", limit=1) == [exact]
        assert ids(store, "Weiss") == ["plain"]
        assert ids(store, "Bruma") == []


@pytest.mark.parametrize("seed", range(10))
def test_weather_spelling(tmp_path, monkeypatch, seed):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    rng = random.Random(seed)
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store:
        store.add_node("Weiß", node_id="original", audience="private")
        build_cues(store)
        assert ids(store, "Weiß") == ["original"]

        notes = [("plain", "Weiss"), ("fog", "Bruma"), ("rain", "Regen")]
        rng.shuffle(notes)
        for key, title in notes:
            store.add_node(title, node_id=key, audience="private")
        build_cues(store)
        assert ids(store, "Weiß") == ["original", "plain"]
        assert ids(store, "Bruma") == ["fog"]

        store.update_node("original", title="Wind")
        store.update_node("fog", title="Weiß")
        assert ids(store, "Weiß") == ["plain"]
        build_cues(store)
        check_reads(store, "fog")
        assert ids(store, "Regen") == ["rain"]

    with closing(Store(config)) as reopened:
        check_reads(reopened, "fog")


def test_pasted_bullet_folded_fallback(tmp_path, monkeypatch):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.add_node("Weiss", node_id="plain", audience="private")
        build_cues(store)
        assert cue_candidates(store, "Weiß") == [("plain", 1.0)]
        assert cue_candidates(store, "\uf0b7Weiß") == [("plain", 1.0)]


def test_folded_context_and_term_budget(tmp_path, monkeypatch):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.add_node("Weiß", node_id="exact", audience="private")
        store.add_node("Weiss Regen Heute", node_id="both", audience="private")
        store.add_node("Regen", node_id="rain", audience="private")
        store.add_node("Nebel", node_id="last", audience="private")
        build_cues(store)
        assert ids(store, "Weiß Regen", limit=2) == ["exact", "both"]
        terms = " ".join(f"term{i}" for i in range(30))
        query = f"Weiß Weiss {terms}"
        assert "last" in ids(store, f"{query} Nebel")
        assert "last" not in ids(store, f"{query} extra Nebel")


def test_sharp_s_with_combining_mark_and_extra_context(tmp_path, monkeypatch):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        title = "Gru\u0308ße"
        store.add_node(title, node_id="exact", audience="private")
        build_cues(store)
        assert ids(store, title) == ["exact"]
        assert ids(store, f"{title} heute") == ["exact"]


def test_intact_ligature_fallback_with_sharp_s(tmp_path, monkeypatch):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.add_node("fiance\u0301e", node_id="whole", audience="private")
        store.add_node("e", node_id="fragment", audience="private")
        build_cues(store)
        assert ids(store, "ﬁance\u0301e") == ["whole"]
        assert ids(store, "ﬁance\u0301e Weiß", limit=1) == ["whole"]
        assert ids(store, "ﬁance\u0301e Weiß") == ["whole"]


def test_decomposed_sharp_s_falls_back_to_folded_title(tmp_path, monkeypatch):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.add_node("Gru\u0308sse", node_id="plain", audience="private")
        build_cues(store)
        assert ids(store, "Grüsse") == ["plain"]
        assert ids(store, "Gru\u0308ße") == ["plain"]


@pytest.mark.parametrize("query", ["\uf0b7Weiß heute", "ﬁnishing \uf0b7Weiß"])
def test_bullet_in_source_with_context(tmp_path, monkeypatch, query):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.add_node("\uf0b7Weiß", node_id="exact", audience="private")
        store.add_node("Weiss", node_id="plain", audience="private")
        build_cues(store)
        assert ids(store, query) == ["exact", "plain"]


def test_mixed_query_keeps_original_greek_spelling(tmp_path, monkeypatch):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.add_node("Μαΐου", node_id="month", audience="private")
        store.add_node("Weiß", node_id="exact", audience="private")
        store.add_node("Weiss", node_id="plain", audience="private")
        build_cues(store)
        assert set(ids(store, "ﬁlm Weiß Μαΐου")) == {"month", "exact", "plain"}


@pytest.mark.parametrize("title", ["Weiß", "Weiss"])
def test_last_word_after_pasted_bullet(tmp_path, monkeypatch, title):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.add_node(title, node_id="note", audience="private")
        build_cues(store)
        prefix = " ".join(f"term{i}" for i in range(31))
        assert ids(store, f"{prefix} Weiß") == ["note"]
        assert ids(store, "\uf0b7Weiß") == ["note"]
        assert ids(store, f"{prefix} \uf0b7Weiß") == ["note"]
        assert ids(store, f"extra {prefix} \uf0b7Weiß") == []


@pytest.mark.parametrize("pair", ["Weiß Weiss", "Weiss Weiß"])
def test_final_folded_slot_keeps_its_original_spelling(tmp_path, monkeypatch, pair):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.add_node("Straße", node_id="exact", audience="private")
        store.add_node("Strasse", node_id="plain", audience="private")
        build_cues(store)
        terms = " ".join(f"term{i}" for i in range(30))
        query = f"{pair} {terms} Straße"
        assert ids(store, query) == ["exact", "plain"]
        assert ids(store, query, limit=1) == ["exact"]
        assert ids(store, f"extra {query}") == []


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_ligature_and_sharp_s_rank_with_context(tmp_path, monkeypatch, reverse):
    monkeypatch.chdir(tmp_path)
    config = Config(data_dir=str(tmp_path / "data"))
    notes = [
        ("exact", "Weiß", "Kurzﬁlm aus Berlin über eine Schauspielerin, die nach vielen "
                          "Jahren in ihre Heimat zurückkehrt und dort ihre alte Schule besucht."),
        ("plain", "Weiss", "Kurzﬁlm"),
    ]
    if reverse:
        notes.reverse()
    # "aus" interrupts the phrase, so the OR search needs Berlin to rank the longer note.
    query = "Weiß Kurzﬁlm Berlin"
    with closing(Store(config)) as store:
        for key, title, content in notes:
            store.add_node(title, content=content, node_id=key, audience="private")
        build_cues(store)
        assert cue_candidates(store, query, limit=1) == [("exact", 1.0)]

        store.update_node("exact", intent="Review the film")
        assert ids(store, query, limit=1) == ["plain"]
        assert build_cues(store)["built"] == 1
        assert ids(store, query) == ["exact", "plain"]

    with closing(Store(config, read_only=True)) as reopened:
        assert cue_candidates(reopened, query, limit=1) == [("exact", 1.0)]
        # Even with Weiss first, the spellings share one slot and Berlin fits in slot 32.
        prefix = " ".join(f"term{i}" for i in range(29))
        assert ids(reopened, f"{prefix} Weiss {query}", limit=1) == ["exact"]

        config.recall_cues.candidate_limit = 1
        for enabled in (False, True):
            config.recall_cues.enabled = enabled
            hits = hybrid_search(reopened, query, top_k=1, use_vectors=False)
            assert [hit["id"] for hit in hits] == ["exact"]


@pytest.fixture
def weather_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return Config(data_dir=str(tmp_path / "data"))


@pytest.mark.parametrize("seed", range(10))
def test_selective_rebuild_and_read_only_reopen(weather_config, seed):
    rng = random.Random(seed)
    exact = rng.choice(["Weiß", "Straße", "Grüße", "Maß"])
    plain = exact.replace("ß", "ss")
    notes = [("fog", "Bruma"), ("plain", plain), ("rain", "Regen")]
    rng.shuffle(notes)
    with closing(Store(weather_config)) as store:
        for key, title in notes:
            store.add_node(title, node_id=key, audience="private")
        build_cues(store)
        assert ids(store, exact) == ["plain"]
        store.update_node("fog", title=exact)
        assert [row["id"] for row in store.fts_search(exact)] == ["fog"]
        assert ids(store, "Bruma") == []
        assert ids(store, exact) == ["plain"]
        assert build_cues(store, node_ids=["fog"])["built"] == 1
        assert ids(store, exact) == ["fog", "plain"]

    with closing(Store(weather_config, read_only=True)) as reopened:
        for _ in range(3):
            assert ids(reopened, exact, limit=1) == ["fog"]
            assert ids(reopened, plain) == ["plain"]
            assert ids(reopened, "Regen") == ["rain"]


def test_expanding_context_does_not_outrank_sharp_s(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="exact", content=(
            "Die Wetterstation meldet nach einer langen Nacht mit Regen und Wind "
            "am frühen Morgen zum ersten Mal seit vielen Tagen wieder klare Sicht "
            "über İstanbul."
        ))
        store.add_node("Weiss İstanbul", node_id="plain")
        build_cues(store)
        assert ids(store, "Weiß Istanbul", limit=1) == ["exact"]
        assert ids(store, "Weiß İstanbul", limit=1) == ["exact"]
        assert ids(store, "Weiß İstanbul") == ["exact", "plain"]
        assert ids(store, "Weiß İstanbul ﬁlm", limit=1) == ["exact"]


def test_pasted_bullet_keeps_exact_source_at_word_limit(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("\uf0b7Weiß", node_id="exact")
        store.add_node("Weiss", node_id="plain")
        store.add_node("Nebel", node_id="last")
        build_cues(store)
        first_thirty = " ".join(f"w{i}" for i in range(30))
        terms = f"{first_thirty} w30"
        query = f"\uf0b7Weiß {terms}"
        assert ids(store, query) == ["exact", "plain"]
        assert ids(store, f"{query} Nebel") == ["exact", "plain"]
        assert ids(store, f"{terms} \uf0b7Weiß", limit=1) == ["exact"]
        assert ids(store, f"{terms} Nebel \uf0b7Weiß") == ["last"]
        assert "last" in ids(store, f"\uf0b7Weiß {first_thirty} Nebel")

        store.update_node("plain", title="\uf0b7Weiss")
        build_cues(store, node_ids=["plain"])
        assert ids(store, query) == ["exact", "plain"]


def test_pasted_sharp_s_and_ligature_in_one_word(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("\uf0b7Weißﬁsch", node_id="pasted")
        store.add_node("Weißﬁsch", node_id="bare")
        store.add_node("Weissfisch", node_id="plain")
        build_cues(store)
        assert ids(store, "\uf0b7Weißﬁsch heute") == ["pasted", "bare", "plain"]


def test_filtered_exact_matches_leave_room_for_folded_fallback(weather_config):
    with closing(Store(weather_config)) as store:
        private = [f"private-{i}" for i in range(2048)]
        for key in private:
            store.add_node("Weiß", content="Regen", node_id=key, audience="private")
        store.add_node("Weiss", content="Regen", node_id="plain", audience="team")
        for start in range(0, len(private), 1000):
            batch = private[start:start + 1000]
            assert build_cues(store, node_ids=batch, limit=1000)["built"] == len(batch)
        assert build_cues(store, node_ids=["plain"])["built"] == 1

        def allowed(node):
            return node["audience"] == "team"

        assert len(ids(store, "Weiß?", limit=100)) == 100
        with pytest.raises(ValueError):
            cue_candidates(store, "Weiß", limit=101)
        assert ids(store, "Weiß", node_filter=allowed) == ["plain"]
        assert ids(store, "Weiß?", node_filter=allowed) == ["plain"]
        # The phrase, exact word and folded context all hit the private rows.
        assert ids(store, "Weiß Regen", node_filter=allowed) == ["plain"]


def test_plain_query_does_not_expand_to_sharp_s(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="note")
        build_cues(store)
        assert ids(store, "Weiss") == []
        store.update_node("note", title="Weiss")
        assert ids(store, "Weiß") == []
        build_cues(store, node_ids=["note"])
        assert ids(store, "Weiss") == ["note"]
        assert ids(store, "Weiß") == ["note"]


@pytest.mark.parametrize(("title", "plain"), [
    ("Weiß🤍", "Weiss"),
    ("🤍Weiß", "Weiss"),
    ("Weißﬁsch🧊", "Weissfisch"),
    ("Weiß☀", "Weiss"),
])
def test_symbol_next_to_original_spelling(weather_config, title, plain):
    with closing(Store(weather_config)) as store:
        store.add_node(plain, node_id="plain")
        store.add_node(title, node_id="original")
        build_cues(store)
        assert ids(store, title, limit=1) == ["original"]
        assert ids(store, title) == ["original", "plain"]
        assert ids(store, title, node_filter=lambda node: node["id"] != "original") == ["plain"]


@pytest.mark.parametrize("title", ["Weiß🤍", "🤍Weiß", "Weißﬁsch🧊"])
def test_symbol_stays_with_folded_word_in_context(weather_config, title):
    with closing(Store(weather_config)) as store:
        store.add_node(title, node_id="original")
        store.add_node(title.casefold(), node_id="folded")
        build_cues(store)
        prefix = " ".join(f"w{i}" for i in range(31))
        for query in (title, f"{title} heute", f"{prefix} {title}"):
            assert ids(store, query) == ["original", "folded"]
        assert ids(store, f"extra {prefix} {title}") == []


def test_dotted_i_context_shares_a_folded_slot(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="original")
        store.add_node("Weiss", node_id="plain")
        build_cues(store)
        terms = " ".join(f"w{i}" for i in range(30))
        for pair in ("TAKSİ taksi", "taksi TAKSİ"):
            query = f"{pair} {terms} Weiß"
            assert ids(store, query) == ["original", "plain"]
            assert ids(store, f"extra {query}") == []


@pytest.mark.parametrize("title", ["ﬁlm\uf0b7Weiß", "Weiß\uf0b7ﬁlm"])
def test_private_use_inside_ligature_and_sharp_s_word(weather_config, title):
    with closing(Store(weather_config)) as store:
        store.add_node(title, node_id="original")
        store.add_node(title.casefold(), node_id="plain")
        store.add_node("Nebel", node_id="last")
        build_cues(store)
        first_thirty = " ".join(f"w{i}" for i in range(30))
        prefix = f"{first_thirty} w30"
        assert ids(store, f"{prefix} {title}") == ["original", "plain"]
        assert ids(store, f"{prefix} \uf0b7{title}") == ["original", "plain"]
        assert ids(store, f"extra {prefix} {title}") == []
        assert "last" in ids(store, f"{title} {first_thirty} Nebel")
        assert "last" not in ids(store, f"{title} {prefix} Nebel")


@pytest.mark.parametrize("seed", range(10))
def test_competing_sources_survive_rebuild_together(weather_config, seed):
    notes = [("original", "Weiß"), ("plain", "Weiss"), ("fog", "Bruma"), ("rain", "Regen")]
    random.Random(seed).shuffle(notes)
    with closing(Store(weather_config)) as store:
        for key, title in notes:
            store.add_node(title, node_id=key, audience="private")
        build_cues(store)
        assert ids(store, "Weiß") == ["original", "plain"]
        store.update_node("fog", title="Weiß")
        assert ids(store, "Bruma") == []
        assert ids(store, "Weiß") == ["original", "plain"]
        assert build_cues(store)["built"] == 1
        assert ids(store, "Weiß") == ["fog", "original", "plain"]

    with closing(Store(weather_config, read_only=True)) as reopened:
        for _ in range(3):
            assert ids(reopened, "Weiß", limit=2) == ["fog", "original"]
            assert ids(reopened, "WEIẞ") == ["fog", "original", "plain"]
            assert ids(reopened, "Weiss") == ["plain"]
            assert ids(reopened, "Regen") == ["rain"]


@pytest.mark.parametrize(("title", "query"), [
    ("Weiß🤍Blau", "Weiß🤍Blau"),
    ("Weiß🤍Blau", "Weiß🤍Blau heute"),
    ("Blau🤍Weiß", "heute Blau🤍Weiß"),
    ("Weiß🤍", "Weiß🤍–Blau"),
])
def test_symbol_between_letters_keeps_both_spellings(weather_config, title, query):
    with closing(Store(weather_config)) as store:
        store.add_node(title.replace("ß", "ss"), node_id="folded")
        store.add_node(title, node_id="original")
        build_cues(store)
        assert ids(store, query) == ["original", "folded"]
        assert ids(store, query, limit=1) == ["original"]
        assert ids(store, query, node_filter=lambda node: node["id"] != "original") == ["folded"]


def test_trailing_symbol_keeps_bulleted_ligature_spellings(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("\uf0b7Weißﬁsch", node_id="original")
        store.add_node("\uf0b7Weissfisch", node_id="folded")
        build_cues(store)
        assert ids(store, "\uf0b7Weißﬁsch🧊") == ["original", "folded"]
        store.add_node("\uf0b7Weißﬁsch🧊", node_id="with-symbol")
        build_cues(store)
        assert ids(store, "\uf0b7Weißﬁsch🧊 heute", limit=1) == ["with-symbol"]


@pytest.mark.parametrize("pair", ["Gru\u0308ße Gru\u0308sse", "Gru\u0308sse Gru\u0308ße"])
def test_decomposed_pair_shares_folded_term_budget(weather_config, pair):
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss", node_id="plain")
        build_cues(store)
        # The folded word contributes the two plain terms "gru" and "sse".
        terms = " ".join(f"w{i}" for i in range(29))
        query = f"{pair} {terms} Weiß"
        assert ids(store, query) == ["plain"]
        store.add_node("Weiß", node_id="exact")
        build_cues(store)
        assert ids(store, query) == ["exact", "plain"]
        assert ids(store, f"extra {query}") == []


@pytest.mark.parametrize("separator", [" ", "-", "–", "—", "…"],
                         ids=["space", "hyphen", "en-dash", "em-dash", "ellipsis"])
@pytest.mark.parametrize(("title", "context_first"), [
    ("Weiß🤍Blau", False),
    ("Blau🤍Weiß", True),
], ids=["suffix", "prefix"])
def test_sharp_s_compound_next_to_context(weather_config, title, context_first, separator):
    query = f"heute{separator}{title}" if context_first else f"{title}{separator}heute"
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss", node_id="plain", audience="private")
        store.add_node(title.replace("ß", "ss"), node_id="folded", audience="private")
        store.add_node(title, node_id="original", audience="private")
        build_cues(store)
        assert ids(store, query, limit=1) == ["original"]
        hits = ids(store, query)
        assert hits[0] == "original"
        assert sorted(hits[1:]) == ["folded", "plain"]
        assert ids(store, query, node_filter=lambda node: node["id"] != "plain") == [
            "original", "folded",
        ]


@pytest.mark.parametrize("wording", [
    {"aka": ["Weiß🤍Blau"]},
    {"content": "Weiß🤍Blau"},
], ids=["alias", "content"])
def test_sharp_s_in_supported_wording(weather_config, wording):
    query = "gestern–Weiß🤍Blau–heute"
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss🤍Blau", node_id="folded")
        store.add_node("Bruma", node_id="fog")
        build_cues(store)
        assert ids(store, query) == ["folded"]
        store.update_node("fog", **wording)
        assert ids(store, query) == ["folded"]
        assert build_cues(store, node_ids=["fog"])["built"] == 1
        assert ids(store, query) == ["fog", "folded"]

    with closing(Store(weather_config, read_only=True)) as reopened:
        for _ in range(3):
            assert ids(reopened, query) == ["fog", "folded"]


@pytest.mark.parametrize("separator", [" ", "→", "\u200b"],
                         ids=["space", "arrow", "zero-width-space"])
def test_sharp_s_word_before_separate_context(weather_config, separator):
    title = "Weiß🤍Blau"
    query = f"{title}{separator}heute"
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss🤍Blau", node_id="folded", audience="private")
        store.add_node("Bruma", node_id="fog", audience="private")
        build_cues(store)
        assert ids(store, query) == ["folded"]
        store.update_node("fog", title=title)
        assert ids(store, query) == ["folded"]
        assert build_cues(store, node_ids=["fog"])["built"] == 1
        assert ids(store, query) == ["fog", "folded"]

    with closing(Store(weather_config, read_only=True)) as reopened:
        for _ in range(3):
            assert ids(reopened, query, limit=1) == ["fog"]
            assert ids(reopened, query) == ["fog", "folded"]
            assert ids(reopened, query, node_filter=lambda n: n["id"] != "fog") == ["folded"]


@pytest.mark.parametrize("query", ["Cafe Weiß", "Cafe\u0301Weiß"],
                         ids=["space", "combining-acute"])
def test_sharp_s_part_precedes_its_own_folded_match(weather_config, query):
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss", node_id="plain", audience="private")
        store.add_node("Weiß", node_id="original", audience="private")
        build_cues(store)
        assert [row["id"] for row in store.fts_search(query)] == ["original"]
        assert ids(store, query, limit=1) == ["original"]
        assert ids(store, query) == ["original", "plain"]
        assert ids(store, query, node_filter=lambda n: n["id"] != "original") == ["plain"]
        prefix = " ".join(f"w{i}" for i in range(30))
        assert ids(store, f"{prefix} {query}") == ["original", "plain"]
        assert ids(store, f"extra {prefix} {query}") == []


@pytest.mark.parametrize("separator", ["→", "\u200b", "\u0338", "\ufe0f", "☀", "💙", "_"],
                         ids=["arrow", "zero-width-space", "overlay", "variation", "sun", "heart",
                              "underscore"])
def test_sharp_s_compound_between_separators(weather_config, separator):
    title = "Blau🤍Weiß"
    query = f"gestern{separator}{title}{separator}heute"
    with closing(Store(weather_config)) as store:
        store.add_node(title.casefold(), node_id="folded")
        store.add_node(title, node_id="original")
        build_cues(store)
        assert ids(store, query) == ["original", "folded"]


def test_full_query_precedes_sharp_s_part_at_underscore(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="part")
        store.add_node("Weiß_Blau", node_id="whole")
        store.add_node("Weiss_Blau", node_id="folded")
        build_cues(store)
        assert ids(store, "Weiß_Blau", limit=1) == ["whole"]
        assert ids(store, "Weiß_Blau") == ["whole", "part", "folded"]
        assert ids(store, "Weiss_Blau") == ["folded"]


@pytest.mark.parametrize("word", [
    "Cafe\u0301Weiß", "Weiß\u0301Blau", "Gru\u0308WEIẞ\u0301Blau", "Groß\u0301Weiß",
])
def test_marked_word_keeps_whole_spelling_and_sharp_s_parts(weather_config, word):
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss", node_id="plain")
        store.add_node("Weiß", node_id="part")
        store.add_node(word, node_id="whole")
        build_cues(store)
        query = f"{word} heute"
        assert ids(store, query) == ["whole", "part", "plain"]
        assert ids(store, query, limit=1) == ["whole"]
        assert ids(store, query, node_filter=lambda n: n["id"] != "whole") == ["part", "plain"]

        store.add_node(f"\uf0b7{word}", node_id="with-bullet")
        build_cues(store)
        assert ids(store, f"\uf0b7{query}") == ["with-bullet", "whole", "part", "plain"]


def test_quoted_word_with_two_sharp_s_letters(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("Fussballstrasse", node_id="plain")
        store.add_node("Fußballstraße", node_id="original")
        build_cues(store)
        assert ids(store, '"Fußballstraße"') == ["original", "plain"]
        assert ids(store, '"Fussballstrasse"') == ["plain"]


@pytest.mark.parametrize("marker", ["", "•", "\uf0b7"], ids=["none", "bullet", "pasted"])
@pytest.mark.parametrize("title", ["Weiß", "Weiß🤍Blau"], ids=["simple", "compound"])
def test_symbol_after_list_marker(weather_config, marker, title):
    query = marker + title
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss", node_id="plain")
        store.add_node("Bruma", node_id="fog")
        build_cues(store)
        assert ids(store, query) == ["plain"]
        store.update_node("fog", title=title)
        assert ids(store, query) == ["plain"]
        assert build_cues(store, node_ids=["fog"])["built"] == 1
        assert ids(store, query) == ["fog", "plain"]

    with closing(Store(weather_config, read_only=True)) as reopened:
        for _ in range(3):
            assert ids(reopened, query, limit=1) == ["fog"]
            assert ids(reopened, query) == ["fog", "plain"]
            assert ids(reopened, query, node_filter=lambda n: n["id"] != "fog") == ["plain"]


@pytest.mark.parametrize("suffix", ["ᾳ", "α\u0345"], ids=["composed", "decomposed"])
def test_folded_fallback_with_iota_subscript(weather_config, suffix):
    query = "Weiß" + suffix
    with closing(Store(weather_config)) as store:
        store.add_node("weissαι", node_id="plain")
        build_cues(store)
        assert ids(store, query) == ["plain"]
        store.add_node(query, node_id="original")
        build_cues(store)
        assert ids(store, f"{query} heute") == ["original", "plain"]


@pytest.mark.parametrize("prefix", ["TAKSİ", "TAKSI\u0307"], ids=["composed", "decomposed"])
def test_sharp_s_after_dotted_i(weather_config, prefix):
    query = prefix + "Weiß"
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss", node_id="plain")
        store.add_node("Weiß", node_id="original")
        build_cues(store)
        assert [row["id"] for row in store.fts_search(query)] == ["original"]
        assert ids(store, query, limit=1) == ["original"]
        assert ids(store, query) == ["original", "plain"]
        assert ids(store, query, node_filter=lambda n: n["id"] != "original") == ["plain"]
        terms = " ".join(f"w{i}" for i in range(30))
        assert ids(store, f"{terms} {query}") == ["original", "plain"]
        assert ids(store, f"extra {terms} {query}") == []


@pytest.mark.parametrize("title", ["Weiß🤍Blau", "Blau🤍Weiß", "Weiß🤍", "🤍Weiß"])
def test_pasted_marker_keeps_indexed_symbols_and_prefers_full_token(weather_config, title):
    marked = "\uf0b7" + title
    with closing(Store(weather_config)) as store:
        store.add_node(marked, node_id="marked")
        store.add_node(title, node_id="bare")
        store.add_node(title.casefold(), node_id="folded")
        build_cues(store)
        assert ids(store, f"{marked} heute") == ["marked", "bare", "folded"]


def test_expansion_before_dotted_i_keeps_the_last_term(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="original")
        store.add_node("Weiss", node_id="plain")
        build_cues(store)
        terms = " ".join(f"w{i}" for i in range(30))
        query = f"{terms} GroßİWeiß"
        assert ids(store, query) == ["original", "plain"]
        assert ids(store, f"extra {query}") == []


@pytest.mark.parametrize(("query", "fallback"), [
    ("WeißᾷBlau", "weissα"),
    ("WeißᾷBlau", "ιblau"),
    ("Weiß α\u0345", "αι"),
    ("Weiß TAKSİBlau", "Blau"),
])
def test_folded_terms_keep_their_own_boundaries(weather_config, query, fallback):
    with closing(Store(weather_config)) as store:
        store.add_node(fallback, node_id="fallback")
        build_cues(store)
        assert ids(store, query) == ["fallback"]
        store.add_node(query, node_id="original")
        build_cues(store)
        assert ids(store, query) == ["original", "fallback"]


@pytest.mark.parametrize("seed", range(10))
def test_complete_phrase_and_last_independent_term(weather_config, seed):
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(31)]
    rng.shuffle(words)
    prefix = " ".join(words)
    phrase = f"{prefix} Regen Weiß"
    notes = [("original", "Weiß"), ("plain", "Weiss"), ("rain", "Regen")]
    rng.shuffle(notes)
    with closing(Store(weather_config)) as store:
        for key, title in notes:
            store.add_node(title, node_id=key, audience="private")
        build_cues(store)
        assert ids(store, f"{prefix} Weiß") == ["original", "plain"]
        assert ids(store, phrase) == ["rain"]
        # The complete source phrase can still match beyond the OR limit.
        store.add_node(phrase, node_id="phrase", audience="private")
        build_cues(store, node_ids=["phrase"])
        assert ids(store, phrase) == ["phrase", "rain"]


@pytest.mark.parametrize("context", ["İstanbul", "Μαΐου"])
def test_ligature_query_counts_context_before_folding(weather_config, context):
    prefix = " ".join(f"w{i}" for i in range(29))
    query = f"{prefix} ﬁlm {context} Weiß"
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss", node_id="plain")
        build_cues(store)
        assert ids(store, query) == ["plain"]
        store.add_node("Weiß", node_id="original")
        build_cues(store)
        assert ids(store, query) == ["original", "plain"]
        assert ids(store, f"extra {query}") == []
        # Without a ligature the ordinary folded search counts both parts.
        assert ids(store, f"{prefix} film {context} Weiß") == []


@pytest.mark.parametrize("context", ["Cafe\u0301", "TAKSİ"])
def test_identifier_suffix_needs_its_own_term_slot(weather_config, context):
    prefix = " ".join(f"w{i}" for i in range(30))
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="original")
        store.add_node("Weiss", node_id="plain")
        build_cues(store)
        query = f"{prefix} {context}_Weiß"
        assert ids(store, query) == ["original", "plain"]
        assert ids(store, f"extra {query}") == []


def test_mixed_query_keeps_distinct_ligature_terms(weather_config):
    prefix = " ".join(f"w{i}" for i in range(30))
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="original")
        store.add_node("Weiss", node_id="plain")
        build_cues(store)
        assert ids(store, f"{prefix} ﬁlm ﬁLM Weiß") == ["original", "plain"]
        assert ids(store, f"{prefix} ﬁlm Weiss Weiß") == ["original", "plain"]
        # FTS5 indexes a ligature and its expansion as different words.
        assert ids(store, f"{prefix} ﬁlm film Weiß") == []
        assert ids(store, f"{prefix} film ﬁlm Weiß") == []


@pytest.mark.parametrize("middle", ["Cafe\u0301", "TAKSİ"])
def test_cutoff_inside_identifier_preserves_earlier_sharp_s(weather_config, middle):
    prefix = " ".join(f"w{i}" for i in range(30))
    with closing(Store(weather_config)) as store:
        for title in ("Groß", "Gross", "Weiß", "Weiss"):
            store.add_node(title, node_id=title)
        build_cues(store)
        query = f"{prefix} Groß_{middle}_Weiß"
        assert set(ids(store, query)) == {"Groß", "Gross", "Weiß", "Weiss"}
        assert ids(store, f"extra {query}") == ["Groß", "Gross"]


@pytest.mark.parametrize(("context", "first"), [("İstanbul", "i"), ("Μαΐου", "μαι")])
def test_unsplit_context_waits_for_its_last_folded_term(weather_config, context, first):
    prefix = " ".join(f"w{i}" for i in range(29))
    with closing(Store(weather_config)) as store:
        store.add_node(context, node_id="whole")
        store.add_node(first, node_id="part")
        build_cues(store)
        query = f"Weiß {prefix} {context}"
        assert set(ids(store, query)) == {"whole", "part"}
        assert ids(store, f"extra {query}") == ["part"]
        assert ids(store, f"ﬁlm {query}") == ["whole"]


@pytest.mark.parametrize(("part", "suffix"), [
    ("Weiß", "Blau"),
    ("Blau🤍Weiß", "Grau"),
    ("Weiß🤍Blau", "Grau"),
    ("Weiß", "Blau🤍Grau"),
])
def test_mixed_query_prefers_complete_sharp_s_identifier(weather_config, part, suffix):
    title = f"{part}_{suffix}"
    with closing(Store(weather_config)) as store:
        store.add_node(part, node_id="part")
        store.add_node(title, node_id="whole")
        store.add_node(title.casefold(), node_id="folded")
        build_cues(store)
        for query in (f"ﬁlm {title}", f"{title} heute", f"\uf0b7{title} heute"):
            assert ids(store, query, limit=1) == ["whole"]
            assert ids(store, query) == ["whole", "part", "folded"]


@pytest.mark.parametrize(("title", "left", "right"), [
    ("WeißᾷBlau", "weissα", "ιblau"),
    ("\uf0b7WeißﬁschᾷBlau", "\uf0b7weissfischα", "ιblau"),
    ("ﬁlmᾷWeiß\uf0b7", "filmα", "ιweiss\uf0b7"),
])
def test_mixed_query_keeps_independent_folded_terms(weather_config, title, left, right):
    with closing(Store(weather_config)) as store:
        store.add_node(left, node_id="left")
        store.add_node(right, node_id="right")
        build_cues(store)
        # Folding ᾷ inserts a combining mark that separates unicode61 words.
        query = f"ﬁlm {title}"
        assert set(ids(store, query)) == {"left", "right"}
        prefix = " ".join(f"Term{i}" for i in range(30))
        assert set(ids(store, f"{prefix} {query}")) == {"left", "right"}
        assert ids(store, f"extra {prefix} {query}") == []
        store.add_node(title, node_id="whole")
        build_cues(store)
        assert ids(store, query, limit=1) == ["whole"]
        assert set(ids(store, query)) == {"whole", "left", "right"}


def test_ligature_inside_sharp_s_word_keeps_literal_context(weather_config):
    with closing(Store(weather_config)) as store:
        store.add_node("ꮳꮃꭹ", node_id="literal")
        store.add_node("Weissfisch", node_id="folded")
        build_cues(store)
        assert ids(store, "ﬁlm ꮳꮃꭹ") == ["literal"]
        query = "Weißﬁsch ꮳꮃꭹ"
        assert set(ids(store, query)) == {"literal", "folded"}
        store.add_node("Weißﬁsch", node_id="exact")
        build_cues(store)
        assert ids(store, query, limit=1) == ["exact"]
        assert set(ids(store, query)) == {"exact", "literal", "folded"}
        # SQLite distinguishes the two case forms. Keep the folded alternative too.
        store.update_node("literal", title="ᏣᎳᎩ")
        build_cues(store, node_ids=["literal"])
        assert set(ids(store, query)) == {"exact", "literal", "folded"}


@pytest.mark.parametrize("seed", range(10))
def test_spelling_rotation(weather_config, seed):
    rng = random.Random(seed)
    spellings = ["Weiß", "GROẞ", "Straße", "Fußweg", "Grüße"]
    rng.shuffle(spellings)
    with closing(Store(weather_config)) as store:
        store.add_node("Bruma", node_id="fog", audience="private")
        store.add_node("Regen", node_id="plain", audience="private")
        build_cues(store)
        for title in spellings:
            store.update_node("fog", title=title)
            store.update_node("plain", title=title.casefold())
            assert ids(store, title) == []
            assert build_cues(store)["built"] == 2
            assert ids(store, title) == ["fog", "plain"]
            assert ids(store, title.casefold()) == ["plain"]

    with closing(Store(weather_config, read_only=True)) as reopened:
        last = spellings[-1]
        for _ in range(3):
            assert ids(reopened, last, limit=1) == ["fog"]
            assert ids(reopened, last) == ["fog", "plain"]
            assert ids(reopened, last.casefold()) == ["plain"]


@pytest.mark.parametrize("suffix", ["ᾳ", "α\u0345"], ids=["composed", "decomposed"])
def test_compound_with_iota(weather_config, suffix):
    title = "Weiß🤍" + suffix
    with closing(Store(weather_config)) as store:
        store.add_node("weiss🤍αι", node_id="folded")
        store.add_node("Bruma", node_id="fog")
        build_cues(store)
        assert ids(store, title) == ["folded"]
        store.update_node("fog", title=title)
        assert ids(store, title) == ["folded"]
        assert build_cues(store, node_ids=["fog"])["built"] == 1
        assert ids(store, title) == ["fog", "folded"]

    with closing(Store(weather_config, read_only=True)) as reopened:
        for query in (title, f"{title} heute", f"ﬁlm {title}"):
            assert ids(reopened, query, limit=1) == ["fog"]
            assert ids(reopened, query) == ["fog", "folded"]
            assert ids(reopened, query, node_filter=lambda n: n["id"] != "fog") == ["folded"]


@pytest.mark.parametrize("context", ["", "ﬁlm ", "ﬁlm ꮳꮃꭹweiss ᏣᎳᎩweiss "],
                         ids=["plain", "ligature", "competing-context"])
def test_distinct_indexed_case_variants(weather_config, context):
    upper, lower = "ᏣᎳᎩWeiß", "ꮳꮃꭹWeiß"
    assert upper.casefold() == lower.casefold()
    with closing(Store(weather_config)) as store:
        store.add_node(lower, node_id="literal")
        store.add_node(lower.casefold(), node_id="folded")
        build_cues(store)
        queries = [f"{context}{upper} {lower}", f"{context}{lower} {upper}"]
        for query in queries:
            assert ids(store, query, limit=1) == ["literal"]
            assert ids(store, query) == ["literal", "folded"]
        store.add_node(upper, node_id="other")
        build_cues(store, node_ids=["other"])
        for query in queries:
            assert set(ids(store, query, limit=2)) == {"literal", "other"}


@pytest.mark.parametrize("letters", ["Wetter", "ÄÖÜäöü", "ΣԵДẞÄΣ"],
                         ids=["ascii", "accented", "mixed"])
def test_case_variants_leave_room_for_other_sharp_s_terms(weather_config, letters):
    # These 64 spellings all match the same unicode61 token.
    forms = product(*(char.upper() + char.lower() for char in letters))
    prefix = " ".join("".join(chars) + "ß" for chars in forms)
    terms = " ".join(f"w{i}" for i in range(30))
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="literal")
        store.add_node("Weiss", node_id="folded")
        build_cues(store)
        assert ids(store, f"{prefix} {terms} Weiß") == ["literal", "folded"]
        assert ids(store, f"{prefix} {terms} extra Weiß") == []

        store.update_node("literal", title="ꮳꮃꭹWeiß")
        store.update_node("folded", title="ᏣᎳᎩweiss")
        build_cues(store)
        pair = "ᏣᎳᎩWeiß ꮳꮃꭹWeiß"
        assert ids(store, f"{prefix} {terms} {pair}") == ["literal", "folded"]
        assert ids(store, f"{prefix} {terms} extra {pair}") == []


@pytest.mark.parametrize("seed", range(10))
def test_source_with_both_spellings_is_returned_once(weather_config, seed):
    notes = [("plain", "Weiss"), ("both", "Weiß Weiss"), ("rain", "Regen")]
    random.Random(seed).shuffle(notes)
    with closing(Store(weather_config)) as store:
        store.add_node("Weiß", node_id="exact", audience="private")
        build_cues(store)
        assert ids(store, "Weiss") == []
        for key, title in notes:
            store.add_node(title, node_id=key, audience="private")
        build_cues(store)
        hits = ids(store, "Weiß")
        assert sorted(hits[:2]) == ["both", "exact"]
        assert hits[2:] == ["plain"]
        assert sorted(ids(store, "Weiss")) == ["both", "plain"]
        assert ids(store, "Regen") == ["rain"]


@pytest.mark.parametrize(("count", "forms"), [
    (22, ("Großstraße", "Grossstraße", "Großstrasse")),
    (31, ("ßß", "ssß", "ßss")),
], ids=["23-terms", "32-terms"])
def test_compound_variants_leave_room_for_later_spelling(weather_config, count, forms):
    # Three literal spellings per compound share one folded term.
    prefix = [f"{form}{i}" for i in range(count) for form in forms]
    query = " ".join([*prefix, "Weiß"])
    assert len(set(query.casefold().split())) == count + 1
    with closing(Store(weather_config)) as store:
        store.add_node("Weiss", node_id="plain")
        store.add_node("Bruma", node_id="fog")
        build_cues(store)
        assert ids(store, query) == ["plain"]
        store.update_node("fog", title="Weiß")
        assert [row["id"] for row in store.fts_search(query)] == ["fog"]
        assert ids(store, query) == ["plain"]
        assert build_cues(store, node_ids=["fog"])["built"] == 1

    with closing(Store(weather_config, read_only=True)) as reopened:
        for _ in range(3):
            assert ids(reopened, query) == ["fog", "plain"]
            assert ids(reopened, query, limit=1) == ["fog"]
        padding = " ".join(f"w{i}" for i in range(32 - count))
        assert ids(reopened, f"{padding} {query}") == []


@pytest.mark.parametrize("marker", ["", "\uf0b7"], ids=["bare", "pasted"])
def test_each_admitted_compound_keeps_its_literal_spellings(weather_config, marker):
    forms = ("Großstraße", "Grossstraße", "Großstrasse")
    words = [f"{marker}{form}{i}" for i in range(31) for form in forms]
    with closing(Store(weather_config)) as store:
        for word in words:
            store.add_node(word, node_id=word)
        store.add_node(words[-1].casefold(), node_id="plain")
        assert build_cues(store)["built"] == len(words) + 1
        for context in ("", "ﬁlm "):
            hits = ids(store, context + " ".join(words), limit=100)
            assert sorted(hits[:-1]) == sorted(words)
            assert hits[-1] == "plain"


@pytest.mark.parametrize(("word", "term_count"), [("Weißﬁsch", 1), ("Weiß🤍ﬁsch", 2)])
def test_trailing_separators_keep_marked_alias_at_cue_limit(weather_config, word, term_count):
    alias = "\uf0b7" + word.ljust(237, "a")
    assert (len(alias), len(alias.casefold())) == (238, 240)
    with closing(Store(weather_config)) as store:
        store.add_node("Bruma", aka=[alias], node_id="exact")
        store.add_node("Regen", aka=[alias.casefold()], node_id="folded")
        assert build_cues(store)["built"] == 2
        for spelling, key in [(alias, "exact"), (alias.casefold(), "folded")]:
            rows = store.conn.execute(
                "SELECT source_id FROM recall_cues_fts WHERE recall_cues_fts MATCH ?",
                (f'"{spelling}___"',),
            )
            assert [row[0] for row in rows] == [key]

    with closing(Store(weather_config, read_only=True)) as reopened:
        # The heart separates two OR terms even though unicode61 indexes
        # the complete alias as one word. Exercise each side of the cutoff.
        compounds = [f"ßß{i} ssß{i} ßss{i}" for i in range(32)]
        prefix = " ".join(compounds[:32 - term_count])
        last = f"{prefix} {alias}___"
        for query in (alias, alias + "__", alias + "___", "___" + alias, last):
            assert ids(reopened, query) == ["exact", "folded"]
            assert ids(reopened, query, limit=1) == ["exact"]
            assert ids(reopened, query, node_filter=lambda n: n["id"] != "exact") == ["folded"]
        assert ids(reopened, f"extra {last}") == []
        beyond = " ".join(compounds[:33 - term_count])
        assert ids(reopened, f"{beyond} {alias}___") == []


@pytest.mark.parametrize(("query", "preferred", "short", "ordinary"), [
    ("Weiß Kurzﬁlm Berlin", "Weiß Kurzﬁlm aus Berlin", "Weiß", ["preferred"]),
    ("Weiß İstanbul", "Weiss İstanbul", "İstanbul", []),
], ids=["literal-with-context", "folded-with-context"])
def test_context_at_candidate_limit(weather_config, query, preferred, short, ordinary):
    weather_config.recall_cues.candidate_limit = 1
    with closing(Store(weather_config)) as store:
        store.add_node(short, node_id="short", audience="private")
        store.add_node(preferred, node_id="preferred", audience="private")
        assert build_cues(store)["built"] == 2

        assert cue_candidates(store, query, limit=1) == [("preferred", 1.0)]
        assert ids(store, query) == ["preferred", "short"]
        assert ids(store, query, limit=1,
                   node_filter=lambda n: n["id"] != "preferred") == ["short"]

        for enabled, expected in [(False, ordinary), (True, ["preferred"])]:
            weather_config.recall_cues.enabled = enabled
            hits = hybrid_search(store, query, ranking="rrf", top_k=1, use_vectors=False)
            assert [hit["id"] for hit in hits] == expected


@pytest.mark.parametrize(("context", "brief", "detailed", "slots"), [
    ("Kurzﬁlm", "Weiß", "Weiß im Kurzﬁlm", 2),
    ("Kurzfilm", "Weiß", "Weiß im Kurzfilm", 2),
    ("Kurzﬁlm", "Weiss", "Weiss im Kurzﬁlm", 2),
    ("Kurzﬁlm", "Weiss", "Weiss im Kurzfilm", 2),
    ("İstanbul", "Weiss", "Weiss in İstanbul", 3),
])
def test_last_admitted_context_word_counts_once(weather_config, context, brief, detailed, slots):
    # The extra word breaks the phrase. With these lengths BM25 favors the
    # longer title only when the shared spelling isn't counted twice.
    with closing(Store(weather_config)) as store:
        store.add_node(brief, node_id="brief")
        store.add_node(detailed, node_id="detailed")
        build_cues(store)
        query = f"Weiß {context}"
        prefix = " ".join(f"w{i}" for i in range(32 - slots))
        assert ids(store, query, limit=1) == ["detailed"]
        assert ids(store, f"{prefix} {query}", limit=1) == ["detailed"]
        assert ids(store, f"extra {prefix} {query}", limit=1) == ["brief"]


@pytest.mark.parametrize("count", [15, 16, 30])
@pytest.mark.parametrize(("forms", "title", "slots"), [
    (("\uf0b7Maß", "\uf0a7Maß"), "\uf0b7Weißﬁsch", 1),
    (("\uf0b7Maß", "\uf0a7Maß"), "\uf0b7Weiß", 1),
    (("Gru\u0308ß", "Gru\u0301ß"), "Gru\u0308ße", 2),
], ids=["bulleted-ligature", "bulleted-word", "decomposed"])
def test_marked_variants_leave_room_for_later_title(weather_config, count, forms, title, slots):
    # Each pair adds one numbered term. The decomposed words also share "Gru".
    prefix = " ".join(f"{form}{i}" for i in range(count) for form in forms)
    query = f"{prefix} {title}"
    with closing(Store(weather_config)) as store:
        store.add_node("Bruma", node_id="fog", audience="private")
        store.add_node(title.casefold(), node_id="folded", audience="team")
        assert build_cues(store)["built"] == 2
        store.update_node("fog", title=title)
        assert ids(store, query) == ["folded"]
        assert build_cues(store, node_ids=["fog"])["built"] == 1

    with closing(Store(weather_config, read_only=True)) as reopened:
        padding = " ".join(f"w{i}" for i in range(32 - count - slots))
        last = f"{padding} {query}"
        for _ in range(3):
            assert ids(reopened, query) == ["fog", "folded"]
            assert ids(reopened, last, limit=1) == ["fog"]
        assert ids(reopened, f"extra {last}") == []


@pytest.mark.parametrize("title", ["\uf0b7Weißﬁsch", "Weißﬁsch\uf0b7"])
@pytest.mark.parametrize("count", [0, 16])
def test_complete_folded_spelling_before_stripped_fallback(weather_config, title, count):
    prefix = [f"{bullet}Maß{i}" for i in range(count) for bullet in "\uf0b7\uf0a7"]
    query = " ".join([*prefix, title])
    with closing(Store(weather_config)) as store:
        store.add_node(title, node_id="exact", audience="private")
        store.add_node(title.casefold(), node_id="complete", audience="team")
        store.add_node("Weissfisch", node_id="bare", audience="team")
        assert build_cues(store)["built"] == 3

        def team(node):
            return node["audience"] == "team"

        assert ids(store, query, limit=1) == ["exact"]
        assert ids(store, query, limit=1, node_filter=team) == ["complete"]
        assert ids(store, query, node_filter=team) == ["complete", "bare"]


@pytest.mark.parametrize(("other", "word"), [
    ("\uf0a7Weiß🤍", "Weiß🤍"),
    ("\uf0b7Weissﬁsch", "Weißﬁsch"),
])
def test_pasted_variants_keep_complete_spellings_first(weather_config, other, word):
    title = "\uf0b7" + word
    with closing(Store(weather_config)) as store:
        store.add_node(title, node_id="marked")
        store.add_node(word, node_id="bare")
        store.add_node(title.casefold(), node_id="folded")
        store.add_node(word.casefold(), node_id="stripped")
        assert build_cues(store)["built"] == 4
        prefix = " ".join(f"w{i}" for i in range(31))
        for query in (f"{other} {title}", f"{title} {other}"):
            assert ids(store, query) == ["marked", "bare", "folded", "stripped"]
            assert ids(store, f"{prefix} {query}") == ["marked", "bare", "folded", "stripped"]
            assert ids(store, f"extra {prefix} {query}") == []


@pytest.mark.parametrize("context", ["İstanbul", "Μαΐου"])
def test_rejected_sharp_s_keeps_folded_context_ranking(weather_config, context):
    # The context splits into two folded words. Regen occupies slot 32.
    prefix = " ".join(f"w{i}" for i in range(29))
    query = f"{prefix} {context} Regen"
    with closing(Store(weather_config)) as store:
        store.add_node(context, node_id="short")
        store.add_node(f"{context} mit Regen", node_id="detailed")
        store.add_node("Weiß", node_id="extra")
        assert build_cues(store)["built"] == 3
        for suffix in ("", " Weiss", " Weiß", " WEIẞ"):
            assert ids(store, query + suffix, limit=1) == ["detailed"]
            assert ids(store, query + suffix) == ["detailed"]


@pytest.mark.parametrize(("marked", "title"), [
    ("\uf0b7Weissﬁsch", "\uf0b7Weissfisch"),
    ("Weissﬁsch\uf0b7", "Weissfisch\uf0b7"),
], ids=["leading", "trailing"])
def test_shared_sharp_s_slot_keeps_marked_ligature_fallback(weather_config, marked, title):
    with closing(Store(weather_config)) as store:
        store.add_node(title, node_id="marked", audience="private")
        assert build_cues(store)["built"] == 1
        assert ids(store, marked) == ["marked"]
        assert ids(store, "Weißﬁsch") == []
        for query in (f"{marked} Weißﬁsch", f"Weißﬁsch {marked}"):
            assert cue_candidates(store, query) == [("marked", 1.0)]

        # Both hits need folding. A separate, later search for the marked
        # spelling would make the longer context-only hit win at limit 1.
        store.add_node("Film über das Wetter", node_id="context", audience="private")
        assert build_cues(store)["built"] == 1
        for query in (f"{marked} Weißﬁsch ﬁlm", f"Weißﬁsch {marked} ﬁlm"):
            assert ids(store, query, limit=1) == ["marked"]


def test_marked_ligature_folds_share_the_last_term_slot(weather_config):
    # All 31 preceding terms also need their own ligature expansions.
    prefix = " ".join(f"ﬁlm{i}" for i in range(31))
    with closing(Store(weather_config)) as store:
        store.add_node("film30", node_id="prior")
        store.add_node("Weißﬁsch", node_id="exact")
        store.add_node("Weissfisch", node_id="plain")
        store.add_node("\uf0b7Weissfisch", node_id="bullet")
        store.add_node("\uf0a7Weissfisch", node_id="square")
        store.add_node("Nebel", node_id="beyond")
        assert build_cues(store)["built"] == 6
        for pair in ("Weißﬁsch \uf0b7Weissﬁsch", "\uf0b7Weissﬁsch Weißﬁsch"):
            query = f"{prefix} {pair} \uf0a7Weissﬁsch Nebel"
            assert ids(store, query, limit=1) == ["exact"]
            assert set(ids(store, query)) == {"prior", "exact", "plain", "bullet", "square"}
            assert ids(store, f"extra {query}") == ["prior"]
