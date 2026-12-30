"""Offline regression checks for the recording order of curtain cues."""

import random
from datetime import datetime, timedelta, timezone

import pytest

from kindex.answer import assemble, surface_latest
from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def store(tmp_path):
    db = Store(Config(data_dir=str(tmp_path)))
    yield db
    db.close()


def check_cues(store, expected, ordered=None):
    rows = [store.get_node(key) for key in expected]
    if ordered is None:
        ordered = sorted(expected, key=lambda key: datetime.fromisoformat(expected[key][0]))
    terms = {"curtain"}
    evidence = assemble(rows, [], 10000, terms=terms)
    assert [row["id"] for row in evidence.chosen] == ordered
    assert surface_latest(rows, terms, window=len(rows))[0]["id"] == ordered[-1]
    assert surface_latest(rows, terms, window=len(rows), earliest=True)[0]["id"] == ordered[0]
    for key, (stamp, content) in expected.items():
        saved = store.get_node(key)
        assert (saved["prov_when"], saved["content"]) == (stamp, content)
        assert stamp in evidence.witnesses[key]


GOLD = ("2024-05-01T10:00:00+00:00", "curtain gold")
BLUE = ("2024-05-01T11:59:00+02:00", "curtain blue")


@pytest.mark.parametrize("cues", [
    {"gold": GOLD, "blue": BLUE},
    {"gold": GOLD, "blue": ("2024-05-01T09:59:00+00:00", "curtain blue")},
    {"gold": GOLD},
    {"blue": BLUE},
], ids=["offset", "utc", "gold", "blue"])
def test_curtain_order(store, cues):
    for key, (stamp, content) in cues.items():
        store.add_node(content, node_id=key, content=content, prov_when=stamp)
    check_cues(store, cues)


@pytest.mark.parametrize(("gold", "blue"), [
    ("0001-01-01T00:00:00Z", "0001-01-01T00:00:00+01:00"),
    ("9999-12-31T23:59:59-01:00", "9999-12-31T23:59:59Z"),
])
def test_cue_order_beyond_utc_datetime_range(store, gold, blue):
    cues = {"gold": (gold, "curtain gold"), "blue": (blue, "curtain blue")}
    for key, (stamp, content) in cues.items():
        store.add_node(content, node_id=key, content=content, prov_when=stamp)
    check_cues(store, cues, ["blue", "gold"])


@pytest.mark.parametrize("stamp", [
    "2024-05-01T11:59:00+02:00:00",
    "2024-05-01T12:00:15+02:00:30",
])
def test_offset_seconds_take_precedence_over_creation(store, stamp):
    cues = {"gold": GOLD, "blue": (stamp, "curtain blue")}
    for key, (when, content) in cues.items():
        store.add_node(content, node_id=key, content=content, prov_when=when)
    # Falling back to creation would put blue after gold.
    store.conn.execute("UPDATE nodes SET created_at = '2024-05-02T00:00:00Z' WHERE id = 'blue'")
    check_cues(store, cues, ["blue", "gold"])


@pytest.mark.parametrize(("stamp", "order"), [
    ("Wed May 01 2024 09:00:00 GMT+0200 (Central European Summer Time)", ["blue", "gold"]),
    ("Wed May 01 2024 09:00:00 GMT-0400 (Eastern Daylight Time)", ["gold", "blue"]),
])
def test_javascript_cue_order(store, stamp, order):
    cues = {"gold": GOLD, "blue": (stamp, "curtain blue")}
    for key, (when, content) in cues.items():
        store.add_node(content, node_id=key, content=content, prov_when=when)
    check_cues(store, cues, order)


@pytest.mark.parametrize(("stamp", "order"), [
    ("2024-05-01 09:00:00 GMT+0200 [Europe/Paris]", ["blue", "gold"]),
    ("2024-05-01 09:00:00 GMT-0400 [America/New_York]", ["gold", "blue"]),
    ("2024-05-01 09:00:00 GMT+02:00", ["blue", "gold"]),
    ("2024-05-01 09:00:00 GMT-01:30", ["gold", "blue"]),
    ("2024-05-01 09:00:00 UTC+02:00", ["blue", "gold"]),
    ("2024-05-01 09:00:00 GMT+2", ["blue", "gold"]),
    ("2024-05-01 09:00:00 UTC-2", ["gold", "blue"]),
    ("2024-05-01 09:00:00 GMT-02", ["gold", "blue"]),
    ("2024-05-01 09:00:00GMT-02:00", ["gold", "blue"]),
    ("2024-05-01 09:00:00UTC+02:00", ["blue", "gold"]),
])
def test_prefixed_offset_cue_order(store, stamp, order):
    cues = {"gold": ("2024-05-01T10:00:00Z", "curtain gold"), "blue": (stamp, "curtain blue")}
    for key, (when, content) in cues.items():
        store.add_node(content, node_id=key, content=content, prov_when=when)
    check_cues(store, cues, order)


@pytest.mark.parametrize("reverse", [False, True])
def test_nanosecond_cue_order(store, reverse):
    cues = {
        "gold": ("2024-05-01T10:00:00.000000900Z", "curtain gold"),
        "blue": ("2024-05-01T06:00:00.000000100-04:00", "curtain blue"),
    }
    if reverse:
        cues = dict(reversed(list(cues.items())))
    for key, (stamp, content) in cues.items():
        store.add_node(content, node_id=key, content=content, prov_when=stamp)
    check_cues(store, cues, ["blue", "gold"])


@pytest.mark.parametrize("compact", [False, True], ids=["isoformat", "strftime"])
@pytest.mark.parametrize(("offset_ms", "order"), [
    (500, ["blue", "gold"]),
    (-500, ["gold", "blue"]),
])
def test_subsecond_offset_cue_order(store, offset_ms, order, compact):
    zone = timezone(timedelta(milliseconds=offset_ms))
    local = datetime(2024, 5, 1, 10, tzinfo=zone) + timedelta(milliseconds=offset_ms // 2)
    stamp = local.strftime("%Y-%m-%dT%H:%M:%S.%f%z") if compact else local.isoformat()
    cues = {"gold": GOLD, "blue": (stamp, "curtain blue")}
    for key, (stamp, content) in cues.items():
        store.add_node(content, node_id=key, content=content, prov_when=stamp)
    # Use explicit UTC order because fromisoformat can discard the offset.
    check_cues(store, cues, order)


def test_conversation_dates_use_local_day(store):
    stamp = "2024-05-02T00:30:00+02:00"  # May 1 in UTC
    store.add_node("curtain", node_id="cue", content="user: I raised the curtain yesterday.",
                   prov_activity="conversation-ingest", prov_when=stamp)
    evidence = assemble([store.get_node("cue")], [], 10000, terms={"curtain"})
    assert "yesterday [= 2024-05-01]" in evidence.text
    assert stamp in evidence.text


@pytest.mark.parametrize("seed", range(10))
def test_curtain_edits(store, seed):
    rng = random.Random(seed)
    groups = {"matinee": {}, "evening": {}}
    minutes = rng.sample(range(720), 50)
    for step, minute in enumerate(minutes):
        group = ("matinee", "evening")[step % 2]
        cues = groups[group]
        content = f"curtain {group} cue {step}"
        if cues and rng.random() < 0.5:
            key = rng.choice(list(cues))
            stamp = cues[key][0]
            store.update_node(key, content=content)
        else:
            key = f"{group}-{step}"
            instant = datetime(2024, 5, 1, tzinfo=timezone.utc) + timedelta(minutes=minute)
            zone = timezone(timedelta(minutes=rng.choice([-420, -210, 0, 120, 330])))
            stamp = instant.astimezone(zone).isoformat()
            store.add_node(key, node_id=key, content=content, prov_when=stamp)
        cues[key] = (stamp, content)
        for records in groups.values():
            if records:
                check_cues(store, records)
