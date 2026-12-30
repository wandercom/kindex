"""File digest validation across writes, reopens and stale sweeps."""

import hashlib
import random
from contextlib import closing

import pytest

from kindex.config import Config
from kindex.referent import ReferentError, stale_sweep, validate_referent
from kindex.store import Store


def _binding(path):
    return {"path": str(path), "content_digest": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def pea(tmp_path):
    path = tmp_path / "pea"
    path.write_bytes(b"pea")
    return path


@pytest.mark.parametrize("suffix", ["\n", " "])
def test_reject_digest_suffix(pea, suffix):
    binding = _binding(pea)
    binding["content_digest"] += suffix
    with pytest.raises(ReferentError):
        validate_referent(binding)


def test_rejected_insert_and_exact_digest_after_reopen(tmp_path, pea):
    config = Config(data_dir=str(tmp_path / "data"))
    binding = _binding(pea)
    malformed = dict(binding, content_digest=binding["content_digest"] + "\n")
    with closing(Store(config)) as store:
        with pytest.raises(ReferentError):
            store.add_node("Malformed", node_id="bad", referent=malformed)
        store.add_node("Pea", node_id="pea", referent=binding)

    with closing(Store(config)) as store:
        assert store.get_node("bad") is None
        report = stale_sweep(store)
        assert report["checked"] == report["fresh"] == 1
        assert report["stale"] == []


@pytest.mark.parametrize("seed", range(10))
def test_rejected_replacements_survive_rotation(tmp_path, seed):
    rng = random.Random(seed)
    config = Config(data_dir=str(tmp_path / "data"))
    # Two diamonds share the middle pair.
    names = ("pea", "bean", "rice", "oat", "rye", "corn")
    with closing(Store(config)) as store:
        for name in names:
            path = tmp_path / name
            path.write_bytes(name.encode())
            store.add_node(name, node_id=name, referent=_binding(path))
        for root, leaf in (("pea", "oat"), ("rye", "corn")):
            for middle in ("bean", "rice"):
                store.add_edge(root, middle)
                store.add_edge(middle, leaf)

    for step in range(50):
        name = rng.choice(names)
        path = tmp_path / name
        with closing(Store(config)) as store:
            if step % 2:
                path.write_bytes(f"{name}-{step}".encode())
            else:
                store.bind_referent(name, _binding(path))
            stale_sweep(store)
            before = store.get_node(name)
            marker = before["extra"].get("referent_stale")
            if step % 2:
                assert marker["reason"] == "digest-mismatch"
            else:
                assert marker is None

            replacement = _binding(path)
            replacement["content_digest"] += "\n"
            with pytest.raises(ReferentError):
                store.bind_referent(name, replacement)

        with closing(Store(config)) as store:
            after = store.get_node(name)
            assert after["referent"] == before["referent"]
            assert after["extra"].get("referent_stale") == marker
