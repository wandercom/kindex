"""Regression tests for portable mode imports."""

from tempfile import TemporaryDirectory
from unittest import TestCase

from kindex.config import Config
from kindex.modes import activate_mode, import_mode
from kindex.store import Store


class TestModeImport(TestCase):
    def test_prefixed_name_reuses_one_mode(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        store = Store(Config(data_dir=directory.name))
        self.addCleanup(store.close)

        mode_id = None
        for primer in ("hello", "hello", "updated"):
            imported = import_mode(store, {"name": "mode:雪", "primer": primer})
            if mode_id is None:
                mode_id = imported
            self.assertEqual(imported, mode_id)
            self.assertEqual([n["title"] for n in store.all_nodes()], ["mode:雪"])
            for name in ("雪", "mode:雪"):
                self.assertIn(primer, activate_mode(store, name).splitlines())
