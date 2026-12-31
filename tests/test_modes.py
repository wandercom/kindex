"""Regression tests for portable mode imports."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from sqlite3 import IntegrityError
from tempfile import TemporaryDirectory
from threading import Barrier, BrokenBarrierError
from unittest import TestCase
from unittest.mock import patch

from kindex.config import Config
from kindex.modes import activate_mode, export_mode, import_mode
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

    def test_only_the_leading_prefix_is_structural(self):
        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            mode_id = import_mode(store, {"name": "mode:a:mode:b", "primer": "first"})
            for name in ("a:mode:b", "a:mode:b", "mode:a:mode:b"):
                self.assertEqual(import_mode(store, {"name": name, "primer": "next"}), mode_id)
                self.assertEqual([n["title"] for n in store.all_nodes()], ["mode:a:mode:b"])
                self.assertIn("next", activate_mode(store, name).splitlines())

    def test_existing_double_prefixed_record_is_untouched(self):
        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            old_id = store.add_node("mode:mode:雪", domains=["mode"], extra={"primer": "old"})
            original = store.peek_node(old_id)
            mode_id = import_mode(store, {"name": "mode:雪", "primer": "first"})
            self.assertNotEqual(mode_id, old_id)
            self.assertEqual(import_mode(store, {"name": "雪", "primer": "second"}), mode_id)
            self.assertEqual(store.peek_node(old_id), original)
            self.assertEqual(store.peek_node(mode_id)["title"], "mode:雪")
            self.assertEqual(len(store.all_nodes()), 2)

    def test_failed_reimport_preserves_primer_and_description(self):
        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            mode_id = import_mode(store, {"name": "mode:雪", "primer": "old", "description": "old"})
            with self.assertRaises(IntegrityError):
                import_mode(store, {"name": "mode:雪", "primer": "new", "description": None})
            store.conn.rollback()
            node = store.get_node(mode_id)
            self.assertEqual((node["content"], node["extra"]["primer"]), ("old", "old"))

            with (
                patch.object(store, "atomic_extra_update", wraps=store.atomic_extra_update) as update,
                patch.object(store, "update_node", wraps=store.update_node) as describe,
            ):
                retry = import_mode(store, {"name": "mode:雪", "primer": "new", "description": "new"})
            update.assert_called_once()
            self.assertEqual(update.call_args.args[0], mode_id)
            describe.assert_called_once_with(mode_id, _log_activity=False, content="new")
            self.assertEqual(retry, mode_id)
            node = store.get_node(mode_id)
            self.assertEqual((node["content"], node["extra"]["primer"]), ("new", "new"))

            with patch.object(store, "atomic_extra_update", wraps=store.atomic_extra_update) as update:
                retry = import_mode(store, {"name": "mode:雪", "primer": "new"})
            update.assert_called_once()
            self.assertEqual(update.call_args.args[0], mode_id)
            self.assertEqual(retry, mode_id)
            node = store.get_node(mode_id)
            self.assertEqual((node["content"], node["extra"]["primer"]), ("new", "new"))

    def test_reimport_with_description_preserves_newer_activation(self):
        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            mode_id = import_mode(store, {"name": "雪", "primer": "old", "description": "first"})
            artifact = export_mode(store, "雪")
            artifact.update(name="mode:雪", primer="new", description="second")
            before_activation = store.get_node(mode_id)
            activate_mode(store, "雪")

            # The title lookup can identify the mode without supplying current metadata.
            with patch.object(store, "get_node_by_title", return_value=before_activation):
                self.assertEqual(import_mode(store, artifact), mode_id)

            node = store.get_node(mode_id)
            self.assertEqual(node["extra"]["session_count"], 1)
            self.assertIsNotNone(node["extra"]["last_activated"])
            self.assertEqual((node["content"], node["extra"]["primer"]), ("second", "new"))

    def test_rejected_metadata_rolls_back_description(self):
        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            mode_id = import_mode(store, {"name": "雪", "primer": "old", "description": "first"})
            store.conn.execute("""
                CREATE TEMP TRIGGER reject_metadata BEFORE UPDATE OF extra ON nodes
                BEGIN
                    SELECT RAISE(ABORT, 'metadata rejected');
                END
            """)
            with self.assertRaisesRegex(IntegrityError, "metadata rejected"):
                import_mode(store, {"name": "mode:雪", "primer": "new", "description": "second"})

            self.assertFalse(store.conn.in_transaction)
            node = store.get_node(mode_id)
            self.assertEqual((node["content"], node["extra"]["primer"]), ("first", "old"))

            # A failed reimport must roll back its description even when a
            # caller has uncommitted work on the same connection.
            store.conn.execute("UPDATE nodes SET content = 'pending' WHERE id = ?", (mode_id,))
            with self.assertRaisesRegex(IntegrityError, "metadata rejected"):
                import_mode(store, {"name": "mode:雪", "primer": "new", "description": "second"})
            self.assertTrue(store.conn.in_transaction)
            self.assertEqual(store.peek_node(mode_id)["content"], "pending")
            store.conn.rollback()
            self.assertEqual(store.peek_node(mode_id)["content"], "first")

    def test_failed_import_leaves_pending_writes_for_caller(self):
        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            import_mode(store, {"name": "mode:雪", "primer": "old"})
            conn = store.conn
            conn.execute("CREATE TEMP TABLE pending (value TEXT)")
            conn.execute("""
                CREATE TEMP TRIGGER reject_create BEFORE INSERT ON nodes
                BEGIN
                    SELECT RAISE(ABORT, 'creation rejected');
                END
            """)
            for name in ("mode:雪", "mode:rain"):
                with self.subTest(name=name):
                    conn.execute("INSERT INTO pending VALUES ('pending')")
                    with self.assertRaises(IntegrityError):
                        import_mode(store, {"name": name, "description": None})
                    self.assertTrue(conn.in_transaction)
                    self.assertEqual(conn.execute("SELECT count(*) FROM pending").fetchone()[0], 1)
                    conn.rollback()
                    self.assertEqual(conn.execute("SELECT count(*) FROM pending").fetchone()[0], 0)

    def test_ignored_metadata_cannot_change_description_alone(self):
        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            mode_id = import_mode(store, {"name": "雪", "primer": "old", "description": "first"})
            store.conn.execute("""
                CREATE TEMP TRIGGER ignore_metadata BEFORE UPDATE OF extra ON nodes
                BEGIN
                    SELECT RAISE(IGNORE);
                END
            """)
            import_mode(store, {"name": "mode:雪", "primer": "new", "description": "second"})
            node = store.get_node(mode_id)
            self.assertEqual((node["content"], node["extra"]["primer"]), ("first", "old"))

    def test_import_with_open_transaction(self):
        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            store.conn.execute("BEGIN")
            mode_id = import_mode(store, {
                "name": "雪", "primer": "hello", "boundary": "keep", "description": "first",
            })
            activate_mode(store, "mode:雪")

            store.conn.execute("BEGIN")
            updated = import_mode(store, {"name": "mode:雪", "primer": "updated"})
            self.assertEqual(updated, mode_id)
            node, = store.all_nodes()
            self.assertEqual(node["content"], "first")
            self.assertEqual(node["extra"]["session_count"], 1)
            self.assertEqual(node["extra"]["boundary"], "keep")
            self.assertIn("updated", activate_mode(store, "雪").splitlines())

    def test_concurrent_prefixed_imports_reuse_one_mode(self):
        ready = Barrier(2)
        inserting = Barrier(2)

        class RacingStore(Store):
            def add_node(self, *args, **kwargs):
                try:
                    inserting.wait(timeout=1)
                except BrokenBarrierError:
                    # A serialized second importer never reaches insertion.
                    pass
                return super().add_node(*args, **kwargs)

        with TemporaryDirectory() as directory, closing(Store(Config(data_dir=directory))) as store:
            config = Config(data_dir=directory)
            self.assertEqual(store.all_nodes(), [])

            def import_once():
                worker = RacingStore(config)
                try:
                    _ = worker.conn  # Open both connections before racing.
                    ready.wait(timeout=10)
                    return import_mode(worker, {"name": "mode:雪", "primer": "hello"})
                finally:
                    worker.close()

            with ThreadPoolExecutor(max_workers=2) as pool:
                first, second = [pool.submit(import_once) for _ in range(2)]
                mode_id = first.result()
                self.assertEqual(second.result(), mode_id)

            self.assertEqual([n["title"] for n in store.all_nodes()], ["mode:雪"])
            retry = import_mode(store, {"name": "mode:雪", "primer": "updated"})
            self.assertEqual(retry, mode_id)
            self.assertEqual([n["extra"]["primer"] for n in store.all_nodes()], ["updated"])
            for name in ("雪", "mode:雪"):
                self.assertIn("updated", activate_mode(store, name).splitlines())
