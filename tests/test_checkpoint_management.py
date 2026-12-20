"""Checkpoint provenance tests using synthetic files only."""

import tempfile
import unittest
from pathlib import Path

from training.checkpoint_management import (
    sha256_file,
    load_checkpoint_history,
    select_best_checkpoint,
    verify_checkpoint_selection,
    verify_source_manifest,
    inspect_resume_artifacts,
    save_checkpoint_provenance,
)


class CheckpointManagementTests(unittest.TestCase):

    def setUp(self):

        self.temporary = tempfile.TemporaryDirectory()

        self.root = Path(self.temporary.name)

        self.history = self.root / "history.csv"

        self.history.write_text(
            "epoch,val_accuracy\n"
            "1,0.70\n"
            "2,0.85\n"
            "3,0.85\n"
            "4,0.80\n",
            encoding="utf-8",
        )

        for epoch in range(1, 5):

            path = self.root / f"epoch_{epoch:04d}.keras"

            path.write_bytes(
                f"synthetic checkpoint {epoch}".encode()
            )

    def tearDown(self):

        self.temporary.cleanup()

    def select(self):

        return select_best_checkpoint(
            self.history,
            self.root,
        )

    def test_best_validation_accuracy(self):

        result = self.select()

        self.assertEqual(
            result["validation_accuracy"],
            0.85,
        )

    def test_earliest_epoch_tie_breaking(self):

        self.assertEqual(
            self.select()["selected_epoch"],
            2,
        )

    def test_missing_best_checkpoint(self):

        (self.root / "epoch_0002.keras").unlink()

        with self.assertRaises(FileNotFoundError):

            self.select()

    def test_duplicate_epoch_rejected(self):

        self.history.write_text(
            "epoch,val_accuracy\n"
            "1,0.7\n"
            "1,0.8\n",
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            self.select()

    def test_noncontiguous_history_rejected(self):

        self.history.write_text(
            "epoch,val_accuracy\n"
            "1,0.7\n"
            "3,0.8\n",
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            self.select()

    def test_invalid_accuracy_rejected(self):

        self.history.write_text(
            "epoch,val_accuracy\n"
            "1,85.0\n",
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            self.select()

    def test_nonfinite_accuracy_rejected(self):

        self.history.write_text(
            "epoch,val_accuracy\n"
            "1,NaN\n",
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):

            self.select()

    def test_checkpoint_provenance(self):

        record = self.select()

        self.assertTrue(
            verify_checkpoint_selection(record)
        )

    def test_modified_checkpoint_rejected(self):

        record = self.select()

        Path(record["checkpoint_path"]).write_bytes(
            b"modified"
        )

        with self.assertRaises(ValueError):

            verify_checkpoint_selection(record)

    def test_modified_history_rejected(self):

        record = self.select()

        with self.history.open("a") as handle:

            handle.write("5,0.99\n")

        with self.assertRaises(ValueError):

            verify_checkpoint_selection(record)

    def test_source_manifest(self):

        hashes = {
            "history.csv": sha256_file(self.history)
        }

        verified = verify_source_manifest(
            self.root,
            hashes,
        )

        self.assertEqual(verified, hashes)

    def test_invalid_source_hash(self):

        with self.assertRaises(ValueError):

            verify_source_manifest(
                self.root,
                {"history.csv": "invalid_hash"},
            )

    def test_manifest_path_traversal_rejected(self):

        with self.assertRaises(ValueError):

            verify_source_manifest(
                self.root,
                {"../outside.csv": "invalid_hash"},
            )

    def test_incomplete_resume_artifacts(self):

        result = inspect_resume_artifacts(
            self.root
        )

        self.assertFalse(
            result["artifacts_present"]
        )

        self.assertFalse(
            result["automatic_resume_approved"]
        )

    def test_provenance_persistence(self):

        record = self.select()

        output = self.root / "selection.json"

        digest = save_checkpoint_provenance(
            record,
            output,
        )

        self.assertEqual(
            digest,
            sha256_file(output),
        )

        with self.assertRaises(FileExistsError):

            save_checkpoint_provenance(
                record,
                output,
            )


if __name__ == "__main__":
    unittest.main()
