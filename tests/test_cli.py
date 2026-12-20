"""Command-line smoke tests without real training."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):

    def invoke(self, *args, success=True):

        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "run.py"),
                *args,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )

        if success:
            self.assertEqual(
                result.returncode,
                0,
                result.stderr,
            )
        else:
            self.assertNotEqual(
                result.returncode,
                0,
            )

        return result

    def test_root_help(self):

        result = self.invoke("--help")

        for command in (
            "config",
            "protocol",
            "train",
            "acquire",
            "active-train",
            "summarize",
            "evaluate",
        ):
            self.assertIn(command, result.stdout)

    def test_subcommand_help(self):

        for command in (
            "config",
            "protocol",
            "train",
            "acquire",
            "active-train",
            "summarize",
            "evaluate",
        ):
            self.invoke(command, "--help")

    def test_configuration(self):

        result = self.invoke(
            "config",
            "active_learning",
        )

        config = json.loads(result.stdout)

        self.assertEqual(
            config["datasets"]["TS-N"]["pool_size"],
            569,
        )

    def test_protocol(self):

        result = self.invoke(
            "protocol",
            "--dataset", "TS-N",
            "--encoder", "mpnet",
            "--strategy", "least_confidence",
            "--budget", "60",
        )

        protocol = json.loads(result.stdout)

        self.assertEqual(protocol["budget"], 342)
        self.assertEqual(protocol["source_percentage"], 40)

    def test_unsupported_protocol(self):

        self.invoke(
            "protocol",
            "--dataset", "TS-M",
            "--encoder", "mpnet",
            "--strategy", "least_confidence",
            "--budget", "40",
            success=False,
        )

    def test_training_acknowledgement(self):

        result = self.invoke(
            "train",
            "--configuration", "baseline_ts_n",
            "--upstream-root", "unused",
            "--processed-directory", "unused",
            "--output-directory", "unused",
            success=False,
        )

        self.assertIn(
            "acknowledge-training",
            result.stderr,
        )

    def test_evaluate_probabilities(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            np.save(root / "labels.npy", np.arange(19))
            np.save(root / "probs.npy", np.eye(19))

            result = self.invoke(
                "evaluate",
                "--dataset", "TS-N",
                "--labels", str(root / "labels.npy"),
                "--probabilities", str(root / "probs.npy"),
                "--evaluation-protocol",
                "active_learning_validation",
                "--output", str(root / "metrics.json"),
            )

            metrics = json.loads(result.stdout)

            self.assertTrue(metrics["metrics"])

            self.assertTrue(
                (root / "metrics.json").exists()
            )

    def test_random_acquisition(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            arrays = {
                "labeled": np.arange(114),
                "unlabeled": np.arange(114, 569),
                "validation": np.arange(569, 712),
                "test": np.arange(712, 1018),
                "universe": np.arange(1018),
            }

            arguments = [
                "acquire",
                "--dataset", "TS-N",
                "--strategy", "random",
                "--budget", "40",
            ]

            for name, array in arrays.items():

                path = root / f"{name}.npy"

                np.save(path, array)

                arguments.extend(
                    [f"--{name}", str(path)]
                )

            arguments.extend([
                "--output-directory",
                str(root / "round40"),
            ])

            result = self.invoke(*arguments)

            metadata = json.loads(result.stdout)

            self.assertEqual(
                metadata["labeled"]["count"],
                228,
            )

            self.assertEqual(
                metadata["random_seed"],
                101,
            )

    def test_summarize_history(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "history.csv"

            path.write_text(
                "epoch,val_accuracy,val_f1_score_macro,"
                "val_f1_score_avg\n"
                "1,0.70,0.60,0.65\n"
                "2,0.80,0.70,0.75\n"
                "3,0.90,0.80,0.85\n",
                encoding="utf-8",
            )

            result = self.invoke(
                "summarize",
                "--history", str(path),
                "--method", "accuracy_selected_top_k",
                "--top-k", "2",
            )

            summary = json.loads(result.stdout)

            self.assertTrue(summary["metrics"])


if __name__ == "__main__":
    unittest.main()
