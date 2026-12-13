"""Exercise orchestration using synthetic data and subprocess stubs only."""

import contextlib
import csv
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import inference


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.addCleanup(patch.stopall)
        patch.object(inference, "ROOT", self.root).start()
        for name in ("inference.py", "download_models.py", "uv.lock"):
            (self.root / name).write_text("source")
        (self.root / "models_manifest.json").write_text('{"weights": "one"}')
        self.input = self.root / "custom input.csv"
        self.output = self.root / "nested output/answer.csv"
        self.write_input()
        self.calls: list[tuple[str, list[str]]] = []
        self.failure = ""
        patch.object(inference.subprocess, "run", self.fake_command).start()
        patch("sys.stdout", new_callable=io.StringIO).start()

    def write_input(self, identifiers: tuple[str, ...] = ("a", "b")) -> None:
        with self.input.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["chat_id", "vertical", "payload"])
            for identifier in identifiers:
                writer.writerow([identifier, "Goods", "[]"])

    @staticmethod
    def argument(command: list[str], name: str) -> str:
        return command[command.index(name) + 1]

    def fake_command(self, command: list[str], **kwargs: object) -> None:
        self.assertEqual(kwargs["cwd"], self.root)
        if command[1] == "download_models.py":
            self.calls.append(("weights", command))
            if self.failure == "weights":
                raise subprocess.CalledProcessError(1, command)
            return
        module = command[2] if command[1] == "-m" else command[1]
        if module == "candidates/sft/predict.py":
            directory = Path(self.argument(command, "--output-dir"))
            name = directory.name
            work = directory.parent.parent
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "inference_manifest.json").write_text("{}")
            self.calls.append((name, command))
            if self.failure == name:
                self.failure = ""
                raise subprocess.CalledProcessError(1, command)
            (directory / "answer.csv").write_text("predictions")
            (directory / "answer_details.csv").write_text("details")
        elif module == "candidates/span_predictor/predict.py":
            name = "span"
            directory = Path(self.argument(command, "--output"))
            work = directory.parent
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "predictions.jsonl").write_text("spans")
        else:
            name = module.rsplit(".", 1)[1]
            names = {
                "deployment_inputs": "candidates",
                "cev_fill": "cev",
                "teacher_test": "teacher",
                "build_test_features": "features",
                "predict_final": "ensemble",
                "verify_submission": "verification",
            }
            name = names[name]
            if name == "teacher":
                directory = Path(self.argument(command, "--output-dir"))
                work = directory.parent
            elif name == "cev":
                work = Path(self.argument(command, "--output")).parent
            elif name == "ensemble":
                work = Path(self.argument(command, "--output")).parent
            else:
                work = Path(self.argument(command, "--root"))
            if name in {"candidates", "features"}:
                sources = json.loads(Path(self.argument(
                    command, "--sources-config"
                )).read_text())
                self.assertEqual(sources["input"], str(work / "input.csv"))
                self.assertEqual(list(sources["experts"]),
                                 list(inference.EXPERTS))
            outputs = {
                "candidates": [
                    "teacher_candidates.jsonl", "cev_existing.jsonl",
                    "cev_missing_rows.jsonl",
                ],
                "cev": ["cev_filled.jsonl"],
                "teacher": [
                    "teacher_test/qwen_teacher_forced_val_scores.jsonl",
                ],
                "features": ["test_pairs.pkl", "test_documents.jsonl"],
                "ensemble": ["final/candidate_scores.jsonl"],
                "verification": ["verification.json"],
            }
            for filename in outputs[name]:
                output = work / filename
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(name)
            if name == "teacher":
                (work / "teacher_test/manifest.json").write_text("{}")
            if name == "ensemble":
                with (work / "input.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                answer = work / "final/answer.csv"
                with answer.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["chat_id", "target_price"])
                    writer.writerows((row["chat_id"], "NONE") for row in rows)
        if module != "candidates/sft/predict.py":
            self.calls.append((name, command))
        if "--input" in command:
            self.assertEqual(Path(self.argument(command, "--input")),
                             work / "input.csv")
        if self.failure == name:
            self.failure = ""
            raise subprocess.CalledProcessError(1, command)

    def run_pipeline(self, resume: bool = False) -> None:
        inference.run_pipeline(self.input, self.output, resume)

    def works(self) -> list[Path]:
        directory = self.root / "ensemble/neural_router/deployment"
        return list(directory.iterdir())

    def test_stage_order_custom_paths_and_answer_format(self) -> None:
        self.run_pipeline()
        self.assertEqual([name for name, _ in self.calls], [
            "weights", "final", "checkpoint_2400", "dpo25", "dpo75",
            "span", "candidates", "cev", "teacher", "features",
            "ensemble", "verification",
        ])
        with self.output.open(newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, ["chat_id", "target_price"])
            self.assertEqual([row["chat_id"] for row in reader], ["a", "b"])
        self.assertFalse(list(self.output.parent.glob("*.tmp")))

    def test_resume_skips_stages_and_republishes_answer(self) -> None:
        self.run_pipeline()
        self.calls.clear()
        self.output.unlink()
        self.run_pipeline(resume=True)
        self.assertEqual([name for name, _ in self.calls], ["weights"])
        self.assertTrue(self.output.exists())

    def test_failure_then_resume_partial_qwen_journal(self) -> None:
        self.failure = "checkpoint_2400"
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_pipeline()
        self.assertFalse(self.output.exists())
        self.calls.clear()
        self.run_pipeline(resume=True)
        self.assertNotIn("final", [name for name, _ in self.calls])
        checkpoint = next(cmd for name, cmd in self.calls
                          if name == "checkpoint_2400")
        self.assertIn("--resume", checkpoint)
        dpo = next(cmd for name, cmd in self.calls if name == "dpo25")
        self.assertNotIn("--resume", dpo)

    def test_partial_teacher_journal_is_resumed(self) -> None:
        self.failure = "teacher"
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_pipeline()
        self.calls.clear()
        self.run_pipeline(resume=True)
        command = next(cmd for name, cmd in self.calls if name == "teacher")
        self.assertIn("--resume", command)
        self.assertNotIn("cev", [name for name, _ in self.calls])

    def test_failed_weight_check_stops_before_inference(self) -> None:
        self.failure = "weights"
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_pipeline()
        self.assertEqual([name for name, _ in self.calls], ["weights"])
        self.assertFalse(self.output.exists())

    def test_changed_input_with_same_ids_uses_a_new_run(self) -> None:
        self.run_pipeline()
        self.input.write_text(self.input.read_text().replace("[]", '[ ]'))
        self.calls.clear()
        self.run_pipeline(resume=True)
        self.assertEqual(len(self.works()), 2)
        self.assertIn("final", [name for name, _ in self.calls])

    def test_changed_weights_or_config_never_reuses_stages(self) -> None:
        self.run_pipeline()
        (self.root / "models_manifest.json").write_text('{"weights": "two"}')
        self.calls.clear()
        self.run_pipeline(resume=True)
        self.assertIn("final", [name for name, _ in self.calls])
        config = self.root / "ensemble/neural_router/config.yaml"
        config.write_text("threads: 4\n")
        self.calls.clear()
        self.run_pipeline(resume=True)
        self.assertEqual(len(self.works()), 3)
        self.assertIn("final", [name for name, _ in self.calls])

    def test_resume_rejects_modified_completed_outputs(self) -> None:
        self.run_pipeline()
        output = self.works()[0] / "experts/final/answer_details.csv"
        output.write_text("changed")
        with self.assertRaisesRegex(ValueError, "modified outputs"):
            self.run_pipeline(resume=True)

    def test_resume_rejects_modified_config_and_snapshot(self) -> None:
        self.run_pipeline()
        work = self.works()[0]
        original = (work / "sources.json").read_text()
        (work / "sources.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "source configuration"):
            self.run_pipeline(resume=True)
        (work / "sources.json").write_text(original)
        (work / "input.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            self.run_pipeline(resume=True)

    def test_existing_run_requires_resume(self) -> None:
        self.run_pipeline()
        with self.assertRaisesRegex(ValueError, "use --resume"):
            self.run_pipeline()

    def test_invalid_input_fails_before_download(self) -> None:
        self.write_input(("a", "a"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_pipeline()
        self.input.write_text(
            "chat_id,vertical,payload,target\na,Goods,[],NONE\n"
        )
        with self.assertRaisesRegex(ValueError, "target"):
            self.run_pipeline()
        self.write_input(())
        with self.assertRaisesRegex(ValueError, "empty dataset"):
            self.run_pipeline()
        self.assertEqual(self.calls, [])

    def test_failed_verification_preserves_existing_answer(self) -> None:
        self.output.parent.mkdir()
        self.output.write_text("previous output")
        self.failure = "verification"
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_pipeline()
        self.assertEqual(self.output.read_text(), "previous output")

    def test_input_cannot_be_overwritten(self) -> None:
        with self.assertRaisesRegex(ValueError, "must differ"):
            inference.run_pipeline(self.input, self.input, False)
        self.assertEqual(self.calls, [])

    def test_main_default_paths_and_error_exit(self) -> None:
        with patch.object(inference, "run_pipeline") as run:
            with patch("sys.argv", ["inference.py"]):
                inference.main()
            run.assert_called_once_with(
                self.root / "data/test.csv", self.root / "answer.csv", False
            )
        with patch.object(
            inference, "run_pipeline", side_effect=ValueError("bad")
        ):
            with patch("sys.argv", ["inference.py"]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        inference.main()
            self.assertEqual(error.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
