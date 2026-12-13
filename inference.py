"""Run the frozen Avito Case inference pipeline on an unlabeled CSV."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
EXPERTS = {
    "final": "sft_final",
    "checkpoint_2400": "sft_2400",
    "dpo25": "dpo25",
    "dpo75": "dpo75",
}
Stage = tuple[str, list[str], list[Path]]


def file_hash(path: Path) -> str:
    """Hash a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_input(path: Path) -> None:
    """Reject labels, empty inputs and duplicate or missing identifiers."""
    from candidates.sft.common import read_csv

    rows = read_csv(path, labeled=False)
    if any("target" in row for row in rows):
        raise ValueError("Input must not contain the target column.")
    identifiers = [row["chat_id"] for row in rows]
    if any(not value.strip() for value in identifiers):
        raise ValueError("Input contains an empty chat_id.")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Input contains duplicate chat_id values.")


def run_identity(input_path: Path) -> dict[str, Any]:
    """Bind each run to input bytes, verified weights and pipeline sources."""
    paths = [ROOT / "inference.py", ROOT / "download_models.py",
             ROOT / "models_manifest.json", ROOT / "uv.lock"]
    for directory in ("candidates", "scoring", "ensemble"):
        paths.extend(
            path for path in (ROOT / directory).rglob("*")
            if path.suffix in {".py", ".yaml"}
            and not {"deployment", "__pycache__"}.intersection(path.parts)
        )
    return {
        "input_sha256": file_hash(input_path),
        "sources": {
            str(path.relative_to(ROOT)): file_hash(path)
            for path in sorted(paths)
        },
    }


def stage_commands(work: Path) -> list[Stage]:
    """Use the original commands, parameters and candidate ordering."""
    input_path = work / "input.csv"
    sources = work / "sources.json"
    router_config = ROOT / "ensemble/neural_router/config.yaml"
    stages: list[Stage] = []
    for expert, adapter in EXPERTS.items():
        directory = work / "experts" / expert
        command = [
            sys.executable, "candidates/sft/predict.py",
            "--input", str(input_path),
            "--adapter", str(ROOT / "models" / adapter),
            "--model", str(ROOT / "models/qwen_base"),
            "--output-dir", str(directory),
            "--local-files-only", "--device", "cuda", "--dtype", "bf16",
            "--no-merge-adapter", "--batch-size", "32",
            "--max-new-tokens", "64", "--max-batch-tokens", "16384",
            "--seed", "42",
        ]
        outputs = [directory / "answer.csv", directory / "answer_details.csv"]
        stages.append((expert, command, outputs))
    stages.append(("span", [
        sys.executable, "candidates/span_predictor/predict.py",
        "--checkpoint", str(ROOT / "models/span/checkpoints/step-0001800"),
        "--tokenizer", str(ROOT / "models/span/tokenizer"),
        "--input", str(input_path), "--output", str(work / "span_test"),
        "--set", f"cache_dir={work / 'span_cache'}",
    ], [work / "span_test/predictions.jsonl"]))
    stages.append(("candidates", [
        sys.executable, "-m", "ensemble.neural_router.deployment_inputs",
        "--root", str(work), "--sources-config", str(sources),
        "--span", str(work / "span_test/predictions.jsonl"),
    ], [work / name for name in (
        "teacher_candidates.jsonl", "cev_existing.jsonl",
        "cev_missing_rows.jsonl",
    )]))
    stages.append(("cev", [
        sys.executable, "-m", "ensemble.neural_router.cev_fill",
        "--rows", str(work / "cev_missing_rows.jsonl"),
        "--checkpoint", str(ROOT / "models/cev/best.pt"),
        "--output", str(work / "cev_filled.jsonl"),
    ], [work / "cev_filled.jsonl"]))
    stages.append(("teacher", [
        sys.executable, "-m", "ensemble.neural_router.teacher_test",
        "--input", str(input_path),
        "--candidates", str(work / "teacher_candidates.jsonl"),
        "--adapter", str(ROOT / "models/sft_final"),
        "--model", str(ROOT / "models/qwen_base"),
        "--output-dir", str(work / "teacher_test"),
        "--local-files-only", "--device", "cuda", "--dtype", "bf16",
        "--readout-dtype", "fp32", "--mode", "cache",
        "--prefix-chunk-size", "512",
    ], [work / "teacher_test/qwen_teacher_forced_val_scores.jsonl"]))
    stages.append(("features", [
        sys.executable, "-m", "ensemble.neural_router.build_test_features",
        "--root", str(work), "--sources-config", str(sources),
        "--config", str(router_config),
    ], [work / "test_pairs.pkl", work / "test_documents.jsonl"]))
    stages.append(("ensemble", [
        sys.executable, "-m", "ensemble.neural_router.predict_final",
        "--config", str(router_config),
        "--features", str(work / "test_pairs.pkl"),
        "--documents", str(work / "test_documents.jsonl"),
        "--output", str(work / "final"),
    ], [work / "final/answer.csv", work / "final/candidate_scores.jsonl"]))
    stages.append(("verification", [
        sys.executable, "-m", "ensemble.neural_router.verify_submission",
        "--root", str(work), "--input", str(input_path),
    ], [work / "verification.json"]))
    return stages


def execute_stage(stage: Stage, work: Path, state: dict[str, Any],
                  resume: bool) -> None:
    name, command, outputs = stage
    completed = state["stages"].get(name)
    if completed is not None:
        actual = {str(path.relative_to(work)): file_hash(path)
                  for path in outputs}
        if actual != completed:
            raise ValueError(f"Completed stage {name} has modified outputs.")
        print(f"[{name}] Already verified; skipping.", flush=True)
        return
    command = command.copy()
    journal = None
    if name in EXPERTS:
        journal = work / "experts" / name / "inference_manifest.json"
    elif name == "teacher":
        journal = work / "teacher_test/manifest.json"
    if resume and journal is not None and journal.exists():
        command.append("--resume")
    print(f"[{name}] Running.", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    state["stages"][name] = {
        str(path.relative_to(work)): file_hash(path) for path in outputs
    }
    write_json(work / "state.json", state)


def prepare_run(work: Path, input_path: Path, identity: dict[str, Any],
                resume: bool) -> dict[str, Any]:
    manifest = work / "state.json"
    snapshot = work / "input.csv"
    sources_path = work / "sources.json"
    sources = {
        "input": str(snapshot),
        "experts": {
            name: str(work / "experts" / name / "answer_details.csv")
            for name in EXPERTS
        },
    }
    if manifest.exists():
        if not resume:
            raise ValueError("This run already exists; use --resume.")
        state = json.loads(manifest.read_text(encoding="utf-8"))
        if state["identity"] != identity:
            raise ValueError("Cannot resume: input, weights or code changed.")
        if json.loads(sources_path.read_text(encoding="utf-8")) != sources:
            raise ValueError("Cannot resume: source configuration changed.")
    else:
        shutil.copyfile(input_path, snapshot)
        write_json(sources_path, sources)
        state = {"identity": identity, "stages": {}}
        write_json(manifest, state)
    if file_hash(snapshot) != identity["input_sha256"]:
        raise ValueError("Input snapshot does not match the original input.")
    return state


def run_pipeline(input_path: Path, output_path: Path, resume: bool) -> None:
    if input_path == output_path:
        raise ValueError("Input and output paths must differ.")
    validate_input(input_path)
    subprocess.run(
        [sys.executable, "download_models.py"], cwd=ROOT, check=True
    )
    identity = run_identity(input_path)
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    work = ROOT / "ensemble/neural_router/deployment" / fingerprint
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(
                "Another process is already running this input."
            ) from error
        state = prepare_run(work, input_path, identity, resume)
        for stage in stage_commands(work):
            if file_hash(work / "input.csv") != identity["input_sha256"]:
                raise ValueError("Input snapshot changed during inference.")
            execute_stage(stage, work, state, resume)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_name(
            f".{output_path.name}.{os.getpid()}.tmp"
        )
        try:
            shutil.copyfile(work / "final/answer.csv", temporary)
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Saved verified predictions: {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/test.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "answer.csv")
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume this exact input, weights and configuration",
    )
    args = parser.parse_args()
    try:
        run_pipeline(args.input.resolve(), args.output.resolve(), args.resume)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Inference failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Run again with --resume to continue.\n")


if __name__ == "__main__":
    main()
