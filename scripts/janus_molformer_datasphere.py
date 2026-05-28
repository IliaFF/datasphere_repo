"""
---
title: scripts/janus_molformer_datasphere.py
last_modified: 2026-05-28 13:10:00 MSK
description: DataSphere-friendly wrapper around the single-file JANUS+Molformer runtime with configurable paths, conservative resource defaults, and smoke/short/full launch modes.
sources:
  - agent generate
  - '[[scripts/janus_molformer_singlefile.py]]'
  - '[[Инструкция пользователей GPU-ресурсов ШАД.pdf]]'
  - '[[status.md]]'
---
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_WORK_ROOT = Path("runs/datasphere")
DEFAULT_SHARED_CACHE = Path("runs/datasphere_shared_cache/results.jsonl")

MODE_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "generations": 1,
        "generation_size": 5,
        "num_workers": 1,
        "num_exchanges": 1,
        "top_mols": 1,
        "explr_num_random_samples": 1,
        "explr_num_mutations": 1,
        "crossover_num_random_samples": 1,
        "exploit_num_random_samples": 5,
        "exploit_num_mutations": 5,
        "num_sample_frags": 5,
    },
    "short": {
        "generations": 2,
        "generation_size": 20,
        "num_workers": 1,
        "num_exchanges": 1,
        "top_mols": 3,
        "explr_num_random_samples": 2,
        "explr_num_mutations": 2,
        "crossover_num_random_samples": 1,
        "exploit_num_random_samples": 10,
        "exploit_num_mutations": 10,
        "num_sample_frags": 10,
    },
    "full": {},
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for a DataSphere-oriented launch."""
    parser = argparse.ArgumentParser(description="Run the single-file JANUS runtime with DataSphere-friendly defaults.")
    parser.add_argument("--mode", choices=sorted(MODE_PRESETS), default="smoke", help="Launch preset: smoke/short/full")
    parser.add_argument("--run-name", default=f"datasphere_{time.strftime('%Y%m%d_%H%M%S')}", help="Run directory name")
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT, help="Parent directory for DataSphere runs")
    parser.add_argument("--shared-cache", type=Path, default=DEFAULT_SHARED_CACHE, help="Shared cache JSONL path")
    parser.add_argument("--checkpoint-path", type=Path, default=_env_path("YANUS_DS_CHECKPOINT_PATH"), help="Molformer checkpoint path")
    parser.add_argument("--qm9-json-path", type=Path, default=_env_path("YANUS_DS_QM9_JSON_PATH"), help="QM9 JSON path")
    parser.add_argument("--start-population", type=Path, default=_env_path("YANUS_DS_START_POPULATION"), help="Start SMILES txt path")
    parser.add_argument("--xtb-executable", default=os.environ.get("YANUS_DS_XTB_EXECUTABLE", "xtb"), help="XTB executable path or command")
    parser.add_argument("--molformer-device", default=os.environ.get("YANUS_DS_MOLFORMER_DEVICE", "cuda"), help="Molformer device")
    parser.add_argument("--torchani-device", default=os.environ.get("YANUS_DS_TORCHANI_DEVICE", "cuda"), help="TorchANI device")
    parser.add_argument("--xtb-threads", type=int, default=int(os.environ.get("YANUS_DS_XTB_THREADS", "4")), help="XTB thread count")
    parser.add_argument("--openblas-threads", type=int, default=int(os.environ.get("YANUS_DS_OPENBLAS_THREADS", "1")), help="OPENBLAS/OMP thread count")
    parser.add_argument("--cuda-visible-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES"), help="Optional CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--init-only", action="store_true", help="Initialize runtime and exit without JANUS run")
    parser.add_argument("--generation-size", type=int, default=None, help="Override generation_size")
    parser.add_argument("--generations", type=int, default=None, help="Override generations")
    parser.add_argument("--num-workers", type=int, default=None, help="Override num_workers")
    parser.add_argument("--num-exchanges", type=int, default=None, help="Override num_exchanges")
    return parser.parse_args()


def _env_path(name: str) -> Path | None:
    """Return a Path from env if present, otherwise None."""
    value = os.environ.get(name)
    return Path(value) if value else None


def apply_process_env(args: argparse.Namespace) -> None:
    """Apply conservative DataSphere-oriented process environment before torch init."""
    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    thread_count = str(args.openblas_threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", thread_count)
    os.environ.setdefault("OMP_NUM_THREADS", thread_count)
    os.environ.setdefault("MKL_NUM_THREADS", thread_count)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", thread_count)
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", thread_count)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def validate_required_paths(args: argparse.Namespace) -> None:
    """Ensure the caller provided the minimum required dataset/model paths."""
    missing: list[str] = []
    if args.checkpoint_path is None:
        missing.append("--checkpoint-path or YANUS_DS_CHECKPOINT_PATH")
    if args.qm9_json_path is None:
        missing.append("--qm9-json-path or YANUS_DS_QM9_JSON_PATH")
    if args.start_population is None:
        missing.append("--start-population or YANUS_DS_START_POPULATION")
    if missing:
        raise SystemExit("Missing required inputs: " + ", ".join(missing))


def configure_runtime(args: argparse.Namespace) -> dict[str, Any]:
    """Import the single-file runtime and rewrite it for a DataSphere run layout."""
    import janus_molformer_singlefile as jm

    validate_required_paths(args)

    run_dir = args.work_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    args.shared_cache.parent.mkdir(parents=True, exist_ok=True)

    jm.CHECKPOINT_PATH = str(args.checkpoint_path)
    jm.QM9_JSON_PATH = str(args.qm9_json_path)
    jm.XTB_EXECUTABLE = str(args.xtb_executable)
    jm.XTB_NUM_THREADS = args.xtb_threads
    jm.START_POPULATION = str(args.start_population)
    jm.WORK_DIR = run_dir
    jm.CACHE_PATH = args.shared_cache
    jm.XYZ_DIR = run_dir / "xyz"
    jm.XTB_DIR = run_dir / "xtb"
    jm.LOG_PATH = run_dir / "fitness_calls.jsonl"
    jm.FAILED_PATH = run_dir / "failed_calls.jsonl"
    jm.PROGRESS_PATH = run_dir / "progress_events.jsonl"
    jm.PROGRESS_SUMMARY_PATH = run_dir / "progress_summary.json"
    jm.MOLFORMER_DEVICE = args.molformer_device
    jm.TORCHANI_DEVICE = args.torchani_device
    jm.PARAMS_DICT["num_workers"] = 1
    jm.PARAMS_DICT["use_gpu"] = args.molformer_device.startswith("cuda") or args.torchani_device.startswith("cuda")

    for key, value in MODE_PRESETS[args.mode].items():
        jm.PARAMS_DICT[key] = value

    if args.generation_size is not None:
        jm.PARAMS_DICT["generation_size"] = args.generation_size
    if args.generations is not None:
        jm.PARAMS_DICT["generations"] = args.generations
    if args.num_workers is not None:
        jm.PARAMS_DICT["num_workers"] = args.num_workers
    if args.num_exchanges is not None:
        jm.PARAMS_DICT["num_exchanges"] = args.num_exchanges

    jm.CTX = jm.RuntimeContext()

    config_summary = {
        "mode": args.mode,
        "run_name": args.run_name,
        "run_dir": str(run_dir),
        "shared_cache": str(args.shared_cache),
        "checkpoint_path": str(args.checkpoint_path),
        "qm9_json_path": str(args.qm9_json_path),
        "start_population": str(args.start_population),
        "xtb_executable": str(args.xtb_executable),
        "xtb_threads": args.xtb_threads,
        "molformer_device": args.molformer_device,
        "torchani_device": args.torchani_device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "params": {k: jm.PARAMS_DICT[k] for k in sorted(jm.PARAMS_DICT)},
    }
    (run_dir / "datasphere_run_info.json").write_text(json.dumps(config_summary, indent=2), encoding="utf-8")
    return {"jm": jm, "run_dir": run_dir, "config_summary": config_summary}


def main() -> None:
    """Run the DataSphere-friendly wrapper or initialize it for smoke checking."""
    args = parse_args()
    apply_process_env(args)
    payload = configure_runtime(args)
    jm = payload["jm"]

    print(json.dumps(payload["config_summary"], ensure_ascii=False, indent=2))

    if args.init_only:
        jm.configure_selfies_constraints()
        jm.CTX.initialize()
        print(json.dumps({"status": "initialized", "run_dir": str(payload["run_dir"])}, ensure_ascii=False, indent=2))
        return

    jm.main()


if __name__ == "__main__":
    main()
