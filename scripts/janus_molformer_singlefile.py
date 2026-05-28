"""
---
title: scripts/janus_molformer_singlefile.py
last_modified: 2026-05-27 02:45:00 MSK
description: Single-file JANUS+Molformer runtime based on the original janus_1.py structure, without the modular wrappers used in the current local codebase.
sources:
  - agent generate
  - '[[janus_1.py]]'
  - '[[run_full.py]]'
  - '[[scripts/molformer_inference.py]]'
  - '[[scripts/geometry.py]]'
  - '[[scripts/xtb_runner.py]]'
  - '[[scripts/similarity_index.py]]'
  - '[[scripts/result_cache.py]]'
---
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import selfies
import torch
import torch.nn as nn
from ase import io as ase_io
from ase.optimize import BFGS
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdDistGeom, rdForceFieldHelpers
from transformers import AutoModel, AutoTokenizer

from janus import JANUS
import torchani


# ============================================================================
# Fixed runtime configuration
# ============================================================================
# В этом single-file варианте мы намеренно не вводим дополнительный config-layer.
# Цель файла — дать максимально прозрачную, легко читаемую и близкую к оригиналу
# janus_1.py реализацию, где вся критическая логика лежит в одном месте.
#
# При необходимости эти константы можно вынести в argparse/JSON позже, но пока
# для ревью удобнее держать их явными и локальными.

MODEL_NAME = "ibm-research/MoLFormer-XL-both-10pct"
CHECKPOINT_PATH = "/home/ziganshin/Molformer/results/final_100ep_nostop/molformer_best.pth"
QM9_JSON_PATH = "/home/ziganshin/Molformer/qm9_opt_clear_xtb_e_gap_mu.json"
XTB_EXECUTABLE = "/home/ziganshin/work-venv/bin/xtb"
XTB_NUM_THREADS = 32
START_POPULATION = "/home/ziganshin/Molformer/DATA/start_smiles.txt"
WORK_DIR = Path("work/janus_singlefile")
CACHE_PATH = WORK_DIR / "cache" / "results.jsonl"
XYZ_DIR = WORK_DIR / "xyz"
XTB_DIR = WORK_DIR / "xtb"
LOG_PATH = WORK_DIR / "fitness_calls.jsonl"
FAILED_PATH = WORK_DIR / "failed_calls.jsonl"
PROGRESS_PATH = WORK_DIR / "progress_events.jsonl"
PROGRESS_SUMMARY_PATH = WORK_DIR / "progress_summary.json"
MAX_LEN = 202
MOLFORMER_DEVICE = "cuda"
TORCHANI_DEVICE = "cuda"
TORCHANI_FMAX = 1e-3
TORCHANI_STEPS = 500
EMBED_SEEDS = [0, 1, 2, 3, 4]
SIMILARITY_RADIUS = 2
SIMILARITY_NBITS = 1024
SIMILARITY_TOPK = 5

# Оставляем custom_filter как важную часть JANUS-поведения.
# Параметры ниже взяты из логики оригинального janus_1.py, но без лишних
# прослоек текущего проекта.
PARAMS_DICT = {
    "use_gpu": True,
    "num_workers": 1,
    "generations": 100,
    "generation_size": 500,
    "num_exchanges": 5,
    "use_fragments": True,
    "num_sample_frags": 20,
    "use_classifier": True,
    "explr_num_random_samples": 5,
    "explr_num_mutations": 5,
    "crossover_num_random_samples": 1,
    "exploit_num_random_samples": 40,
    "exploit_num_mutations": 20,
    "top_mols": 5,
}


# ============================================================================
# Cache and reference-data helpers
# ============================================================================
# Кеширование здесь совместимо с JANUS, потому что JANUS для нас видит только
# обычную функцию fitness_function(smiles) -> float.
#
# Если один и тот же raw_smiles встречается повторно, мы возвращаем уже
# посчитанный fitness без повторного Molformer/XTB/TorchANI расчёта.
# Это не меняет внешний контракт JANUS: на тот же вход он получает то же число.
#
# Ключевой принцип проекта сохраняется:
# - ключ кеша = raw_smiles как есть;
# - никакой каноникализации;
# - кешируем только успешные end-to-end результаты.


@dataclass
class CachedResult:
    """Одна полностью вычисленная запись кеша для конкретного raw SMILES.

    Храним не только итоговый fitness, но и промежуточные скаляры/пути. Это
    полезно для аудита, отладки и последующей проверки, не пересчитывая молекулу.
    """

    raw_smiles: str
    gap_pred: float
    gap_calc: float
    similarity: float
    fitness: float
    xyz_path: str
    optimized_xyz_path: str
    xtb_stdout_path: str
    xtb_stderr_path: str


class ResultCache:
    """Простой persistent JSONL cache поверх in-memory dict.

    Почему не SQLite:
    - здесь важнее простота и прозрачность;
    - файл легко открыть вручную;
    - для текущей логики lookup по exact raw_smiles достаточно словаря в памяти.
    """

    def __init__(self, path: Path):
        self.path = path
        self.records: dict[str, CachedResult] = {}

    def open(self) -> None:
        """Загружает JSONL cache в память процесса."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = {}
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                rec = CachedResult(**payload)
                self.records[rec.raw_smiles] = rec

    def get(self, raw_smiles: str) -> CachedResult | None:
        """Возвращает cached result по exact raw_smiles, если он уже есть."""

        return self.records.get(raw_smiles)

    def put(self, record: CachedResult) -> None:
        """Сохраняет успешный результат и в память, и в JSONL на диск."""

        self.records[record.raw_smiles] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


class SimilarityIndex:
    """Предвычисленный QM9 similarity index.

    В оригинальном janus_1.py similarity к QM9 считалась каждый раз через полный
    проход по базе. Здесь мы сохраняем ту же исследовательскую идею, но делаем
    разумную инженерную оптимизацию: fingerprints reference-базы считаются один раз.
    """

    def __init__(self, json_path: str, radius: int = 2, n_bits: int = 1024, top_k: int = 5):
        self.json_path = json_path
        self.radius = radius
        self.n_bits = n_bits
        self.top_k = top_k
        self.records: list[dict[str, Any]] = []

    def build(self) -> None:
        """Строит reference fingerprints по QM9 один раз при init."""

        data = json.loads(Path(self.json_path).read_text(encoding="utf-8"))
        smiles_map = data.get("smiles", {})
        built: list[dict[str, Any]] = []
        for key, smiles in smiles_map.items():
            if not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=self.radius, nBits=self.n_bits)
            built.append({"id": str(key), "smiles": smiles, "fp": fp})
        self.records = built

    def score(self, mol: Chem.Mol) -> float:
        """Считает mean top-k Tanimoto similarity для молекулы-кандидата."""

        if not self.records:
            raise RuntimeError("Similarity index is empty")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=self.radius, nBits=self.n_bits)
        scores = [DataStructs.TanimotoSimilarity(fp, row["fp"]) for row in self.records]
        top = sorted(scores, reverse=True)[: self.top_k]
        return float(sum(top) / len(top))


# ============================================================================
# Molformer runtime
# ============================================================================
# Эта часть повторяет важную идею run_full.py:
# - encoder = MoLFormer
# - pooling = mean pooling
# - head = MLP regression head
# - checkpoint загружается через model_state


class MolFormerRegressor(nn.Module):
    """Регрессионная обёртка над MolFormer encoder."""

    def __init__(self, model_name: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.regressor = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(768, 768),
            nn.GELU(),
            nn.Linear(768, 1),
        )

    def forward(self, input_ids, attention_mask):
        """Возвращает batch предсказаний gap."""

        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        mol_emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        mol_emb = mol_emb.to(torch.float32)
        return self.regressor(mol_emb).squeeze(-1)


class RuntimeContext:
    """Глобальный runtime-контекст single-file запуска.

    Почему контекст здесь уместен:
    - файл специально монолитный;
    - JANUS вызывает обычную функцию fitness_function;
    - модели, tokenizer, кеш и similarity index должны жить долго и не
      пересоздаваться на каждом вызове fitness.
    """

    def __init__(self):
        self.device = torch.device(MOLFORMER_DEVICE if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.molformer = None
        self.ani_model = None
        self.similarity_index = SimilarityIndex(
            QM9_JSON_PATH,
            radius=SIMILARITY_RADIUS,
            n_bits=SIMILARITY_NBITS,
            top_k=SIMILARITY_TOPK,
        )
        self.cache = ResultCache(CACHE_PATH)

    def initialize(self) -> None:
        """Поднимает все долгоживущие компоненты один раз перед JANUS.run()."""

        # Подготовка директорий заранее упрощает отладку и не даёт рантайму
        # падать позже из-за банального отсутствия папок.
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        XYZ_DIR.mkdir(parents=True, exist_ok=True)
        XTB_DIR.mkdir(parents=True, exist_ok=True)

        # Кеш и similarity index нужны до первого fitness-вызова.
        self.cache.open()
        self.similarity_index.build()

        # Molformer поднимается один раз и остаётся в памяти на весь запуск.
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.molformer = MolFormerRegressor(MODEL_NAME).to(self.device)
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        if "model_state" not in ckpt:
            raise KeyError("Molformer checkpoint does not contain model_state")
        self.molformer.load_state_dict(ckpt["model_state"], strict=True)
        self.molformer.eval()

        # TorchANI тоже поднимаем один раз. Это важная инженерная оптимизация:
        # инициализация модели на каждом кандидате была бы слишком дорогой.
        self.ani_model = torchani.models.ANI2x().to(TORCHANI_DEVICE if torch.cuda.is_available() else "cpu")


# Один глобальный контекст достаточно прозрачен для single-file сценария.
CTX = RuntimeContext()


# ============================================================================
# Small helpers
# ============================================================================


def log_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Пишет одну structured-запись в JSONL-файл."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def update_progress_summary(event: dict[str, Any]) -> None:
    """Обновляет компактный summary-файл для быстрого status-check.

    В отличие от `progress_events.jsonl`, этот файл всегда содержит только
    последнее агрегированное состояние run и читается одной операцией.
    """

    summary: dict[str, Any] = {
        "last_update_ts": event["ts"],
        "last_event": event.get("event"),
        "last_candidate_id": event.get("candidate_id"),
        "last_raw_smiles": event.get("raw_smiles"),
        "current_stage": event.get("event"),
        "counts": {
            "fitness_started": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "geometry_done": 0,
            "molformer_done": 0,
            "xtb_done": 0,
            "similarity_done": 0,
            "fitness_done": 0,
            "fitness_failed": 0,
            "fitness_penalized": 0,
        },
    }
    if PROGRESS_SUMMARY_PATH.exists():
        try:
            summary = json.loads(PROGRESS_SUMMARY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    summary["last_update_ts"] = event["ts"]
    summary["last_event"] = event.get("event")
    summary["last_candidate_id"] = event.get("candidate_id")
    summary["last_raw_smiles"] = event.get("raw_smiles")
    summary["current_stage"] = event.get("event")

    counts = summary.setdefault("counts", {})
    key_map = {
        "fitness_start": "fitness_started",
        "cache_hit": "cache_hits",
        "cache_miss": "cache_misses",
        "geometry_done": "geometry_done",
        "molformer_done": "molformer_done",
        "xtb_done": "xtb_done",
        "similarity_done": "similarity_done",
        "fitness_done": "fitness_done",
        "fitness_failed": "fitness_failed",
        "fitness_penalized": "fitness_penalized",
    }
    count_key = key_map.get(str(event.get("event")))
    if count_key is not None:
        counts[count_key] = int(counts.get(count_key, 0)) + 1

    PROGRESS_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def log_progress_event(payload: dict[str, Any]) -> None:
    """Пишет lightweight progress-event и обновляет компактный summary."""

    event = {"ts": round(time.time(), 6), **payload}
    log_jsonl(PROGRESS_PATH, event)
    update_progress_summary(event)


def compute_fitness(gap_pred: float, gap_calc: float, similarity: float) -> float:
    """Считает fitness по инвариантной формуле проекта."""

    for value in (gap_pred, gap_calc, similarity):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value in fitness inputs: {value}")
    return abs(gap_pred - gap_calc) * similarity


def build_candidate_id() -> str:
    """Создаёт внутренний candidate_id только для логов и файловых артефактов."""

    return f"cand-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"


def parse_xtb_gap(output_text: str) -> float:
    """Достаёт HOMO-LUMO gap из stdout XTB."""

    for line in output_text.splitlines():
        if "HOMO-LUMO GAP" in line:
            return float(line.split()[3])
    raise ValueError("HOMO-LUMO GAP not found in XTB output")


def run_xtb(xyz_path: str, candidate_id: str) -> tuple[float, str, str]:
    """Запускает XTB на optimized XYZ и возвращает gap + пути к логам.

    Важно: XTB пишет побочные файлы (`charges`, `wbo`, `xtbrestart`,
    `xtbtopo.mol`) в текущую рабочую директорию процесса. Поэтому каждый вызов
    XTB изолируется в собственную candidate-папку внутри `XTB_DIR`, чтобы
    run-local артефакты не смешивались между разными JANUS-прогонами.
    """

    candidate_xtb_dir = XTB_DIR / candidate_id
    candidate_xtb_dir.mkdir(parents=True, exist_ok=True)

    input_xyz_path = candidate_xtb_dir / "input.xyz"
    input_xyz_path.write_text(Path(xyz_path).read_text(encoding="utf-8"), encoding="utf-8")

    stdout_path = candidate_xtb_dir / "xtb.stdout.txt"
    stderr_path = candidate_xtb_dir / "xtb.stderr.txt"

    # Каждый кандидат получает свою isolated XTB working directory. Это важно
    # не только для stdout/stderr, но и для скрытых побочных файлов самого XTB.
    #
    # Дополнительно мы явно задаём многопоточность через environment. В текущем
    # validation/runtime XTB вызывается последовательно, поэтому выгоднее дать
    # одному запуску много CPU-ядер, чем держать XTB в single-core.
    command = [XTB_EXECUTABLE, "--scc", str(input_xyz_path)]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(XTB_NUM_THREADS)
    env["MKL_NUM_THREADS"] = str(XTB_NUM_THREADS)
    env["OPENBLAS_NUM_THREADS"] = str(XTB_NUM_THREADS)
    env["VECLIB_MAXIMUM_THREADS"] = str(XTB_NUM_THREADS)
    env["NUMEXPR_NUM_THREADS"] = str(XTB_NUM_THREADS)
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
        env=env,
        cwd=str(candidate_xtb_dir),
    )
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"XTB failed with return code {completed.returncode}")
    gap = parse_xtb_gap(completed.stdout)
    return gap, str(stdout_path), str(stderr_path)


def molformer_predict(raw_smiles: str) -> float:
    """Считает Molformer prediction для одного raw SMILES."""

    if CTX.molformer is None or CTX.tokenizer is None:
        raise RuntimeError("Runtime context is not initialized")

    # Несмотря на single-candidate вызов, мы сохраняем тот же tokenization path,
    # который естественен для batch-capable Molformer runtime.
    batch = CTX.tokenizer(
        [raw_smiles],
        max_length=MAX_LEN,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        input_ids = batch["input_ids"].to(CTX.device)
        attention_mask = batch["attention_mask"].to(CTX.device)
        pred = CTX.molformer(input_ids, attention_mask)[0].detach().cpu().item()
    if not math.isfinite(pred):
        raise RuntimeError("Molformer produced a non-finite prediction")
    return float(pred)


def embed_molecule_with_multiple_seeds(mol: Chem.Mol, seeds: list[int] | None = None) -> int:
    """Пробует RDKit embedding несколько раз с разными seed.

    Это самый консервативный первый шаг повышения устойчивости geometry branch:
    мы не меняем сам embedding-алгоритм и не включаем дополнительные fallback-
    режимы, а только даём ETKDGv3 несколько независимых попыток старта.

    Returns:
        Использованный seed при успешном embedding.

    Raises:
        RuntimeError: Если embedding не удался ни на одном seed.
    """

    seeds = seeds or EMBED_SEEDS
    last_code = None
    for seed in seeds:
        params = rdDistGeom.ETKDGv3()
        params.randomSeed = int(seed)
        code = rdDistGeom.EmbedMolecule(mol, params)
        if code == 0:
            return seed
        last_code = code
    raise RuntimeError(f"3D embedding failed for all seeds {seeds}; last code={last_code}")


def smiles_to_optimized_xyz(
    raw_smiles: str,
    candidate_id: str,
    return_timings: bool = False,
    return_optimizer_trace: bool = False,
) -> (
    tuple[Chem.Mol, str, str]
    | tuple[Chem.Mol, str, str, dict[str, float]]
    | tuple[Chem.Mol, str, str, dict[str, float], list[dict[str, float | int | bool | None]]]
):
    """Строит локальную геометрию и возвращает base_mol, raw XYZ и optimized XYZ.

    При `return_timings=True` дополнительно возвращает разбивку geometry branch
    на подэтапы. При `return_optimizer_trace=True` дополнительно возвращает
    подробный trace оптимизатора TorchANI/BFGS: шаги, энергии и fmax.

    Возвращаем именно base_mol без добавленных водородов для similarity path,
    чтобы similarity считалась по молекулярной сути кандидата, а не по технике
    3D-подготовки.
    """

    timings: dict[str, float] = {}
    optimizer_trace: list[dict[str, float | int | bool | None]] = []

    t0 = time.perf_counter()
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    base_mol = Chem.Mol(mol)
    mol = Chem.AddHs(mol)
    timings["smiles_parse_addhs_sec"] = time.perf_counter() - t0

    # Этот блок повторяет ключевую химическую подготовку из исходной логики:
    # SMILES -> Mol -> AddHs -> ETKDG -> UFF -> XYZ.
    #
    # Здесь добавлен только один новый механизм устойчивости: несколько попыток
    # ETKDGv3 с разными randomSeed. Это минимальное изменение, которое не ломает
    # остальную geometry-логику и не меняет downstream-поведение Molformer/XTB.
    t0 = time.perf_counter()
    used_seed = embed_molecule_with_multiple_seeds(mol)
    timings["embedding_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    rdForceFieldHelpers.UFFOptimizeMolecule(mol)
    timings["uff_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    xyz_path = XYZ_DIR / f"{candidate_id}.xyz"
    xyz_path.write_text(Chem.MolToXYZBlock(mol), encoding="utf-8")
    timings["write_raw_xyz_sec"] = time.perf_counter() - t0

    # Фиксируем, какой seed сработал. Это важно для post-mortem анализа rare
    # geometry failures и для понимания, насколько часто первый seed недостаточен.
    # Такие service-события пишем в progress-лог, а не в fitness summary log,
    # чтобы `fitness_calls.jsonl` оставался чистым списком завершённых вызовов.
    log_progress_event(
        {
            "candidate_id": candidate_id,
            "raw_smiles": raw_smiles,
            "event": "embedding_success",
            "embedding_seed": used_seed,
        }
    )

    # Дальше идёт локальная TorchANI-оптимизация. Важно, что оптимизируем не
    # граф как таковой, а реальные координаты в XYZ-представлении.
    t0 = time.perf_counter()
    atoms = ase_io.read(str(xyz_path))
    timings["ase_read_sec"] = time.perf_counter() - t0

    if CTX.ani_model is None:
        raise RuntimeError("TorchANI model is not initialized")

    def _snapshot(step: int, converged: bool | None = None) -> None:
        """Снимает техническое состояние оптимизатора на текущем шаге."""

        energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        force_norms = np.linalg.norm(forces, axis=1)
        fmax = float(force_norms.max()) if len(force_norms) else 0.0
        optimizer_trace.append(
            {
                "step": int(step),
                "energy": energy,
                "fmax": fmax,
                "converged": converged,
            }
        )

    t0 = time.perf_counter()
    atoms.calc = CTX.ani_model.ase()
    optimizer = BFGS(atoms, logfile=None)
    if return_optimizer_trace:
        _snapshot(step=0, converged=None)
        optimizer.attach(lambda: _snapshot(step=optimizer.nsteps, converged=None), interval=1)
    optimizer.run(fmax=TORCHANI_FMAX, steps=TORCHANI_STEPS)
    timings["torchani_bfgs_sec"] = time.perf_counter() - t0
    timings["torchani_steps_taken"] = float(optimizer.nsteps)
    final_forces = atoms.get_forces()
    final_force_norms = np.linalg.norm(final_forces, axis=1)
    final_fmax = float(final_force_norms.max()) if len(final_force_norms) else 0.0
    timings["torchani_final_fmax"] = final_fmax
    timings["torchani_converged"] = float(final_fmax <= TORCHANI_FMAX)
    timings["torchani_final_energy"] = float(atoms.get_potential_energy())
    if return_optimizer_trace:
        if not optimizer_trace or optimizer_trace[-1].get("step") != int(optimizer.nsteps):
            _snapshot(step=optimizer.nsteps, converged=final_fmax <= TORCHANI_FMAX)
        optimizer_trace[-1]["converged"] = bool(final_fmax <= TORCHANI_FMAX)

    t0 = time.perf_counter()
    optimized_xyz_path = XYZ_DIR / f"{candidate_id}_opt.xyz"
    ase_io.write(str(optimized_xyz_path), atoms, format="xyz")
    timings["write_opt_xyz_sec"] = time.perf_counter() - t0

    timings["geometry_total_sec"] = sum(
        value for value in timings.values() if isinstance(value, (int, float))
    )

    if return_timings and return_optimizer_trace:
        return base_mol, str(xyz_path), str(optimized_xyz_path), timings, optimizer_trace
    if return_timings:
        return base_mol, str(xyz_path), str(optimized_xyz_path), timings
    return base_mol, str(xyz_path), str(optimized_xyz_path)


# ============================================================================
# JANUS-facing logic
# ============================================================================
# Здесь самое важное архитектурное ограничение:
# - JANUS видит только custom_filter и fitness_function;
# - никакого прямого управления population state мы не предполагаем;
# - значит все инженерные оптимизации должны быть внутренними и не ломать этот
#   интерфейс.


def custom_filter(smi: str) -> bool:
    """Сохраняет важный JANUS custom_filter из духа оригинального janus_1.py.

    Это НЕ декоративная функция. Она критична, потому что:
    - отсекает явно плохие/неудобные кандидаты до дорогого fitness path;
    - сохраняет логику допустимых SMILES из старого запуска;
    - влияет на реальное поведение JANUS search-space.
    """

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False

    # Сохраняем ключевую проверку embeddability через multiple conformers,
    # потому что пользователь явно просил не терять важность custom_filter.
    mol_h = Chem.AddHs(mol)
    cids = AllChem.EmbedMultipleConfs(mol_h, numConfs=10)
    if len(cids) == 0:
        return False

    # Ниже оставляем исходную эвристику допустимых символов и длины строки,
    # максимально близко к janus_1.py.
    search = "[abd-zABDEGI-MP-Z+]"
    if re.findall(search, str(smi)):
        return False
    if len(smi) > 81 or len(smi) < 3:
        return False
    return True


def fitness_function(raw_smiles: str) -> float:
    """Главный callback, который JANUS вызывает для одного candidate SMILES.

    Совместимость с JANUS обеспечивается именно здесь:
    - вход = один raw_smiles;
    - выход = один float;
    - кеширование полностью внутреннее и не меняет внешний API.
    """

    candidate_id = build_candidate_id()
    started = time.time()

    log_progress_event(
        {
            "event": "fitness_start",
            "candidate_id": candidate_id,
            "raw_smiles": raw_smiles,
        }
    )

    # Кеш по exact raw_smiles совместим с JANUS, потому что он просто заменяет
    # повторный дорогой расчёт на быстрый lookup, не меняя смысл результата.
    cached = CTX.cache.get(raw_smiles)
    if cached is not None:
        log_progress_event(
            {
                "event": "cache_hit",
                "candidate_id": candidate_id,
                "raw_smiles": raw_smiles,
                "latency_sec": round(time.time() - started, 6),
            }
        )
        log_jsonl(
            LOG_PATH,
            {
                "candidate_id": candidate_id,
                "raw_smiles": raw_smiles,
                "cache_hit": True,
                "fitness": cached.fitness,
                "gap_pred": cached.gap_pred,
                "gap_calc": cached.gap_calc,
                "similarity": cached.similarity,
                "latency_sec": round(time.time() - started, 6),
            },
        )
        return cached.fitness

    try:
        log_progress_event(
            {
                "event": "cache_miss",
                "candidate_id": candidate_id,
                "raw_smiles": raw_smiles,
            }
        )

        # 1. Геометрия.
        log_progress_event({"event": "geometry_start", "candidate_id": candidate_id})
        base_mol, xyz_path, optimized_xyz_path = smiles_to_optimized_xyz(raw_smiles, candidate_id)
        log_progress_event(
            {
                "event": "geometry_done",
                "candidate_id": candidate_id,
                "xyz_path": xyz_path,
                "optimized_xyz_path": optimized_xyz_path,
                "latency_sec": round(time.time() - started, 6),
            }
        )

        # 2. Molformer prediction по исходному raw_smiles.
        log_progress_event({"event": "molformer_start", "candidate_id": candidate_id})
        gap_pred = molformer_predict(raw_smiles)
        log_progress_event(
            {
                "event": "molformer_done",
                "candidate_id": candidate_id,
                "gap_pred": gap_pred,
                "latency_sec": round(time.time() - started, 6),
            }
        )

        # 3. XTB calculation по optimized XYZ.
        log_progress_event({"event": "xtb_start", "candidate_id": candidate_id})
        gap_calc, xtb_stdout_path, xtb_stderr_path = run_xtb(optimized_xyz_path, candidate_id)
        log_progress_event(
            {
                "event": "xtb_done",
                "candidate_id": candidate_id,
                "gap_calc": gap_calc,
                "xtb_stdout_path": xtb_stdout_path,
                "xtb_stderr_path": xtb_stderr_path,
                "latency_sec": round(time.time() - started, 6),
            }
        )

        # 4. Similarity к QM9 по Tanimoto mean top-5.
        log_progress_event({"event": "similarity_start", "candidate_id": candidate_id})
        similarity = CTX.similarity_index.score(base_mol)
        log_progress_event(
            {
                "event": "similarity_done",
                "candidate_id": candidate_id,
                "similarity": similarity,
                "latency_sec": round(time.time() - started, 6),
            }
        )

        # 5. Итоговый fitness.
        fitness = compute_fitness(gap_pred, gap_calc, similarity)

        # В кеш пишем только успешный end-to-end результат.
        # Это важно: failed cases не должны притворяться валидным cache hit.
        CTX.cache.put(
            CachedResult(
                raw_smiles=raw_smiles,
                gap_pred=gap_pred,
                gap_calc=gap_calc,
                similarity=similarity,
                fitness=fitness,
                xyz_path=xyz_path,
                optimized_xyz_path=optimized_xyz_path,
                xtb_stdout_path=xtb_stdout_path,
                xtb_stderr_path=xtb_stderr_path,
            )
        )

        log_progress_event(
            {
                "event": "fitness_done",
                "candidate_id": candidate_id,
                "raw_smiles": raw_smiles,
                "fitness": fitness,
                "latency_sec": round(time.time() - started, 6),
            }
        )

        # Успешный вызов пишем в structured log для аудита кандидатов.
        log_jsonl(
            LOG_PATH,
            {
                "candidate_id": candidate_id,
                "raw_smiles": raw_smiles,
                "cache_hit": False,
                "gap_pred": gap_pred,
                "gap_calc": gap_calc,
                "similarity": similarity,
                "fitness": fitness,
                "xyz_path": xyz_path,
                "optimized_xyz_path": optimized_xyz_path,
                "xtb_stdout_path": xtb_stdout_path,
                "xtb_stderr_path": xtb_stderr_path,
                "latency_sec": round(time.time() - started, 6),
            },
        )
        return fitness
    except Exception as exc:
        error_message = str(exc)
        latency_sec = round(time.time() - started, 6)

        # Для длинных JANUS run допускаем очень узкое исключение из fail-fast:
        # если конкретный кандидат не проходит RDKit 3D embedding даже после
        # multi-seed попыток, не роняем весь search run, а логируем событие и
        # возвращаем штрафной fitness. Это сохраняет устойчивость long-run
        # запуска, не маскируя остальные типы ошибок.
        if isinstance(exc, RuntimeError) and "3D embedding failed for all seeds" in error_message:
            penalty_fitness = 0.0
            log_progress_event(
                {
                    "event": "fitness_penalized",
                    "candidate_id": candidate_id,
                    "raw_smiles": raw_smiles,
                    "error_type": type(exc).__name__,
                    "error_message": error_message,
                    "returned_fitness": penalty_fitness,
                    "latency_sec": latency_sec,
                }
            )
            log_jsonl(
                FAILED_PATH,
                {
                    "candidate_id": candidate_id,
                    "raw_smiles": raw_smiles,
                    "error_type": type(exc).__name__,
                    "error_message": error_message,
                    "returned_fitness": penalty_fitness,
                    "failure_policy": "embedding_penalty_zero",
                    "latency_sec": latency_sec,
                },
            )
            return penalty_fitness

        log_progress_event(
            {
                "event": "fitness_failed",
                "candidate_id": candidate_id,
                "raw_smiles": raw_smiles,
                "error_type": type(exc).__name__,
                "error_message": error_message,
                "latency_sec": latency_sec,
            }
        )
        # Ошибки кандидата не прячем и не заменяем молча на surrogate fitness.
        # Это осознанное отличие от старых silent-fallback подходов.
        log_jsonl(
            FAILED_PATH,
            {
                "candidate_id": candidate_id,
                "raw_smiles": raw_smiles,
                "error_type": type(exc).__name__,
                "error_message": error_message,
                "latency_sec": latency_sec,
            },
        )
        raise


def configure_selfies_constraints() -> None:
    """Сохраняет настройку SELFIES constraints из духа оригинального скрипта."""

    default_constraints = selfies.get_semantic_constraints()
    new_constraints = default_constraints
    new_constraints["S"] = 2
    new_constraints["P"] = 3
    selfies.set_semantic_constraints(new_constraints)


def main() -> None:
    """Поднимает runtime и запускает JANUS в максимально прямом single-file виде."""

    # 1. Включаем нужные SELFIES constraints до создания JANUS.
    configure_selfies_constraints()

    # 2. Поднимаем долгоживущие компоненты один раз.
    CTX.initialize()

    # 3. Важно не потерять custom_filter: он включается прямо в params,
    #    как и в логике оригинального janus_1.py.
    params = dict(PARAMS_DICT)
    params["custom_filter"] = custom_filter

    # 4. JANUS видит только callback-и и параметры поиска.
    agent = JANUS(
        work_dir=str(WORK_DIR / "results"),
        fitness_function=fitness_function,
        start_population=START_POPULATION,
        verbose_out=True,
        **params,
    )

    # 5. Дальше управление передаётся upstream JANUS.
    agent.run()


if __name__ == "__main__":
    main()
