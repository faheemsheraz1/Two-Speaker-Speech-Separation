"""Create reproducible two-speaker evaluation sets and compare three models.

The final project proposal requires one common, held-out evaluation set for
Conv-TasNet, SepFormer, and NASS.  This script deliberately separates three
jobs which are often mixed together in student projects:

* ``manifest`` chooses and records held-out clean/noisy cases before testing;
* ``benchmark`` runs the same manifest through each selected pretrained model;
* objective results, timing, saved audio, and a blank listening-check sheet are
  written separately so paper-reported results cannot be confused with ours.

All scoring is permutation-invariant two-source SI-SDR improvement (PI-SI-SDRi)
at 8 kHz.  Model output labels are arbitrary, so the better of the two speaker
assignments is selected for each case only when calculating the metric.

Examples
--------
Create a 100-clean/100-noisy Libri2Mix manifest (if the official data is
already downloaded)::

    .\\.venv\\Scripts\\python.exe .\\comparison_benchmark.py manifest \
        --librimix-root D:\\datasets\\Libri2Mix --limit-per-condition 100 \
        --output benchmark_manifest.csv

Create a small pilot manifest from the included local samples::

    .\\.venv\\Scripts\\python.exe .\\comparison_benchmark.py manifest \
        --local-clean-root test_samples\\mini_librimix \
        --local-noisy-root test_samples\\dave_rir --output pilot_manifest.csv

Run the comparative benchmark::

    .\\.venv\\Scripts\\python.exe .\\comparison_benchmark.py benchmark \
        --manifest benchmark_manifest.csv --output-dir benchmark_results

NASS is invoked once through ``.nass_venv``.  Its historical dependencies stay
isolated from the desktop application's Python environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_DIRECTORY = Path(__file__).resolve().parent
TARGET_SAMPLE_RATE = 8000
EPSILON = 1e-12
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}
DEFAULT_SEPFORMER_DIRECTORY = (
    PROJECT_DIRECTORY
    / "pretrained_models"
    / "SepformerSeparation-51d06fc1f2df5fc9d4df723b87c605df"
)
DEFAULT_NASS_PYTHON = PROJECT_DIRECTORY / ".nass_venv" / "Scripts" / "python.exe"
DEFAULT_NASS_SCRIPT = PROJECT_DIRECTORY / "nass_inference.py"


@dataclass(frozen=True)
class ManifestCase:
    """One evaluation mixture and its two clean speech references."""

    case_id: str
    condition: str
    mixture_path: str
    source1_path: str
    source2_path: str
    noise_path: str = ""

    @classmethod
    def from_csv_row(cls, row: dict[str, str]) -> "ManifestCase":
        required = ("case_id", "condition", "mixture_path", "source1_path", "source2_path")
        missing = [name for name in required if not row.get(name, "").strip()]
        if missing:
            raise ValueError(f"Manifest row is missing {', '.join(missing)}: {row}")
        condition = row["condition"].strip().lower()
        if condition not in {"clean", "noisy"}:
            raise ValueError(
                f"{row['case_id']}: condition must be 'clean' or 'noisy', not {condition!r}."
            )
        return cls(
            case_id=row["case_id"].strip(),
            condition=condition,
            mixture_path=str(Path(row["mixture_path"]).expanduser().resolve()),
            source1_path=str(Path(row["source1_path"]).expanduser().resolve()),
            source2_path=str(Path(row["source2_path"]).expanduser().resolve()),
            noise_path=str(Path(row.get("noise_path", "")).expanduser().resolve())
            if row.get("noise_path", "").strip()
            else "",
        )

    def paths(self) -> tuple[Path, Path, Path]:
        return (Path(self.mixture_path), Path(self.source1_path), Path(self.source2_path))


def _require_audio_runtime() -> tuple[Any, Any]:
    """Import the project environment's PyTorch/TorchAudio only when needed."""
    try:
        import torch
        import torchaudio
    except ImportError as error:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            "PyTorch and TorchAudio are required. Activate .venv and install requirements.txt."
        ) from error
    return torch, torchaudio


def _existing_file(case_id: str, candidates: Iterable[Path]) -> Path:
    for path in candidates:
        if path.is_file():
            return path.resolve()
    names = ", ".join(path.name for path in candidates)
    raise FileNotFoundError(f"{case_id}: could not find any of: {names}")


def _local_cases(root: Path, condition: str) -> list[ManifestCase]:
    """Discover the two local sample layouts already used in this project."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Local case folder does not exist: {root}")
    cases: list[ManifestCase] = []
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        case_id = f"{condition}_{directory.name}"
        mixture = _existing_file(case_id, (directory / "mixture.wav", directory / "mix.wav"))
        source1 = _existing_file(
            case_id, (directory / "reference_speaker1.wav", directory / "s1.wav")
        )
        source2 = _existing_file(
            case_id, (directory / "reference_speaker2.wav", directory / "s2.wav")
        )
        cases.append(
            ManifestCase(
                case_id=case_id,
                condition=condition,
                mixture_path=str(mixture),
                source1_path=str(source1),
                source2_path=str(source2),
            )
        )
    if not cases:
        raise FileNotFoundError(f"No case folders found under {root}")
    return cases


def _find_librimix_split(root: Path, subset: str, split: str) -> Path:
    """Find the standard LibriMix audio split despite common extraction roots."""
    root = root.expanduser().resolve()
    candidates = (
        root / "wav8k" / subset / split,
        root / "wav8k" / split,
        root / subset / split,
        root / split,
        root,
    )
    for candidate in candidates:
        if (candidate / "mix_clean").is_dir() or (candidate / "mix_both").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find LibriMix mix_clean/mix_both directories below "
        f"{root}. Expected e.g. wav8k/{subset}/{split}/mix_clean."
    )


def _librimix_cases(
    root: Path,
    subset: str,
    split: str,
    conditions: Sequence[str],
    limit_per_condition: int | None,
    seed: int,
) -> list[ManifestCase]:
    """Build a deterministic held-out Libri2Mix set from official folders."""
    split_root = _find_librimix_split(root, subset, split)
    all_cases: list[ManifestCase] = []
    mixture_names = {"clean": "mix_clean", "noisy": "mix_both"}
    for condition in conditions:
        mixture_directory = split_root / mixture_names[condition]
        if not mixture_directory.is_dir():
            raise FileNotFoundError(
                f"LibriMix does not contain {mixture_directory}. "
                "Download/generate that condition or omit it from --conditions."
            )
        candidates: list[ManifestCase] = []
        for mixture in sorted(
            path
            for path in mixture_directory.rglob("*")
            if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
        ):
            relative_name = mixture.relative_to(mixture_directory)
            source1 = split_root / "s1" / relative_name
            source2 = split_root / "s2" / relative_name
            if not source1.is_file() or not source2.is_file():
                raise FileNotFoundError(
                    f"{mixture.name}: matching s1/s2 references are missing under {split_root}."
                )
            noise = split_root / "noise" / relative_name
            candidates.append(
                ManifestCase(
                    case_id=(
                        f"{condition}_"
                        f"{relative_name.with_suffix('').as_posix().replace('/', '__')}"
                    ),
                    condition=condition,
                    mixture_path=str(mixture.resolve()),
                    source1_path=str(source1.resolve()),
                    source2_path=str(source2.resolve()),
                    noise_path=str(noise.resolve()) if noise.is_file() else "",
                )
            )
        if limit_per_condition is not None:
            if limit_per_condition < 1:
                raise ValueError("--limit-per-condition must be at least 1.")
            if len(candidates) < limit_per_condition:
                raise ValueError(
                    f"Only {len(candidates)} {condition} cases are available, but "
                    f"--limit-per-condition={limit_per_condition} was requested."
                )
            chooser = random.Random(f"{seed}:{condition}")
            candidates = sorted(chooser.sample(candidates, limit_per_condition), key=lambda item: item.case_id)
        all_cases.extend(candidates)
    return all_cases


def _check_unique_case_ids(cases: Sequence[ManifestCase]) -> None:
    ids = [case.case_id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate case IDs in manifest: {', '.join(duplicates[:5])}")


def _audio_info(audio_path: Path) -> dict[str, Any]:
    """Read lightweight file information for the manifest EDA record."""
    _, torchaudio = _require_audio_runtime()
    metadata = torchaudio.info(str(audio_path))
    sample_rate = int(metadata.sample_rate)
    frames = int(metadata.num_frames)
    return {
        "sample_rate": sample_rate,
        "frames": frames,
        "channels": int(metadata.num_channels),
        "duration_seconds": (frames / sample_rate) if sample_rate else 0.0,
    }


def _write_manifest_eda(cases: Sequence[ManifestCase], manifest_path: Path) -> Path:
    """Write counts/durations/rates without modifying or using test labels."""
    records: list[dict[str, Any]] = []
    for case in cases:
        info = _audio_info(Path(case.mixture_path))
        records.append({"case_id": case.case_id, "condition": case.condition, **info})
    by_condition: dict[str, dict[str, Any]] = {}
    for condition in ("clean", "noisy"):
        condition_records = [record for record in records if record["condition"] == condition]
        if not condition_records:
            continue
        durations = [float(record["duration_seconds"]) for record in condition_records]
        rates = sorted({int(record["sample_rate"]) for record in condition_records})
        channels = sorted({int(record["channels"]) for record in condition_records})
        by_condition[condition] = {
            "case_count": len(condition_records),
            "total_duration_seconds": round(sum(durations), 3),
            "mean_duration_seconds": round(statistics.fmean(durations), 3),
            "min_duration_seconds": round(min(durations), 3),
            "max_duration_seconds": round(max(durations), 3),
            "sample_rates": rates,
            "channel_counts": channels,
        }
    output = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path.resolve()),
        "case_count": len(cases),
        "by_condition": by_condition,
        "records": records,
    }
    eda_path = manifest_path.with_name(f"{manifest_path.stem}_eda.json")
    eda_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return eda_path


def write_manifest(cases: Sequence[ManifestCase], output_path: Path) -> Path:
    """Persist a portable CSV manifest using absolute paths and fixed columns."""
    _check_unique_case_ids(cases)
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["case_id", "condition", "mixture_path", "source1_path", "source2_path", "noise_path"]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(case) for case in cases)
    return output_path


def read_manifest(manifest_path: Path) -> list[ManifestCase]:
    manifest_path = manifest_path.expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {manifest_path}")
    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Manifest has no cases: {manifest_path}")
    cases = [ManifestCase.from_csv_row(row) for row in rows]
    _check_unique_case_ids(cases)
    for case in cases:
        absent = [str(path) for path in case.paths() if not path.is_file()]
        if absent:
            raise FileNotFoundError(f"{case.case_id}: manifest paths are missing: {', '.join(absent)}")
    return cases


def _load_mono_at_target(audio_path: Path) -> Any:
    """Load an audio file in the common mono 8-kHz metric domain."""
    torch, torchaudio = _require_audio_runtime()
    waveform, sample_rate = torchaudio.load(str(audio_path))
    waveform = waveform.float()
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != TARGET_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sample_rate, TARGET_SAMPLE_RATE)
    return torch.nan_to_num(waveform.flatten().contiguous(), nan=0.0, posinf=0.0, neginf=0.0)


def _fit_length(signal: Any, length: int) -> Any:
    torch, _ = _require_audio_runtime()
    signal = signal.detach().cpu().flatten().float()
    if signal.numel() >= length:
        return signal[:length]
    return torch.nn.functional.pad(signal, (0, length - signal.numel()))


def si_sdr_db(estimate: Any, reference: Any) -> float:
    """Compute scale-invariant SDR in decibels for one estimated source."""
    torch, _ = _require_audio_runtime()
    length = min(int(estimate.numel()), int(reference.numel()))
    if length == 0:
        return float("nan")
    estimate = estimate[:length].double()
    reference = reference[:length].double()
    estimate = estimate - estimate.mean()
    reference = reference - reference.mean()
    reference_energy = torch.dot(reference, reference)
    if float(reference_energy) <= EPSILON:
        return float("nan")
    target = torch.dot(estimate, reference) * reference / reference_energy
    residual = estimate - target
    return float(
        (10.0 * torch.log10(
            (torch.dot(target, target) + EPSILON) / (torch.dot(residual, residual) + EPSILON)
        )).item()
    )


def permutation_invariant_si_sdr(
    estimate1: Any, estimate2: Any, reference1: Any, reference2: Any
) -> tuple[float, tuple[int, int], tuple[float, float]]:
    """Return the mean SI-SDR for the better of both possible assignments."""
    direct = (si_sdr_db(estimate1, reference1), si_sdr_db(estimate2, reference2))
    swapped = (si_sdr_db(estimate1, reference2), si_sdr_db(estimate2, reference1))
    direct_mean = statistics.fmean(direct)
    swapped_mean = statistics.fmean(swapped)
    if swapped_mean > direct_mean:
        return swapped_mean, (2, 1), swapped
    return direct_mean, (1, 2), direct


def score_two_speaker_estimates(
    mixture: Any, estimate1: Any, estimate2: Any, reference1: Any, reference2: Any
) -> dict[str, Any]:
    """Score two estimates using the proposal's permutation-invariant metric."""
    common_length = min(
        int(mixture.numel()),
        int(estimate1.numel()),
        int(estimate2.numel()),
        int(reference1.numel()),
        int(reference2.numel()),
    )
    if common_length < 2:
        raise ValueError("Cannot score an empty or one-sample recording.")
    mixture = _fit_length(mixture, common_length)
    estimate1 = _fit_length(estimate1, common_length)
    estimate2 = _fit_length(estimate2, common_length)
    reference1 = _fit_length(reference1, common_length)
    reference2 = _fit_length(reference2, common_length)
    separated_score, assignment, individual_scores = permutation_invariant_si_sdr(
        estimate1, estimate2, reference1, reference2
    )
    mixture_score = statistics.fmean((si_sdr_db(mixture, reference1), si_sdr_db(mixture, reference2)))
    return {
        "sample_count": common_length,
        "duration_seconds": common_length / TARGET_SAMPLE_RATE,
        "mixture_si_sdr_db": mixture_score,
        "pi_si_sdr_db": separated_score,
        "pi_si_sdri_db": separated_score - mixture_score,
        "best_assignment": "estimate1->source%d, estimate2->source%d" % assignment,
        "source_scores_si_sdr_db": list(individual_scores),
    }


def _save_audio(audio_path: Path, samples: Any) -> None:
    """Save a waveform safely for listening; never alter the metric waveform."""
    torch, torchaudio = _require_audio_runtime()
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    waveform = torch.nan_to_num(samples.detach().cpu().flatten().float())
    peak = float(waveform.abs().max().item()) if waveform.numel() else 0.0
    if peak > 0.99:
        waveform = waveform * (0.99 / peak)
    torchaudio.save(str(audio_path), waveform.unsqueeze(0), TARGET_SAMPLE_RATE)


class ConvTasNetAdapter:
    name = "convtasnet"

    def __init__(self, device: str) -> None:
        torch, torchaudio = _require_audio_runtime()
        # TorchAudio appends ``torchaudio/models`` beneath Torch Hub's root.
        # This is the same cache root used by the existing FastSpeaker GUI.
        cache_directory = PROJECT_DIRECTORY / "model_cache"
        cache_directory.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(cache_directory))
        try:
            bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
        except AttributeError as error:  # pragma: no cover - version-specific
            raise RuntimeError("This TorchAudio version lacks CONVTASNET_BASE_LIBRI2MIX.") from error
        self.torch = torch
        self.device = torch.device(device)
        self.model = bundle.get_model().to(self.device).eval()

    def separate(self, mixture: Any) -> Any:
        with self.torch.inference_mode():
            estimates = self.model(mixture.view(1, 1, -1).to(self.device))
        if estimates.ndim != 3 or estimates.shape[1] < 2:
            raise RuntimeError("Conv-TasNet did not return two estimated speakers.")
        return estimates[0, :2].detach().cpu().float()


class SepFormerAdapter:
    name = "sepformer"

    def __init__(self, device: str, model_directory: Path) -> None:
        torch, _ = _require_audio_runtime()
        model_directory = model_directory.expanduser().resolve()
        if not model_directory.is_dir():
            raise FileNotFoundError(
                "The local SepFormer checkpoint is missing: " f"{model_directory}"
            )
        try:
            from speechbrain.inference.separation import SepformerSeparation
        except ImportError:
            try:
                from speechbrain.pretrained import SepformerSeparation
            except ImportError as error:  # pragma: no cover - environment-specific
                raise RuntimeError("SpeechBrain SepformerSeparation is not installed.") from error
        self.torch = torch
        self.device = torch.device(device)
        self.model = SepformerSeparation.from_hparams(
            source=str(model_directory),
            savedir=str(model_directory),
            run_opts={"device": str(self.device)},
        )

    def separate(self, mixture: Any) -> Any:
        with self.torch.inference_mode():
            estimates = self.model.separate_batch(mixture.unsqueeze(0).to(self.device))
        if isinstance(estimates, tuple):
            estimates = estimates[0]
        if estimates.ndim != 3 or estimates.shape[0] != 1:
            raise RuntimeError("SepFormer returned an unexpected tensor shape.")
        # SpeechBrain's local Libri2Mix checkpoint returns [batch, time, speaker].
        if estimates.shape[-1] >= 2:
            estimates = estimates[0, :, :2].transpose(0, 1)
        elif estimates.shape[1] >= 2:
            estimates = estimates[0, :2, :]
        else:
            raise RuntimeError("SepFormer did not return two estimated speakers.")
        return estimates.detach().cpu().float()


def _device_name(requested: str) -> str:
    torch, _ = _require_audio_runtime()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")
    return requested


def _write_rows_csv(rows: Sequence[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summaries(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for model in sorted({str(row["model"]) for row in rows}):
        for condition in ("clean", "noisy"):
            selected = [row for row in rows if row["model"] == model and row["condition"] == condition]
            if not selected:
                continue
            def mean(field: str) -> float:
                values = [float(row[field]) for row in selected]
                return statistics.fmean(values)
            summaries.append(
                {
                    "model": model,
                    "condition": condition,
                    "case_count": len(selected),
                    "mean_pi_si_sdri_db": mean("pi_si_sdri_db"),
                    "mean_pi_si_sdr_db": mean("pi_si_sdr_db"),
                    "mean_mixture_si_sdr_db": mean("mixture_si_sdr_db"),
                    "mean_inference_seconds": mean("inference_seconds"),
                    "mean_real_time_factor": mean("real_time_factor"),
                }
            )
    return summaries


def _write_listening_template(rows: Sequence[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "case_id", "condition", "model", "speaker1_path", "speaker2_path",
        "listener", "listening_date", "separation_rating_1_to_5", "notes",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "case_id": row["case_id"],
                    "condition": row["condition"],
                    "model": row["model"],
                    "speaker1_path": row["speaker1_path"],
                    "speaker2_path": row["speaker2_path"],
                }
            )


def _write_group_results_markdown(
    summaries: Sequence[dict[str, Any]], output_path: Path
) -> None:
    """Create a paste-ready report table while keeping it distinct from papers."""
    lines = [
        "# Group-run benchmark results",
        "",
        "> These are our own measured results, not values reported by any research paper.",
        "",
        "| Model | Condition | Cases | Mean PI-SI-SDRi (dB) | Mean PI-SI-SDR (dB) | Mean inference (s) | Mean RTF |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            "| {model} | {condition} | {case_count} | {mean_pi_si_sdri_db:.3f} | "
            "{mean_pi_si_sdr_db:.3f} | {mean_inference_seconds:.3f} | "
            "{mean_real_time_factor:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "PI-SI-SDRi uses the better of the two possible output-to-reference "
            "speaker assignments. Timing includes the model separation pass only; "
            "file I/O and metric computation are excluded.",
            "",
            "See `experiment_metadata.json`, `per_case_results.csv`, and the blank "
            "`listening_check_template.csv` before writing conclusions.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_nass(
    manifest_path: Path, output_root: Path, nass_python: Path, nass_script: Path
) -> dict[str, dict[str, Any]]:
    """Run all cases once in NASS's isolated environment and read its report."""
    nass_python = nass_python.expanduser().resolve()
    nass_script = nass_script.expanduser().resolve()
    if not nass_python.is_file():
        raise FileNotFoundError(f"NASS Python executable is missing: {nass_python}")
    if not nass_script.is_file():
        raise FileNotFoundError(f"NASS runner is missing: {nass_script}")
    nass_output = output_root / "audio" / "nass"
    command = [
        str(nass_python), str(nass_script), "--manifest", str(manifest_path.resolve()),
        "--output-dir", str(nass_output.resolve()),
    ]
    completed = subprocess.run(
        command, cwd=str(PROJECT_DIRECTORY), text=True, capture_output=True, check=False
    )
    (output_root / "nass_console.log").write_text(
        (completed.stdout or "") + ("\nSTDERR:\n" + completed.stderr if completed.stderr else ""),
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "NASS inference failed. Read "
            f"{output_root / 'nass_console.log'} for the complete diagnostic."
        )
    report_path = nass_output / "nass_inference_report.json"
    if not report_path.is_file():
        raise RuntimeError(f"NASS completed without its expected report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {str(item["case_id"]): item for item in report}


def _evaluate_one(
    model_name: str,
    case: ManifestCase,
    estimates: Any,
    inference_seconds: float,
    audio_directory: Path,
) -> dict[str, Any]:
    if estimates.ndim != 2 or estimates.shape[0] < 2:
        raise RuntimeError(f"{model_name} {case.case_id}: expected [two speakers, samples].")
    mixture = _load_mono_at_target(Path(case.mixture_path))
    reference1 = _load_mono_at_target(Path(case.source1_path))
    reference2 = _load_mono_at_target(Path(case.source2_path))
    estimate1 = estimates[0]
    estimate2 = estimates[1]
    metrics = score_two_speaker_estimates(mixture, estimate1, estimate2, reference1, reference2)
    case_audio = audio_directory / model_name / case.case_id
    speaker1_path = case_audio / f"speaker1_{model_name}.wav"
    speaker2_path = case_audio / f"speaker2_{model_name}.wav"
    _save_audio(speaker1_path, estimate1)
    _save_audio(speaker2_path, estimate2)
    duration = float(metrics["duration_seconds"])
    return {
        "case_id": case.case_id,
        "condition": case.condition,
        "model": model_name,
        "sample_rate": TARGET_SAMPLE_RATE,
        "sample_count": metrics["sample_count"],
        "duration_seconds": duration,
        "inference_seconds": inference_seconds,
        "real_time_factor": inference_seconds / duration if duration else float("nan"),
        "mixture_si_sdr_db": metrics["mixture_si_sdr_db"],
        "pi_si_sdr_db": metrics["pi_si_sdr_db"],
        "pi_si_sdri_db": metrics["pi_si_sdri_db"],
        "best_assignment": metrics["best_assignment"],
        "source1_si_sdr_db": metrics["source_scores_si_sdr_db"][0],
        "source2_si_sdr_db": metrics["source_scores_si_sdr_db"][1],
        "speaker1_path": str(speaker1_path.resolve()),
        "speaker2_path": str(speaker2_path.resolve()),
    }


def run_benchmark(arguments: argparse.Namespace) -> int:
    cases = read_manifest(arguments.manifest)
    if arguments.limit is not None:
        if arguments.limit < 1:
            raise ValueError("--limit must be at least 1.")
        cases = cases[: arguments.limit]
    output_root = arguments.output_dir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = _device_name(arguments.device)
    selected_models = list(dict.fromkeys(arguments.models))
    results: list[dict[str, Any]] = []

    adapters: dict[str, Any] = {}
    if "convtasnet" in selected_models:
        print("Loading Conv-TasNet...")
        adapters["convtasnet"] = ConvTasNetAdapter(device)
    if "sepformer" in selected_models:
        print("Loading SepFormer...")
        adapters["sepformer"] = SepFormerAdapter(device, arguments.sepformer_directory)

    for model_name in ("convtasnet", "sepformer"):
        adapter = adapters.get(model_name)
        if adapter is None:
            continue
        for case in cases:
            mixture = _load_mono_at_target(Path(case.mixture_path))
            started = time.perf_counter()
            estimates = adapter.separate(mixture)
            inference_seconds = time.perf_counter() - started
            row = _evaluate_one(
                model_name, case, estimates, inference_seconds, output_root / "audio"
            )
            results.append(row)
            print(
                f"{model_name:11} {case.case_id}: PI-SI-SDRi {row['pi_si_sdri_db']:.2f} dB, "
                f"{row['real_time_factor']:.2f}x realtime"
            )

    if "nass" in selected_models:
        print("Running NASS in its isolated environment...")
        # Always give NASS the exact selected rows.  In particular, --limit
        # must not accidentally make the other two models process fewer cases
        # than NASS.
        nass_manifest = write_manifest(cases, output_root / "nass_selected_manifest.csv")
        nass_report = _run_nass(
            nass_manifest, output_root, arguments.nass_python, arguments.nass_script
        )
        _, torchaudio = _require_audio_runtime()
        for case in cases:
            item = nass_report.get(case.case_id)
            if item is None:
                raise RuntimeError(f"NASS report did not contain case {case.case_id}.")
            outputs = item.get("outputs", {})
            speaker1 = Path(outputs.get("speaker1_nass.wav", ""))
            speaker2 = Path(outputs.get("speaker2_nass.wav", ""))
            if not speaker1.is_file() or not speaker2.is_file():
                raise RuntimeError(f"NASS outputs are missing for {case.case_id}.")
            first, first_rate = torchaudio.load(str(speaker1))
            second, second_rate = torchaudio.load(str(speaker2))
            if first_rate != TARGET_SAMPLE_RATE or second_rate != TARGET_SAMPLE_RATE:
                raise RuntimeError(f"NASS output sample rate was not {TARGET_SAMPLE_RATE} Hz.")
            import torch
            estimates = torch.stack((first.flatten(), second.flatten()))
            row = _evaluate_one(
                "nass",
                case,
                estimates,
                float(item["inference_seconds"]),
                output_root / "audio",
            )
            results.append(row)
            print(
                f"nass        {case.case_id}: PI-SI-SDRi {row['pi_si_sdri_db']:.2f} dB, "
                f"{row['real_time_factor']:.2f}x realtime"
            )

    results.sort(key=lambda row: (row["model"], row["condition"], row["case_id"]))
    _write_rows_csv(results, output_root / "per_case_results.csv")
    (output_root / "per_case_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary_rows = _summaries(results)
    _write_rows_csv(summary_rows, output_root / "summary_by_model_and_condition.csv")
    _write_group_results_markdown(summary_rows, output_root / "group_results_summary.md")
    _write_listening_template(results, output_root / "listening_check_template.csv")
    torch, _ = _require_audio_runtime()
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(arguments.manifest.expanduser().resolve()),
        "case_count": len(cases),
        "models": selected_models,
        "device": device,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "metric": "permutation-invariant SI-SDR improvement (PI-SI-SDRi), dB",
        "timing_scope": "model forward/separation only; file I/O and metric computation excluded",
        "warning": "These are group-run results. Do not substitute paper-reported results.",
    }
    (output_root / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"\nSaved per-case results: {output_root / 'per_case_results.csv'}")
    print(f"Saved summary: {output_root / 'summary_by_model_and_condition.csv'}")
    print(f"Saved report table: {output_root / 'group_results_summary.md'}")
    print(f"Saved blank listening template: {output_root / 'listening_check_template.csv'}")
    return 0


def run_manifest(arguments: argparse.Namespace) -> int:
    requested_sources = sum(
        source is not None
        for source in (arguments.librimix_root, arguments.local_clean_root, arguments.local_noisy_root)
    )
    if not requested_sources:
        raise ValueError("Provide --librimix-root and/or a local clean/noisy root.")
    cases: list[ManifestCase] = []
    if arguments.librimix_root is not None:
        cases.extend(
            _librimix_cases(
                arguments.librimix_root,
                arguments.subset,
                arguments.split,
                arguments.conditions,
                arguments.limit_per_condition,
                arguments.seed,
            )
        )
    if arguments.local_clean_root is not None:
        cases.extend(_local_cases(arguments.local_clean_root, "clean"))
    if arguments.local_noisy_root is not None:
        cases.extend(_local_cases(arguments.local_noisy_root, "noisy"))
    output_path = write_manifest(sorted(cases, key=lambda item: item.case_id), arguments.output)
    eda_path = _write_manifest_eda(cases, output_path)
    print(f"Manifest: {output_path} ({len(cases)} cases)")
    print(f"EDA record: {eda_path}")
    return 0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest", help="Create a held-out evaluation manifest.")
    manifest.add_argument("--output", type=Path, required=True)
    manifest.add_argument("--librimix-root", type=Path)
    manifest.add_argument("--subset", choices=("min", "max"), default="min")
    manifest.add_argument("--split", default="test")
    manifest.add_argument("--conditions", nargs="+", choices=("clean", "noisy"), default=("clean", "noisy"))
    manifest.add_argument("--limit-per-condition", type=int)
    manifest.add_argument("--seed", type=int, default=2026)
    manifest.add_argument("--local-clean-root", type=Path)
    manifest.add_argument("--local-noisy-root", type=Path)
    manifest.set_defaults(handler=run_manifest)

    benchmark = subparsers.add_parser("benchmark", help="Run/model-score one fixed manifest.")
    benchmark.add_argument("--manifest", type=Path, required=True)
    benchmark.add_argument("--output-dir", type=Path, required=True)
    benchmark.add_argument(
        "--models", nargs="+", choices=("convtasnet", "sepformer", "nass"),
        default=("convtasnet", "sepformer", "nass"),
    )
    benchmark.add_argument("--limit", type=int)
    benchmark.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    benchmark.add_argument("--sepformer-directory", type=Path, default=DEFAULT_SEPFORMER_DIRECTORY)
    benchmark.add_argument("--nass-python", type=Path, default=DEFAULT_NASS_PYTHON)
    benchmark.add_argument("--nass-script", type=Path, default=DEFAULT_NASS_SCRIPT)
    benchmark.set_defaults(handler=run_benchmark)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    raise SystemExit(arguments.handler(arguments))
