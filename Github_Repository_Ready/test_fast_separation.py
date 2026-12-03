"""Run an objective five-case check of the FastSpeakerSeparation engine.

The test cases must each contain these downloaded MiniLibriMix files:
    mixture.wav
    reference_speaker1.wav
    reference_speaker2.wav

Run with the project environment:
    .\\.venv\\Scripts\\python.exe .\\test_fast_separation.py

The script writes separated WAV files plus a JSON report beneath test_samples.
It evaluates the exact FastConvTasNetSeparator used by the GUI, not a separate
test-only model.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torchaudio

from FastSpeakerSeparation import FastConvTasNetSeparator


PROJECT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_CASE_DIRECTORY = PROJECT_DIRECTORY / "test_samples" / "mini_librimix"
DEFAULT_RESULTS_DIRECTORY = PROJECT_DIRECTORY / "test_samples" / "fast_results"
EPSILON = 1e-12


def _fit_length(signal: torch.Tensor, length: int) -> torch.Tensor:
    """Return a mono signal trimmed or zero-padded to an exact length."""
    signal = signal.detach().cpu().flatten().float()
    if signal.numel() >= length:
        return signal[:length]
    return torch.nn.functional.pad(signal, (0, length - signal.numel()))


def _load_mono_at_rate(audio_path: Path, sample_rate: int) -> torch.Tensor:
    waveform, input_rate = torchaudio.load(str(audio_path))
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if input_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, input_rate, sample_rate)
    return waveform.detach().cpu().flatten().float().contiguous()


def _si_sdr(estimate: torch.Tensor, reference: torch.Tensor) -> float:
    """Scale-invariant SDR in dB; source polarity does not affect the score."""
    length = min(estimate.numel(), reference.numel())
    estimate = estimate[:length].double()
    reference = reference[:length].double()
    estimate = estimate - estimate.mean()
    reference = reference - reference.mean()
    reference_energy = torch.dot(reference, reference)
    if float(reference_energy) <= EPSILON:
        return float("nan")
    target = torch.dot(estimate, reference) * reference / reference_energy
    noise = estimate - target
    score = 10.0 * torch.log10(
        (torch.dot(target, target) + EPSILON) / (torch.dot(noise, noise) + EPSILON)
    )
    return float(score.item())


def _source_correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    length = min(first.numel(), second.numel())
    first = first[:length].double() - first[:length].double().mean()
    second = second[:length].double() - second[:length].double().mean()
    denominator = torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second)
    if float(denominator) <= EPSILON:
        return float("nan")
    return float((torch.dot(first, second) / denominator).item())


def _snr(reference: torch.Tensor, error: torch.Tensor) -> float:
    length = min(reference.numel(), error.numel())
    numerator = torch.mean(reference[:length].double().square())
    denominator = torch.mean(error[:length].double().square())
    return float((10.0 * torch.log10((numerator + EPSILON) / (denominator + EPSILON))).item())


def _permutation_score(
    estimate1: torch.Tensor,
    estimate2: torch.Tensor,
    reference1: torch.Tensor,
    reference2: torch.Tensor,
) -> tuple[float, tuple[int, int], tuple[float, float]]:
    """Return the better of the two possible source-to-speaker assignments."""
    direct = (_si_sdr(estimate1, reference1), _si_sdr(estimate2, reference2))
    swapped = (_si_sdr(estimate1, reference2), _si_sdr(estimate2, reference1))
    direct_mean = sum(direct) / 2.0
    swapped_mean = sum(swapped) / 2.0
    if swapped_mean > direct_mean:
        return swapped_mean, (2, 1), swapped
    return direct_mean, (1, 2), direct


def _write_audio(audio_path: Path, samples: torch.Tensor, sample_rate: int) -> None:
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(audio_path), samples.detach().cpu().float().unsqueeze(0), sample_rate)


def _case_result(
    separator: FastConvTasNetSeparator,
    case_directory: Path,
    results_directory: Path,
) -> dict[str, Any]:
    mixture_path = case_directory / "mixture.wav"
    if not mixture_path.is_file():
        mixture_path = case_directory / "mix.wav"
    reference1_path = case_directory / "reference_speaker1.wav"
    if not reference1_path.is_file():
        reference1_path = case_directory / "s1.wav"
    reference2_path = case_directory / "reference_speaker2.wav"
    if not reference2_path.is_file():
        reference2_path = case_directory / "s2.wav"
    missing = [path.name for path in (mixture_path, reference1_path, reference2_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{case_directory.name} is missing: {', '.join(missing)}")

    started = time.perf_counter()
    estimate1, estimate2, sample_rate, details = separator.separate(mixture_path)
    elapsed_seconds = time.perf_counter() - started
    mixture = separator._load_input(mixture_path)
    reference1 = _load_mono_at_rate(reference1_path, sample_rate)
    reference2 = _load_mono_at_rate(reference2_path, sample_rate)
    length = min(
        mixture.numel(),
        estimate1.numel(),
        estimate2.numel(),
        reference1.numel(),
        reference2.numel(),
    )
    mixture = _fit_length(mixture, length)
    estimate1 = _fit_length(estimate1, length)
    estimate2 = _fit_length(estimate2, length)
    reference1 = _fit_length(reference1, length)
    reference2 = _fit_length(reference2, length)

    separated_score, assignment, individual_scores = _permutation_score(
        estimate1,
        estimate2,
        reference1,
        reference2,
    )
    mixture_baseline = (_si_sdr(mixture, reference1) + _si_sdr(mixture, reference2)) / 2.0
    reconstruction_snr = _snr(mixture, mixture - (estimate1 + estimate2))
    duration_seconds = length / sample_rate
    output_directory = results_directory / case_directory.name
    _write_audio(output_directory / "speaker1_fast.wav", estimate1, sample_rate)
    _write_audio(output_directory / "speaker2_fast.wav", estimate2, sample_rate)

    return {
        "case": case_directory.name,
        "duration_seconds": round(duration_seconds, 3),
        "processing_seconds": round(elapsed_seconds, 3),
        "real_time_factor": round(elapsed_seconds / duration_seconds, 3),
        "sample_rate": int(sample_rate),
        "sample_count": int(length),
        "output_rms": [
            round(float(torch.sqrt(torch.mean(estimate1.square())).item()), 8),
            round(float(torch.sqrt(torch.mean(estimate2.square())).item()), 8),
        ],
        "output_peak": [
            round(float(estimate1.abs().max().item()), 8),
            round(float(estimate2.abs().max().item()), 8),
        ],
        "output_correlation": round(_source_correlation(estimate1, estimate2), 5),
        "reconstruction_snr_db": round(reconstruction_snr, 3),
        "mixture_si_sdr_db": round(mixture_baseline, 3),
        "separated_pi_si_sdr_db": round(separated_score, 3),
        "si_sdri_db": round(separated_score - mixture_baseline, 3),
        "best_assignment": {"speaker1_fast": assignment[0], "speaker2_fast": assignment[1]},
        "individual_si_sdr_db": [round(score, 3) for score in individual_scores],
        "engine_details": {
            "engine": details.get("engine"),
            "chunk_count": details.get("chunk_count"),
            "reordered_chunks": details.get("reordered_chunks"),
            "identity_tracking_available": details.get("identity_tracking_available"),
            "used_fallback_window": details.get("used_fallback_window"),
            "device": details.get("device"),
        },
    }


def _print_result(result: dict[str, Any]) -> None:
    print(
        f"{result['case']}: {result['duration_seconds']:.2f}s audio, "
        f"{result['processing_seconds']:.2f}s processing "
        f"({result['real_time_factor']:.2f}x realtime), "
        f"PI-SI-SDRi {result['si_sdri_db']:.2f} dB, "
        f"reconstruction SNR {result['reconstruction_snr_db']:.2f} dB"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASE_DIRECTORY)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIRECTORY)
    arguments = parser.parse_args()
    case_directories = sorted(
        path
        for path in arguments.cases.glob("case_*")
        if path.is_dir()
        and ((path / "mixture.wav").is_file() or (path / "mix.wav").is_file())
    )
    if not case_directories:
        raise FileNotFoundError(f"No case_* folders found under {arguments.cases}")

    separator = FastConvTasNetSeparator()
    results = [_case_result(separator, case_directory, arguments.results) for case_directory in case_directories]
    report_path = arguments.results / "fast_test_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    for result in results:
        _print_result(result)
    average_si_sdri = sum(result["si_sdri_db"] for result in results) / len(results)
    average_rtf = sum(result["real_time_factor"] for result in results) / len(results)
    print(f"\nAverage PI-SI-SDRi: {average_si_sdri:.2f} dB")
    print(f"Average real-time factor: {average_rtf:.2f}x")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
