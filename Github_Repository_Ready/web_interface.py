"""Local browser interface for comparing Conv-TasNet, SepFormer, and NASS.

Run with the project's main environment::

    .\\.venv\\Scripts\\python.exe .\\web_interface.py

Then open http://127.0.0.1:7860.  The page is deliberately local-only: audio,
model checkpoints, and generated WAVs remain on this computer.  NASS runs via
its separate Python 3.10 environment, exactly as it does in the benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
import traceback
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from flask import Flask, abort, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from comparison_benchmark import (
    DEFAULT_NASS_PYTHON,
    DEFAULT_NASS_SCRIPT,
    DEFAULT_SEPFORMER_DIRECTORY,
    TARGET_SAMPLE_RATE,
    ConvTasNetAdapter,
    SepFormerAdapter,
    _load_mono_at_target,
    _save_audio,
    score_two_speaker_estimates,
)


PROJECT_DIRECTORY = Path(__file__).resolve().parent
RESULTS_DIRECTORY = PROJECT_DIRECTORY / "web_results"
ALLOWED_AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}
MODEL_DETAILS = {
    "convtasnet": {
        "label": "Conv-TasNet",
        "short": "Fast baseline",
        "description": "Fast 8 kHz convolutional separation model. Best when you need a quick comparison.",
    },
    "sepformer": {
        "label": "SepFormer",
        "short": "Attention model",
        "description": "Self-attention separator. Usually stronger quality, but much slower on a CPU.",
    },
    "nass": {
        "label": "NASS",
        "short": "Noise-aware model",
        "description": "Noise-aware SepFormer variant. It also saves an estimated residual-noise track.",
    },
}


@dataclass
class UploadedInputs:
    """The safely stored inputs for one local browser job."""

    job_id: str
    job_directory: Path
    mixture_path: Path
    reference1_path: Path | None
    reference2_path: Path | None
    condition: str


class LocalSeparationService:
    """Serialise model use and retain loaded Conv-TasNet/SepFormer instances."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._convtasnet: ConvTasNetAdapter | None = None
        self._sepformer: SepFormerAdapter | None = None

    def _get_adapter(self, model_name: str) -> Any:
        if model_name == "convtasnet":
            if self._convtasnet is None:
                self._convtasnet = ConvTasNetAdapter("cpu")
            return self._convtasnet
        if model_name == "sepformer":
            if self._sepformer is None:
                self._sepformer = SepFormerAdapter("cpu", DEFAULT_SEPFORMER_DIRECTORY)
            return self._sepformer
        raise ValueError(f"Unknown local adapter: {model_name}")

    @staticmethod
    def _metric_payload(
        mixture: Any,
        estimates: Any,
        reference1: Any | None,
        reference2: Any | None,
    ) -> dict[str, Any] | None:
        if reference1 is None or reference2 is None:
            return None
        metrics = score_two_speaker_estimates(
            mixture, estimates[0], estimates[1], reference1, reference2
        )
        return {
            "pi_si_sdri_db": round(float(metrics["pi_si_sdri_db"]), 3),
            "pi_si_sdr_db": round(float(metrics["pi_si_sdr_db"]), 3),
            "mixture_si_sdr_db": round(float(metrics["mixture_si_sdr_db"]), 3),
            "best_assignment": str(metrics["best_assignment"]),
        }

    @staticmethod
    def _no_reference_diagnostics(mixture: Any, estimates: Any) -> dict[str, float | None]:
        """Compute honest self-checks when clean speaker references do not exist.

        These values quantify gain-aligned mixture consistency and differences
        between the two estimated tracks. They are not a replacement for
        PI-SI-SDRi and must never be interpreted as ground-truth separation
        quality.
        """
        length = min(
            int(mixture.numel()),
            int(estimates[0].numel()),
            int(estimates[1].numel()),
        )
        if length < 2:
            return {
                "mixture_consistency_snr_db": None,
                "output_similarity_abs": None,
                "energy_difference_db": None,
            }
        mix = mixture[:length].detach().cpu().double()
        speaker1 = estimates[0][:length].detach().cpu().double()
        speaker2 = estimates[1][:length].detach().cpu().double()
        epsilon = 1e-12
        mixture_power = float(mix.square().mean().item())
        raw_reconstruction = speaker1 + speaker2
        reconstruction_energy = float(raw_reconstruction.square().sum().item())
        # Different pretrained models may use different output loudness. Align
        # one shared gain before checking whether the two estimates reconstruct
        # the mixture; independently fitting each speaker would be misleading.
        shared_gain = (
            float((mix * raw_reconstruction).sum().item())
            / (reconstruction_energy + epsilon)
            if reconstruction_energy > epsilon
            else 0.0
        )
        residual_power = float(
            (mix - shared_gain * raw_reconstruction).square().mean().item()
        )
        consistency = 10.0 * math.log10(
            (mixture_power + epsilon) / (residual_power + epsilon)
        )
        first_centered = speaker1 - speaker1.mean()
        second_centered = speaker2 - speaker2.mean()
        correlation_denominator = float(
            first_centered.square().sum().sqrt().item()
            * second_centered.square().sum().sqrt().item()
        )
        similarity = (
            abs(float((first_centered * second_centered).sum().item() / correlation_denominator))
            if correlation_denominator > epsilon
            else None
        )
        first_power = float(speaker1.square().mean().item())
        second_power = float(speaker2.square().mean().item())
        energy_difference = 10.0 * math.log10(
            (first_power + epsilon) / (second_power + epsilon)
        )
        return {
            "mixture_consistency_snr_db": round(consistency, 3),
            "output_similarity_abs": round(similarity, 4) if similarity is not None else None,
            "energy_difference_db": round(energy_difference, 3),
        }

    @staticmethod
    def _audio_link(job_id: str, job_directory: Path, audio_path: Path) -> str:
        relative_path = audio_path.resolve().relative_to(job_directory.resolve()).as_posix()
        return url_for("serve_result", job_id=job_id, filename=relative_path)

    def _save_two_speakers(
        self,
        job_id: str,
        job_directory: Path,
        model_name: str,
        estimates: Any,
    ) -> list[dict[str, str]]:
        output_directory = job_directory / "outputs" / model_name
        first_path = output_directory / f"speaker1_{model_name}.wav"
        second_path = output_directory / f"speaker2_{model_name}.wav"
        _save_audio(first_path, estimates[0])
        _save_audio(second_path, estimates[1])
        return [
            {"label": "Speaker 1", "path": str(first_path), "url": self._audio_link(job_id, job_directory, first_path)},
            {"label": "Speaker 2", "path": str(second_path), "url": self._audio_link(job_id, job_directory, second_path)},
        ]

    def _run_nass(
        self,
        job_id: str,
        job_directory: Path,
        mixture_path: Path,
        mixture: Any,
        reference1: Any | None,
        reference2: Any | None,
    ) -> dict[str, Any]:
        """Delegate NASS to its compatible Python environment once per UI job."""
        if not DEFAULT_NASS_PYTHON.is_file():
            raise FileNotFoundError(
                "NASS is not configured. Run .\\setup_nass.ps1 before selecting NASS."
            )
        output_directory = job_directory / "outputs" / "nass"
        command = [
            str(DEFAULT_NASS_PYTHON),
            str(DEFAULT_NASS_SCRIPT),
            "--input",
            str(mixture_path),
            "--output-dir",
            str(output_directory),
        ]
        completed = subprocess.run(
            command,
            cwd=str(PROJECT_DIRECTORY),
            text=True,
            capture_output=True,
            check=False,
        )
        log_path = job_directory / "nass_console.log"
        log_path.write_text(
            (completed.stdout or "")
            + ("\nSTDERR:\n" + completed.stderr if completed.stderr else ""),
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "NASS did not finish. Open the job's nass_console.log for the full error."
            )
        report_path = output_directory / "nass_inference_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not report:
            raise RuntimeError("NASS completed without an inference report.")
        item = report[0]
        paths = item.get("outputs", {})
        speaker1 = Path(paths.get("speaker1_nass.wav", ""))
        speaker2 = Path(paths.get("speaker2_nass.wav", ""))
        noise = Path(paths.get("noise_nass.wav", ""))
        if not speaker1.is_file() or not speaker2.is_file():
            raise RuntimeError("NASS completed without two speech output WAV files.")
        estimate1 = _load_mono_at_target(speaker1)
        estimate2 = _load_mono_at_target(speaker2)
        outputs = [
            {"label": "Speaker 1", "path": str(speaker1), "url": self._audio_link(job_id, job_directory, speaker1)},
            {"label": "Speaker 2", "path": str(speaker2), "url": self._audio_link(job_id, job_directory, speaker2)},
        ]
        if noise.is_file():
            outputs.append(
                {"label": "Estimated noise", "path": str(noise), "url": self._audio_link(job_id, job_directory, noise)}
            )
        duration = float(item["duration_seconds"])
        return {
            "model": "nass",
            "label": MODEL_DETAILS["nass"]["label"],
            "short": MODEL_DETAILS["nass"]["short"],
            "inference_seconds": round(float(item["inference_seconds"]), 3),
            "real_time_factor": round(float(item["inference_seconds"]) / duration, 3),
            "metrics": self._metric_payload(
                mixture, [estimate1, estimate2], reference1, reference2
            ),
            "diagnostics": self._no_reference_diagnostics(
                mixture, [estimate1, estimate2]
            ),
            "outputs": outputs,
            "nass_log_url": self._audio_link(job_id, job_directory, log_path),
        }

    def run(
        self,
        inputs: UploadedInputs,
        selected_models: list[str],
    ) -> dict[str, Any]:
        """Run selected models, retaining independent errors rather than losing a job."""
        with self._lock:
            mixture = _load_mono_at_target(inputs.mixture_path)
            reference1 = (
                _load_mono_at_target(inputs.reference1_path)
                if inputs.reference1_path is not None
                else None
            )
            reference2 = (
                _load_mono_at_target(inputs.reference2_path)
                if inputs.reference2_path is not None
                else None
            )
            duration_seconds = float(mixture.numel()) / TARGET_SAMPLE_RATE
            model_results: list[dict[str, Any]] = []
            for model_name in selected_models:
                try:
                    if model_name == "nass":
                        model_results.append(
                            self._run_nass(
                                inputs.job_id,
                                inputs.job_directory,
                                inputs.mixture_path,
                                mixture,
                                reference1,
                                reference2,
                            )
                        )
                        continue
                    adapter = self._get_adapter(model_name)
                    started = time.perf_counter()
                    estimates = adapter.separate(mixture)
                    inference_seconds = time.perf_counter() - started
                    model_results.append(
                        {
                            "model": model_name,
                            "label": MODEL_DETAILS[model_name]["label"],
                            "short": MODEL_DETAILS[model_name]["short"],
                            "inference_seconds": round(inference_seconds, 3),
                            "real_time_factor": round(inference_seconds / duration_seconds, 3),
                            "metrics": self._metric_payload(
                                mixture, estimates, reference1, reference2
                            ),
                            "diagnostics": self._no_reference_diagnostics(
                                mixture, estimates
                            ),
                            "outputs": self._save_two_speakers(
                                inputs.job_id,
                                inputs.job_directory,
                                model_name,
                                estimates,
                            ),
                        }
                    )
                except Exception as error:  # Preserve results from other models.
                    error_path = inputs.job_directory / f"{model_name}_error.txt"
                    error_path.write_text(traceback.format_exc(), encoding="utf-8")
                    model_results.append(
                        {
                            "model": model_name,
                            "label": MODEL_DETAILS[model_name]["label"],
                            "short": MODEL_DETAILS[model_name]["short"],
                            "error": str(error),
                            "error_log": self._audio_link(inputs.job_id, inputs.job_directory, error_path),
                            "outputs": [],
                        }
                    )
            report = {
                "job_id": inputs.job_id,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "condition": inputs.condition,
                "input_duration_seconds": round(duration_seconds, 3),
                "input_sample_rate": TARGET_SAMPLE_RATE,
                "references_supplied": reference1 is not None and reference2 is not None,
                "models": model_results,
            }
            (inputs.job_directory / "web_run_report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            report["report_url"] = self._audio_link(
                inputs.job_id, inputs.job_directory, inputs.job_directory / "web_run_report.json"
            )
            return report


def _create_job_id() -> str:
    return f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def _save_uploaded_audio(upload: FileStorage, directory: Path, label: str) -> Path:
    """Save uploaded audio under a controlled filename within its job folder."""
    if not upload or not upload.filename:
        raise ValueError(f"Select a {label} audio file.")
    original_name = secure_filename(upload.filename)
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_SUFFIXES))
        raise ValueError(f"{label} must be one of: {allowed}.")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{label.replace(' ', '_').lower()}{suffix}"
    upload.save(destination)
    if destination.stat().st_size == 0:
        raise ValueError(f"{label} is empty.")
    return destination.resolve()


def _make_inputs() -> UploadedInputs:
    """Validate a form submission and persist its private input files."""
    selected_models = request.form.getlist("models")
    if not selected_models:
        raise ValueError("Choose at least one separation model.")
    unknown_models = set(selected_models) - set(MODEL_DETAILS)
    if unknown_models:
        raise ValueError(f"Unsupported model selection: {', '.join(sorted(unknown_models))}")
    job_id = _create_job_id()
    job_directory = RESULTS_DIRECTORY / job_id
    input_directory = job_directory / "input"
    mixture = _save_uploaded_audio(request.files.get("mixture"), input_directory, "Mixture")
    source1_upload = request.files.get("source1")
    source2_upload = request.files.get("source2")
    if bool(source1_upload and source1_upload.filename) != bool(source2_upload and source2_upload.filename):
        raise ValueError("Upload both Speaker 1 and Speaker 2 references, or leave both blank.")
    reference1 = (
        _save_uploaded_audio(source1_upload, input_directory, "Reference Speaker 1")
        if source1_upload and source1_upload.filename
        else None
    )
    reference2 = (
        _save_uploaded_audio(source2_upload, input_directory, "Reference Speaker 2")
        if source2_upload and source2_upload.filename
        else None
    )
    condition = request.form.get("condition", "clean").strip().lower()
    if condition not in {"clean", "noisy"}:
        raise ValueError("Condition must be clean or noisy.")
    return UploadedInputs(
        job_id=job_id,
        job_directory=job_directory,
        mixture_path=mixture,
        reference1_path=reference1,
        reference2_path=reference2,
        condition=condition,
    )


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB per browser request.
SERVICE = LocalSeparationService()


@app.get("/health")
def health() -> Any:
    return jsonify({"status": "ok", "service": "two-speaker-separation-web"})


@app.route("/", methods=["GET", "POST"])
def home() -> Any:
    result: dict[str, Any] | None = None
    error: str | None = None
    selected_models = request.form.getlist("models") or list(MODEL_DETAILS)
    condition = request.form.get("condition", "clean")
    if request.method == "POST":
        try:
            inputs = _make_inputs()
            result = SERVICE.run(inputs, selected_models)
        except Exception as exception:
            error = str(exception)
    return render_template(
        "index.html",
        models=MODEL_DETAILS,
        selected_models=selected_models,
        selected_condition=condition,
        result=result,
        error=error,
    )


@app.post("/api/evaluate")
def evaluate_api() -> Any:
    """Run a browser FormData submission without replacing the page."""
    try:
        selected_models = request.form.getlist("models")
        inputs = _make_inputs()
        result = SERVICE.run(inputs, selected_models)
        return jsonify(result)
    except Exception as exception:
        return jsonify({"error": str(exception)}), 400


@app.get("/results/<job_id>/<path:filename>")
def serve_result(job_id: str, filename: str) -> Any:
    if Path(job_id).name != job_id or not job_id.startswith("run_"):
        abort(404)
    directory = (RESULTS_DIRECTORY / job_id).resolve()
    if not directory.is_dir():
        abort(404)
    return send_from_directory(directory, filename, as_attachment=False)


@app.errorhandler(413)
def too_large(_error: Any) -> tuple[str, int]:
    return "The uploaded file is larger than the 500 MB local limit.", 413


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Use 127.0.0.1 to keep the app local.")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    print(f"Open http://{arguments.host}:{arguments.port} in your browser.")
    app.run(host=arguments.host, port=arguments.port, debug=False, threaded=False)
