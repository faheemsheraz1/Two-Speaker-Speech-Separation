"""Prepare the official SpeechBrain SepFormer Libri2Mix model on Windows.

Run after installing requirements.txt:

    python setup_sepformer.py

Only files used for inference are downloaded.  Model weights are kept outside
the source repository in the directory expected by comparison_benchmark.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path


PROJECT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_DESTINATION = (
    PROJECT_DIRECTORY
    / "pretrained_models"
    / "SepformerSeparation-51d06fc1f2df5fc9d4df723b87c605df"
)
MODEL_REPOSITORY = "speechbrain/sepformer-libri2mix"
# Pin the public revision used for the 8 kHz Libri2Mix checkpoint.
MODEL_REVISION = "eb43c5bfbb2aa654630adbf849373bcec0a20ed4"
MODEL_FILES = ("hyperparams.yaml", "encoder.ckpt", "decoder.ckpt", "masknet.ckpt")


def prepare_sepformer(destination: Path = DEFAULT_DESTINATION) -> Path:
    """Download missing checkpoint files and prepare a Windows-safe local model."""

    destination = destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    missing = [
        name
        for name in MODEL_FILES
        if not (destination / name).is_file() or (destination / name).stat().st_size == 0
    ]
    if missing:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as error:
            raise RuntimeError(
                "Install the project dependencies first: "
                "python -m pip install -r requirements.txt"
            ) from error
        print(f"Downloading {len(missing)} SepFormer file(s) from {MODEL_REPOSITORY}...")
        snapshot_download(
            repo_id=MODEL_REPOSITORY,
            revision=MODEL_REVISION,
            local_dir=str(destination),
            allow_patterns=missing,
        )

    missing = [
        name
        for name in MODEL_FILES
        if not (destination / name).is_file() or (destination / name).stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError("SepFormer setup did not obtain: " + ", ".join(missing))

    # SpeechBrain 1.0 checks for custom.py even though this model needs no
    # custom code.  On Windows a missing file can trigger a privileged symlink.
    # Never replace a custom module that is already present.
    custom_module = destination / "custom.py"
    if not custom_module.exists():
        custom_module.write_text(
            '"""No custom components are needed for this SepFormer model."""\n',
            encoding="utf-8",
        )
    print(f"SepFormer is ready in {destination}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        default=DEFAULT_DESTINATION,
        help="Model directory (the default is used by the web and benchmark interfaces).",
    )
    args = parser.parse_args()
    prepare_sepformer(args.destination)


if __name__ == "__main__":
    main()
