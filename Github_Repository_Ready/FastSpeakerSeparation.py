"""Desktop interface for separating an imported or microphone-recorded mixture.

The interface supports audio files, laptop/external microphones, waveform
playback and seeking, saving, progress feedback, and light/dark themes. Its
separation engine is a lightweight Conv-TasNet model designed for faster CPU
separation of two speakers.
"""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import perf_counter
from tkinter import Canvas, filedialog, messagebox
from typing import Any

import customtkinter as ctk
import numpy as np
import sounddevice as sd
import torch
import torchaudio


MODEL_SOURCE = "speechbrain/sepformer-whamr16k"
LEGACY_MODEL_SOURCE = "speechbrain/sepformer-libri2mix"
DEFAULT_MODEL_SAMPLE_RATE = 16_000
DEFAULT_RECORDING_SAMPLE_RATE = 16_000
APP_DIRECTORY = Path(__file__).resolve().parent
MOSSFORMER_MODEL_NAME = "MossFormer2_SS_16K"
MOSSFORMER_CACHE_DIRECTORY = APP_DIRECTORY / "checkpoints" / MOSSFORMER_MODEL_NAME
# Decode longer direct passes so a ten-second recording does not become seven
# separate model calls. Six seconds stays safely below MossFormer's roughly
# ten-second positional limit on this CPU-only laptop.
MOSSFORMER_CHUNK_SECONDS = 6.0
MOSSFORMER_FALLBACK_CHUNK_SECONDS = 2.0
MOSSFORMER_CHUNK_OVERLAP_SECONDS = 0.50
MOSSFORMER_SILENCE_THRESHOLD = 1e-5
MOSSFORMER_GAIN_LIMIT = 8.0
SPEAKER_EMBED_MIN_SECONDS = 0.70
SPEAKER_EMBED_MIN_RMS_RATIO = 0.12
SPEAKER_PROFILE_MATCH_MIN = 0.35
SPEAKER_PROFILE_SWAP_MARGIN = 0.08
SPEAKER_PROFILE_UPDATE_WEIGHT = 0.15
SPEAKER_PROFILE_DISTINCT_MAX = 0.78
WAVEFORM_ALIGNMENT_MARGIN = 0.07
WAVEFORM_ALIGNMENT_MAX_LAG_SECONDS = 0.08
FAST_MODEL_NAME = "Conv-TasNet Fast CPU"
FAST_MODEL_SAMPLE_RATE = 8_000
FAST_CHUNK_SECONDS = 20.0
FAST_FALLBACK_CHUNK_SECONDS = 8.0
FAST_CHUNK_OVERLAP_SECONDS = 0.25
FAST_MODEL_CACHE_DIRECTORY = APP_DIRECTORY / "model_cache"
FAST_MODEL_WEIGHT_PATH = (
    FAST_MODEL_CACHE_DIRECTORY / "torchaudio" / "models" / "conv_tasnet_base_libri2mix.pt"
)
NATIVE_8KHZ_SAMPLE_RATE = 8_000
# A hybrid pass uses SepFormer only where two different speaker identities are
# present. Solo speech stays as the original waveform and is routed directly.
OVERLAP_FRAME_SECONDS = 0.032
OVERLAP_HOP_SECONDS = 0.016
MIN_SOURCE_ENERGY_SHARE = 0.08
MIN_SUSTAINED_OVERLAP_SECONDS = 0.35
MIN_OVERLAP_FRAME_RATIO = 0.08
SOLO_REGION_GAP_SECONDS = 0.32
MIN_SOLO_REGION_SECONDS = 0.60
EMBEDDING_WINDOW_SECONDS = 1.60
EMBEDDING_HOP_SECONDS = 0.80
EMBEDDING_BATCH_SIZE = 12
ROUTING_REGION_GAP_SECONDS = 0.12
ROUTING_WINDOW_SECONDS = 0.90
MIN_PROFILE_MATCH_SCORE = 0.28
MIN_PROFILE_MATCH_MARGIN = 0.06
MAX_DIFFERENT_SOURCE_SIMILARITY = 0.65
MIN_SECOND_PROFILE_SECONDS = 1.20
MIN_SECOND_PROFILE_REGIONS = 2
NEW_SPEAKER_MAX_SIMILARITY = 0.70
PROFILE_ASSIGNMENT_MARGIN = 0.04
BOUNDARY_CROSSFADE_SECONDS = 0.035
SPEAKER_ENCODER_SAMPLE_RATE = 16_000
BUNDLED_MODEL_DIRECTORY = (
    Path(__file__).resolve().parent
    / "pretrained_models"
    / "sepformer-whamr16k"
)
BUNDLED_MODEL_FILES = ("hyperparams.yaml", "encoder.ckpt", "masknet.ckpt", "decoder.ckpt")
LEGACY_MODEL_DIRECTORY = (
    Path(__file__).resolve().parent
    / "pretrained_models"
    / "SepformerSeparation-51d06fc1f2df5fc9d4df723b87c605df"
)
SPEAKER_MODEL_DIRECTORY = (
    Path(__file__).resolve().parent
    / "pretrained_models"
    / "spkrec-ecapa-voxceleb"
)
SPEAKER_MODEL_FILES = (
    "hyperparams.yaml",
    "embedding_model.ckpt",
    "mean_var_norm_emb.ckpt",
    "classifier.ckpt",
    "label_encoder.txt",
    "label_encoder.ckpt",
    "custom.py",
)
AUDIO_FILE_TYPES = (
    ("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac"),
    ("WAV files", "*.wav"),
    ("All files", "*.*"),
)

# CustomTkinter resolves each pair as (light mode, dark mode).
# The light palette follows Windows 11: soft gray app chrome, white surfaces,
# subtle borders, and blue only for primary actions.
APP_BACKGROUND = ("#F3F3F3", "#313131")
SIDEBAR_BACKGROUND = ("#F8F8F8", "#595959")
CARD_BACKGROUND = ("#FFFFFF", "#404040")
SURFACE_BORDER = ("#E0E0E0", "#5C5C5C")
CONTROL_BACKGROUND = ("#F6F6F6", "#313131")
CONTROL_HOVER = ("#E5F1FB", "#252424")
CONTROL_BORDER = ("#D1D1D1", "#4B4B4B")
PRIMARY_ACTION_BACKGROUND = ("#0078D4", "#1F6AA5")
PRIMARY_ACTION_HOVER = ("#0067C0", "#144870")
ON_ACCENT_TEXT = ("#FFFFFF", "#FFFFFF")
SELECTED_SEGMENT_BACKGROUND = ("#CFE8FF", "#1F6AA5")
SELECTED_SEGMENT_HOVER = ("#B9DDF7", "#144870")
DANGER_BACKGROUND = ("#C42B1C", "#8A3636")
DANGER_HOVER = ("#A4261A", "#692828")
AUDIO_BUTTON_BACKGROUND = ("#F6F6F6", "#595959")
AUDIO_BUTTON_HOVER = ("#E5F1FB", "#252424")
PRIMARY_TEXT = ("#1B1B1B", "#FFFFFF")
SECONDARY_TEXT = ("#5D5D5D", "#C8C8C8")


class MossFormer2Separator:
    """Adapt ClearVoice MossFormer2 to the application's two-track contract.

    ClearVoice's stock tensor decoder uses short chunks without resolving a
    source permutation between them.  This adapter runs two-second direct
    passes, aligns adjacent chunks from their shared audio, and crossfades the
    result.  It deliberately does not use the old SepFormer/ECAPA hybrid
    routing, because that logic could place both speakers into one output.
    """

    sample_rate = DEFAULT_MODEL_SAMPLE_RATE
    chunk_overlap_seconds = MOSSFORMER_CHUNK_OVERLAP_SECONDS

    def __init__(self) -> None:
        self._engine: Any | None = None
        self._backend: Any | None = None
        self._speaker_encoder: Any | None = None
        self._speaker_encoder_attempted = False
        self._speaker_encoder_error = ""

    @staticmethod
    def cache_is_ready() -> bool:
        """Return whether both files required by ClearVoice are present."""
        marker = MOSSFORMER_CACHE_DIRECTORY / "last_best_checkpoint"
        if not marker.is_file():
            return False
        try:
            checkpoint_name = marker.read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError, UnicodeError):
            return False
        return bool(checkpoint_name) and (
            MOSSFORMER_CACHE_DIRECTORY / checkpoint_name
        ).is_file()

    def separate(
        self,
        audio_path: Path,
    ) -> tuple[torch.Tensor, torch.Tensor, int, dict[str, Any]]:
        """Return aligned full-length Speaker 1 and Speaker 2 waveforms."""
        mixture = self._load_input(audio_path)
        if mixture.numel() == 0:
            raise ValueError("The selected audio contains no samples.")
        mixture = torch.nan_to_num(mixture, nan=0.0, posinf=0.0, neginf=0.0)
        if float(mixture.abs().max().item()) < MOSSFORMER_SILENCE_THRESHOLD:
            silence = torch.zeros_like(mixture)
            return silence, silence.clone(), self.sample_rate, {
                "engine": MOSSFORMER_MODEL_NAME,
                "silent_input": True,
                "chunk_count": 0,
                "reordered_chunks": 0,
                "downloaded_model": False,
                "device": "cpu",
            }

        model_was_cached = self.cache_is_ready()
        backend = self._get_backend()
        speaker_encoder = self._get_speaker_encoder()
        used_fallback_window = False
        try:
            source1, source2, chunk_count, reordered_chunks = self._decode_stably(
                mixture.numpy(),
                backend,
                speaker_encoder,
                MOSSFORMER_CHUNK_SECONDS,
            )
        except (MemoryError, RuntimeError) as error:
            if (
                MOSSFORMER_CHUNK_SECONDS == MOSSFORMER_FALLBACK_CHUNK_SECONDS
                or not self._is_memory_error(error)
            ):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            source1, source2, chunk_count, reordered_chunks = self._decode_stably(
                mixture.numpy(),
                backend,
                speaker_encoder,
                MOSSFORMER_FALLBACK_CHUNK_SECONDS,
            )
            used_fallback_window = True
        separated = np.stack((source1, source2), axis=0)
        peak = float(np.max(np.abs(separated))) if separated.size else 0.0
        if peak > 0.99:
            # Apply one shared gain rather than independently normalizing each
            # speaker, which would make residual leakage sound as loud as speech.
            separated *= np.float32(0.99 / peak)

        return (
            torch.from_numpy(np.ascontiguousarray(separated[0])).float(),
            torch.from_numpy(np.ascontiguousarray(separated[1])).float(),
            self.sample_rate,
            {
                "engine": MOSSFORMER_MODEL_NAME,
                "silent_input": False,
                "chunk_count": chunk_count,
                "reordered_chunks": reordered_chunks,
                "downloaded_model": not model_was_cached,
                "device": str(getattr(backend, "device", "cpu")),
                "identity_tracking_available": speaker_encoder is not None,
                "speaker_encoder_error": self._speaker_encoder_error,
                "used_fallback_window": used_fallback_window,
            },
        )

    def _get_backend(self) -> Any:
        if self._backend is not None:
            return self._backend
        try:
            from clearvoice import ClearVoice
        except ImportError as error:
            raise RuntimeError(
                "MossFormer2 is not installed. Install the ClearVoice runtime "
                "before starting this application."
            ) from error

        # ClearVoice stores this model at a path relative to the process CWD.
        # Keep the download cache beside this program even when it was launched
        # from another directory.
        previous_directory = Path.cwd()
        try:
            os.chdir(APP_DIRECTORY)
            engine = ClearVoice(
                task="speech_separation",
                model_names=[MOSSFORMER_MODEL_NAME],
            )
        finally:
            os.chdir(previous_directory)

        if not getattr(engine, "models", None):
            raise RuntimeError("ClearVoice did not initialise the MossFormer2 model.")
        if not self.cache_is_ready():
            raise RuntimeError(
                "MossFormer2 could not download a complete checkpoint. Check the "
                "internet connection and try again before separating audio."
            )
        backend = engine.models[0]
        # We supply the outer chunks ourselves so that ClearVoice never performs
        # its default two-second segmentation without source-order alignment.
        backend.args.one_time_decode_length = MOSSFORMER_CHUNK_SECONDS
        backend.args.decode_window = MOSSFORMER_CHUNK_SECONDS
        backend.model.eval()
        self._engine = engine
        self._backend = backend
        return backend

    def _get_speaker_encoder(self) -> Any | None:
        """Load the bundled ECAPA model only for chunk-order decisions.

        It never creates audio or routes speech. It only tells us whether a
        newly decoded whole chunk belongs in Speaker 1 or Speaker 2.
        """
        if self._speaker_encoder_attempted:
            return self._speaker_encoder
        self._speaker_encoder_attempted = True
        if not all(
            (SPEAKER_MODEL_DIRECTORY / filename).is_file()
            for filename in SPEAKER_MODEL_FILES
        ):
            self._speaker_encoder_error = "The local speaker-order model is unavailable."
            return None
        try:
            from speechbrain.pretrained import SpeakerRecognition

            model_directory = SPEAKER_MODEL_DIRECTORY.resolve()
            self._speaker_encoder = SpeakerRecognition.from_hparams(
                source=str(model_directory),
                savedir=str(model_directory),
                overrides={"pretrained_path": str(model_directory)},
                run_opts={"device": "cpu"},
            )
        except Exception as error:
            self._speaker_encoder_error = str(error) or error.__class__.__name__
            self._speaker_encoder = None
        return self._speaker_encoder

    @staticmethod
    def _is_memory_error(error: BaseException) -> bool:
        message = str(error).lower()
        return isinstance(error, MemoryError) or any(
            phrase in message
            for phrase in (
                "out of memory",
                "not enough memory",
                "cannot allocate",
                "allocation failed",
            )
        )

    @classmethod
    def _load_input(cls, audio_path: Path) -> torch.Tensor:
        waveform, input_sample_rate = torchaudio.load(str(audio_path))
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if input_sample_rate != cls.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                input_sample_rate,
                cls.sample_rate,
            )
        return waveform.detach().cpu().flatten().float().contiguous()

    def _decode_stably(
        self,
        mixture: np.ndarray,
        backend: Any,
        speaker_encoder: Any | None,
        chunk_seconds: float,
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Decode chunks and keep the two whole tracks attached to a person."""
        total_samples = int(mixture.size)
        chunk_size = max(1, int(self.sample_rate * chunk_seconds))
        overlap_size = min(
            int(self.sample_rate * self.chunk_overlap_seconds),
            max(0, chunk_size - 1),
        )
        hop_size = max(1, chunk_size - overlap_size)
        accumulated = np.zeros((2, total_samples), dtype=np.float32)
        weights = np.zeros(total_samples, dtype=np.float32)
        chunk_count = 0
        reordered_chunks = 0
        profiles: list[torch.Tensor | None] = [None, None]

        for start in range(0, total_samples, hop_size):
            stop = min(total_samples, start + chunk_size)
            length = stop - start
            if length <= 0:
                break
            source1, source2 = self._decode_chunk(
                backend,
                mixture[start:stop],
            )
            source1 = source1[:length]
            source2 = source2[:length]

            occupied = np.flatnonzero(weights[start:stop] > 1e-7)
            reference1: np.ndarray | None = None
            reference2: np.ndarray | None = None
            if occupied.size:
                reference1 = accumulated[0, start:stop][occupied] / weights[start:stop][occupied]
                reference2 = accumulated[1, start:stop][occupied] / weights[start:stop][occupied]
            source1, source2, did_swap, profiles = self._orient_chunk(
                source1,
                source2,
                mixture[start:stop],
                profiles,
                speaker_encoder,
                reference1,
                reference2,
            )
            if did_swap:
                reordered_chunks += 1

            blend = np.ones(length, dtype=np.float32)
            fade_length = min(overlap_size, length)
            if fade_length > 1:
                fade_in = np.linspace(0.0, 1.0, fade_length, dtype=np.float32)
                fade_out = 1.0 - fade_in
                if start > 0:
                    blend[:fade_length] = fade_in
                if stop < total_samples:
                    blend[-fade_length:] = np.minimum(
                        blend[-fade_length:],
                        fade_out,
                    )

            accumulated[0, start:stop] += source1 * blend
            accumulated[1, start:stop] += source2 * blend
            weights[start:stop] += blend
            chunk_count += 1
            if stop >= total_samples:
                break

        safe_weights = np.maximum(weights, np.float32(1e-7))
        return (
            (accumulated[0] / safe_weights).astype(np.float32, copy=False),
            (accumulated[1] / safe_weights).astype(np.float32, copy=False),
            chunk_count,
            reordered_chunks,
        )

    def _decode_chunk(
        self,
        backend: Any,
        chunk: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one raw MossFormer pass without per-source loudness boosting."""
        chunk = np.ascontiguousarray(chunk, dtype=np.float32)
        if chunk.size == 0 or float(np.max(np.abs(chunk))) < MOSSFORMER_SILENCE_THRESHOLD:
            silence = np.zeros(chunk.size, dtype=np.float32)
            return silence, silence.copy()

        model_input = torch.from_numpy(chunk).unsqueeze(0)
        device = getattr(backend, "device", torch.device("cpu"))
        with torch.inference_mode():
            estimates = backend.model(model_input.to(device))

        if not isinstance(estimates, (list, tuple)) or len(estimates) < 2:
            raise RuntimeError(
                "MossFormer2 did not return the expected two speaker tracks."
            )
        source1 = self._fit_array_length(
            estimates[0].detach().cpu().flatten().numpy(),
            chunk.size,
        )
        source2 = self._fit_array_length(
            estimates[1].detach().cpu().flatten().numpy(),
            chunk.size,
        )
        if not np.isfinite(source1).all() or not np.isfinite(source2).all():
            raise RuntimeError("MossFormer2 returned invalid audio samples.")
        return self._joint_gain_match(chunk, source1, source2)

    def _orient_chunk(
        self,
        source1: np.ndarray,
        source2: np.ndarray,
        mixture: np.ndarray,
        profiles: list[torch.Tensor | None],
        speaker_encoder: Any | None,
        reference1: np.ndarray | None,
        reference2: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, bool, list[torch.Tensor | None]]:
        """Choose a whole-chunk permutation; never reconstruct or mix tracks."""
        embedding1, embedding2 = self._embed_speaker_tracks(
            speaker_encoder,
            source1,
            source2,
            mixture,
        )
        profile1, profile2 = profiles
        should_swap = False
        profile_decision = False

        if (
            profile1 is not None
            and profile2 is not None
            and embedding1 is not None
            and embedding2 is not None
        ):
            same_score = (
                self._cosine_score(embedding1, profile1)
                + self._cosine_score(embedding2, profile2)
            )
            swapped_score = (
                self._cosine_score(embedding2, profile1)
                + self._cosine_score(embedding1, profile2)
            )
            if swapped_score > same_score + SPEAKER_PROFILE_SWAP_MARGIN:
                should_swap = True
                profile_decision = True
            elif same_score > swapped_score + SPEAKER_PROFILE_SWAP_MARGIN:
                profile_decision = True
        elif profile1 is not None:
            first_score = (
                self._cosine_score(embedding1, profile1)
                if embedding1 is not None
                else -1.0
            )
            second_score = (
                self._cosine_score(embedding2, profile1)
                if embedding2 is not None
                else -1.0
            )
            if max(first_score, second_score) >= SPEAKER_PROFILE_MATCH_MIN:
                if second_score > first_score + SPEAKER_PROFILE_SWAP_MARGIN:
                    should_swap = True
                    profile_decision = True
                elif first_score > second_score + SPEAKER_PROFILE_SWAP_MARGIN:
                    profile_decision = True
        elif profile2 is not None:
            first_score = (
                self._cosine_score(embedding1, profile2)
                if embedding1 is not None
                else -1.0
            )
            second_score = (
                self._cosine_score(embedding2, profile2)
                if embedding2 is not None
                else -1.0
            )
            if max(first_score, second_score) >= SPEAKER_PROFILE_MATCH_MIN:
                if first_score > second_score + SPEAKER_PROFILE_SWAP_MARGIN:
                    should_swap = True
                    profile_decision = True
                elif second_score > first_score + SPEAKER_PROFILE_SWAP_MARGIN:
                    profile_decision = True

        if not profile_decision and reference1 is not None and reference2 is not None:
            same_score = (
                self._source_similarity(reference1, source1[: reference1.size])
                + self._source_similarity(reference2, source2[: reference2.size])
            )
            swapped_score = (
                self._source_similarity(reference1, source2[: reference1.size])
                + self._source_similarity(reference2, source1[: reference2.size])
            )
            if swapped_score > same_score + WAVEFORM_ALIGNMENT_MARGIN:
                should_swap = True

        if should_swap:
            source1, source2 = source2, source1
            embedding1, embedding2 = embedding2, embedding1
        profiles = self._update_speaker_profiles(
            profiles,
            embedding1,
            embedding2,
        )
        return source1, source2, should_swap, profiles

    def _embed_speaker_tracks(
        self,
        speaker_encoder: Any | None,
        source1: np.ndarray,
        source2: np.ndarray,
        mixture: np.ndarray,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Make ECAPA embeddings only for audible, long-enough source tracks."""
        if speaker_encoder is None:
            return None, None
        minimum_samples = int(self.sample_rate * SPEAKER_EMBED_MIN_SECONDS)
        mixture_rms = max(float(np.sqrt(np.mean(np.square(mixture)))), 1e-6)
        prepared: list[tuple[int, torch.Tensor]] = []
        results: list[torch.Tensor | None] = [None, None]
        for index, source in enumerate((source1, source2)):
            if source.size < minimum_samples:
                continue
            source_rms = float(np.sqrt(np.mean(np.square(source))))
            if source_rms < mixture_rms * SPEAKER_EMBED_MIN_RMS_RATIO:
                continue
            samples = torch.from_numpy(np.ascontiguousarray(source)).float()
            samples = samples - samples.mean()
            peak = float(samples.abs().max().item())
            if peak <= MOSSFORMER_SILENCE_THRESHOLD:
                continue
            samples = samples / peak
            if self.sample_rate != SPEAKER_ENCODER_SAMPLE_RATE:
                samples = torchaudio.functional.resample(
                    samples.unsqueeze(0),
                    self.sample_rate,
                    SPEAKER_ENCODER_SAMPLE_RATE,
                ).squeeze(0)
            prepared.append((index, samples))
        if not prepared:
            return None, None

        indices, waveforms = zip(*prepared)
        padded = torch.nn.utils.rnn.pad_sequence(waveforms, batch_first=True)
        maximum_length = max(waveform.numel() for waveform in waveforms)
        lengths = torch.tensor(
            [waveform.numel() / maximum_length for waveform in waveforms],
            dtype=torch.float32,
        )
        try:
            with torch.inference_mode():
                encoded = speaker_encoder.encode_batch(
                    padded,
                    wav_lens=lengths,
                    normalize=True,
                )
        except Exception:
            return None, None
        for index, embedding in zip(indices, encoded):
            embedding = embedding.detach().cpu().flatten().float()
            if embedding.numel() and torch.isfinite(embedding).all():
                results[index] = torch.nn.functional.normalize(embedding, dim=0)
        return results[0], results[1]

    @classmethod
    def _update_speaker_profiles(
        cls,
        profiles: list[torch.Tensor | None],
        embedding1: torch.Tensor | None,
        embedding2: torch.Tensor | None,
    ) -> list[torch.Tensor | None]:
        profile1, profile2 = profiles
        if embedding1 is not None:
            profile1 = cls._blend_speaker_profile(profile1, embedding1)
        if embedding2 is not None:
            if profile2 is None:
                if (
                    profile1 is None
                    or cls._cosine_score(embedding2, profile1)
                    <= SPEAKER_PROFILE_DISTINCT_MAX
                ):
                    profile2 = embedding2
            else:
                profile2 = cls._blend_speaker_profile(profile2, embedding2)
        return [profile1, profile2]

    @classmethod
    def _blend_speaker_profile(
        cls,
        profile: torch.Tensor | None,
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        if profile is None:
            return embedding
        if cls._cosine_score(profile, embedding) < SPEAKER_PROFILE_MATCH_MIN:
            return profile
        return torch.nn.functional.normalize(
            (1.0 - SPEAKER_PROFILE_UPDATE_WEIGHT) * profile
            + SPEAKER_PROFILE_UPDATE_WEIGHT * embedding,
            dim=0,
        )

    @staticmethod
    def _cosine_score(first: torch.Tensor, second: torch.Tensor) -> float:
        return float(torch.nn.functional.cosine_similarity(first, second, dim=0).item())

    @staticmethod
    def _fit_array_length(samples: np.ndarray, length: int) -> np.ndarray:
        values = np.asarray(samples, dtype=np.float32).reshape(-1)
        if values.size >= length:
            return np.ascontiguousarray(values[:length])
        return np.pad(values, (0, length - values.size)).astype(np.float32, copy=False)

    @staticmethod
    def _joint_gain_match(
        mixture: np.ndarray,
        source1: np.ndarray,
        source2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Jointly match both raw sources to the mixture without cross-mixing."""
        matrix = np.column_stack((source1, source2)).astype(np.float64, copy=False)
        target = mixture.astype(np.float64, copy=False)
        try:
            gains, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        except np.linalg.LinAlgError:
            return source1, source2
        if rank < 2 or not np.isfinite(gains).all():
            return source1, source2
        gains = np.clip(gains, 0.0, MOSSFORMER_GAIN_LIMIT).astype(np.float32)
        return source1 * gains[0], source2 * gains[1]

    def _source_similarity(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        """Compare a shared region while allowing a small model-output delay."""
        length = min(reference.size, candidate.size)
        if length < 64:
            return 0.0
        reference = reference[:length].astype(np.float64, copy=False)
        candidate = candidate[:length].astype(np.float64, copy=False)
        reference = reference - reference.mean()
        candidate = candidate - candidate.mean()
        max_lag = min(
            int(self.sample_rate * WAVEFORM_ALIGNMENT_MAX_LAG_SECONDS),
            max(0, length // 3),
        )
        lag_step = max(1, max_lag // 12)
        best_score = 0.0
        for lag in range(-max_lag, max_lag + 1, lag_step):
            if lag < 0:
                first = reference[-lag:]
                second = candidate[: length + lag]
            elif lag > 0:
                first = reference[: length - lag]
                second = candidate[lag:]
            else:
                first = reference
                second = candidate
            denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
            if denominator > 1e-8:
                best_score = max(best_score, abs(float(np.dot(first, second)) / denominator))
        return best_score


class FastConvTasNetSeparator(MossFormer2Separator):
    """CPU-focused two-speaker separator using TorchAudio's Conv-TasNet.

    It reuses the proven profile-only ordering and waveform features from the
    quality application. The only change is the much smaller 8 kHz separation
    model, which is suitable when processing time matters more than resilience
    to strong room noise or echo.
    """

    sample_rate = FAST_MODEL_SAMPLE_RATE
    chunk_overlap_seconds = FAST_CHUNK_OVERLAP_SECONDS

    def __init__(self) -> None:
        super().__init__()
        self._fast_model: Any | None = None
        self._fast_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def cache_is_ready() -> bool:
        return FAST_MODEL_WEIGHT_PATH.is_file()

    def separate(
        self,
        audio_path: Path,
    ) -> tuple[torch.Tensor, torch.Tensor, int, dict[str, Any]]:
        """Return fast, aligned, two-speaker tracks at 8 kHz."""
        mixture = self._load_input(audio_path)
        if mixture.numel() == 0:
            raise ValueError("The selected audio contains no samples.")
        mixture = torch.nan_to_num(mixture, nan=0.0, posinf=0.0, neginf=0.0)
        if float(mixture.abs().max().item()) < MOSSFORMER_SILENCE_THRESHOLD:
            silence = torch.zeros_like(mixture)
            return silence, silence.clone(), self.sample_rate, {
                "engine": FAST_MODEL_NAME,
                "silent_input": True,
                "chunk_count": 0,
                "reordered_chunks": 0,
                "downloaded_model": False,
                "device": str(self._fast_device),
                "identity_tracking_available": False,
                "used_fallback_window": False,
            }

        model_was_cached = self.cache_is_ready()
        model = self._get_fast_model()
        speaker_encoder = self._get_speaker_encoder()
        used_fallback_window = False
        try:
            source1, source2, chunk_count, reordered_chunks = self._decode_stably(
                mixture.numpy(),
                model,
                speaker_encoder,
                FAST_CHUNK_SECONDS,
            )
        except (MemoryError, RuntimeError) as error:
            if (
                FAST_CHUNK_SECONDS == FAST_FALLBACK_CHUNK_SECONDS
                or not self._is_memory_error(error)
            ):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            source1, source2, chunk_count, reordered_chunks = self._decode_stably(
                mixture.numpy(),
                model,
                speaker_encoder,
                FAST_FALLBACK_CHUNK_SECONDS,
            )
            used_fallback_window = True

        separated = np.stack((source1, source2), axis=0)
        peak = float(np.max(np.abs(separated))) if separated.size else 0.0
        if peak > 0.99:
            separated *= np.float32(0.99 / peak)
        return (
            torch.from_numpy(np.ascontiguousarray(separated[0])).float(),
            torch.from_numpy(np.ascontiguousarray(separated[1])).float(),
            self.sample_rate,
            {
                "engine": FAST_MODEL_NAME,
                "silent_input": False,
                "chunk_count": chunk_count,
                "reordered_chunks": reordered_chunks,
                "downloaded_model": not model_was_cached,
                "device": str(self._fast_device),
                "identity_tracking_available": speaker_encoder is not None,
                "speaker_encoder_error": self._speaker_encoder_error,
                "used_fallback_window": used_fallback_window,
            },
        )

    def _get_fast_model(self) -> Any:
        if self._fast_model is not None:
            return self._fast_model
        try:
            bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
        except AttributeError as error:
            raise RuntimeError(
                "This TorchAudio installation does not include the fast Conv-TasNet model."
            ) from error

        # TorchAudio uses Torch Hub for its official weights. Keep that cache in
        # this project instead of the user's global profile directory.
        FAST_MODEL_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(FAST_MODEL_CACHE_DIRECTORY))
        try:
            model = bundle.get_model()
        except Exception as error:
            raise RuntimeError(
                "The Fast Conv-TasNet model could not be downloaded. Check the "
                "internet connection and try again."
            ) from error
        self._fast_model = model.to(self._fast_device).eval()
        return self._fast_model

    def _decode_chunk(
        self,
        model: Any,
        chunk: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one native 8 kHz Conv-TasNet pass."""
        chunk = np.ascontiguousarray(chunk, dtype=np.float32)
        if chunk.size == 0 or float(np.max(np.abs(chunk))) < MOSSFORMER_SILENCE_THRESHOLD:
            silence = np.zeros(chunk.size, dtype=np.float32)
            return silence, silence.copy()

        model_input = torch.from_numpy(chunk).view(1, 1, -1).to(self._fast_device)
        with torch.inference_mode():
            estimates = model(model_input)
        if not isinstance(estimates, torch.Tensor) or estimates.ndim != 3:
            raise RuntimeError("Fast Conv-TasNet did not return two speaker tracks.")
        if estimates.shape[0] != 1 or estimates.shape[1] < 2:
            raise RuntimeError("Fast Conv-TasNet did not return two speaker tracks.")
        source1 = self._fit_array_length(
            estimates[0, 0].detach().cpu().numpy(),
            chunk.size,
        )
        source2 = self._fit_array_length(
            estimates[0, 1].detach().cpu().numpy(),
            chunk.size,
        )
        if not np.isfinite(source1).all() or not np.isfinite(source2).all():
            raise RuntimeError("Fast Conv-TasNet returned invalid audio samples.")
        return self._joint_gain_match(chunk, source1, source2)

    @staticmethod
    def _joint_gain_match(
        mixture: np.ndarray,
        source1: np.ndarray,
        source2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Scale both Conv-TasNet sources together while preserving phase.

        This model may return a waveform with inverted phase. A negative gain
        is valid audio, not a failure; clipping it to zero would make the saved
        speaker track silent.
        """
        matrix = np.column_stack((source1, source2)).astype(np.float64, copy=False)
        target = mixture.astype(np.float64, copy=False)
        try:
            gains, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        except np.linalg.LinAlgError:
            return source1, source2
        if rank < 2 or not np.isfinite(gains).all():
            return source1, source2
        gains = np.clip(
            gains,
            -MOSSFORMER_GAIN_LIMIT,
            MOSSFORMER_GAIN_LIMIT,
        ).astype(np.float32)
        return source1 * gains[0], source2 * gains[1]


class SpeechSeparationApp:
    """Own the GUI plus file, microphone, playback, and model state."""

    def __init__(self, root: ctk.CTk) -> None:
        self.root = root
        self.root.title("Fast CPU Speaker Separation")
        self.root.geometry("1120x780")
        self.root.minsize(900, 650)

        self.source_path: Path | None = None
        self.source_kind: str | None = None
        self.separator: FastConvTasNetSeparator | None = None
        self.separated_sources: tuple[Any, Any] | None = None
        self.separated_sample_rate = DEFAULT_MODEL_SAMPLE_RATE
        self.is_processing = False

        self.is_recording = False
        self.recording_stream: sd.InputStream | None = None
        self._recording_chunks: list[np.ndarray] = []
        self._recording_lock = Lock()
        self._recording_sample_rate: int | None = None
        self._recording_warnings: list[str] = []
        self._recording_directory: TemporaryDirectory[str] | None = None
        self._microphone_devices: dict[str, int | None] = {}

        self._live_waveform_timer_id: str | None = None
        self._live_recording_started_at: float | None = None
        self._playback_stream: sd.OutputStream | None = None
        self._playback_lock = Lock()
        self._playback_audio: np.ndarray | None = None
        self._playback_frame = 0
        self._playback_total_frames = 0
        self._playback_sample_rate = 0
        self._playback_timer_id: str | None = None
        self._seekable_audio: np.ndarray | None = None
        self._seekable_sample_rate = 0
        self._seekable_title = ""

        self._activity_progress_timer_id: str | None = None
        self._activity_progress_value = 0.0
        self._activity_progress_direction = 1.0

        self._displayed_samples = np.empty(0, dtype=np.float32)
        self._displayed_sample_rate = DEFAULT_MODEL_SAMPLE_RATE
        self._displayed_title = "Waveform"
        self._waveform_empty_message = "Select a track and press Play to view its waveform."
        self._waveform_is_live = False
        self._waveform_cursor_seconds = 0.0
        self._live_elapsed_seconds = 0.0
        self._waveform_plot_bounds = (0.0, 0.0, 0.0, 0.0)
        self._waveform_cursor_item: int | None = None
        self._waveform_time_item: int | None = None

        self.input_mode_var = ctk.StringVar(value="file")
        self.appearance_mode_var = ctk.StringVar(value="Dark")
        self.microphone_device_var = ctk.StringVar(value="Loading microphones...")
        self.selected_input_var = ctk.StringVar(value="No audio file selected")
        self.status_var = ctk.StringVar(
            value="Choose an audio file or microphone input to begin."
        )

        self._build_home_screen()
        self._build_workspace()
        self.show_home()

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda _event: self.close())

    def _build_home_screen(self) -> None:
        self.home_frame = ctk.CTkFrame(self.root, fg_color=APP_BACKGROUND, corner_radius=0)

        ctk.CTkLabel(
            self.home_frame,
            text="Speech Separation",
            font=ctk.CTkFont(family="Times", size=48, weight="bold"),
            text_color=PRIMARY_TEXT,
        ).pack(pady=(155, 12))
        ctk.CTkLabel(
            self.home_frame,
            text="Fast CPU AI separation for two-speaker recordings",
            font=ctk.CTkFont(size=20),
            text_color=PRIMARY_TEXT,
        ).pack(pady=(0, 42))
        ctk.CTkButton(
            self.home_frame,
            text="Get started",
            command=self.show_workspace,
            fg_color=PRIMARY_ACTION_BACKGROUND,
            hover_color=PRIMARY_ACTION_HOVER,
            text_color=ON_ACCENT_TEXT,
            width=210,
            height=42,
        ).pack()

    def _build_workspace(self) -> None:
        self.workspace_frame = ctk.CTkFrame(self.root, fg_color=APP_BACKGROUND, corner_radius=0)

        sidebar = ctk.CTkFrame(
            self.workspace_frame,
            fg_color=SIDEBAR_BACKGROUND,
            corner_radius=12,
            border_width=1,
            border_color=SURFACE_BORDER,
            width=230,
        )
        sidebar.pack(side="left", fill="y", padx=(8, 0), pady=8)
        sidebar.pack_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="Controls",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(pady=(30, 18))

        ctk.CTkLabel(
            sidebar,
            text="Input source",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=24, pady=(0, 4))

        self.file_mode_button = ctk.CTkRadioButton(
            sidebar,
            text="Audio file",
            variable=self.input_mode_var,
            value="file",
            command=self.change_input_mode,
            fg_color=PRIMARY_ACTION_BACKGROUND,
            hover_color=PRIMARY_ACTION_HOVER,
            border_color=CONTROL_BORDER,
            text_color=PRIMARY_TEXT,
        )
        self.file_mode_button.pack(anchor="w", padx=24, pady=4)

        self.microphone_mode_button = ctk.CTkRadioButton(
            sidebar,
            text="Microphone",
            variable=self.input_mode_var,
            value="microphone",
            command=self.change_input_mode,
            fg_color=PRIMARY_ACTION_BACKGROUND,
            hover_color=PRIMARY_ACTION_HOVER,
            border_color=CONTROL_BORDER,
            text_color=PRIMARY_TEXT,
        )
        self.microphone_mode_button.pack(anchor="w", padx=24, pady=(4, 12))

        ctk.CTkLabel(
            sidebar,
            text="Microphone device",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=24, pady=(0, 4))

        self.microphone_device_menu = ctk.CTkOptionMenu(
            sidebar,
            variable=self.microphone_device_var,
            values=["Loading microphones..."],
            dynamic_resizing=False,
            width=182,
            fg_color=CONTROL_BACKGROUND,
            button_color=CONTROL_BACKGROUND,
            button_hover_color=CONTROL_HOVER,
            text_color=PRIMARY_TEXT,
            dropdown_fg_color=CARD_BACKGROUND,
            dropdown_hover_color=CONTROL_HOVER,
            dropdown_text_color=PRIMARY_TEXT,
        )
        self.microphone_device_menu.pack(fill="x", padx=24, pady=(0, 6))

        self.refresh_microphones_button = ctk.CTkButton(
            sidebar,
            text="Refresh Microphones",
            command=self.refresh_microphones,
            fg_color=CONTROL_BACKGROUND,
            hover_color=CONTROL_HOVER,
            border_width=1,
            border_color=CONTROL_BORDER,
            text_color=PRIMARY_TEXT,
            height=30,
        )
        self.refresh_microphones_button.pack(fill="x", padx=24, pady=(0, 8))

        self.import_button = ctk.CTkButton(
            sidebar,
            text="Import Audio",
            command=self.select_audio,
            fg_color=PRIMARY_ACTION_BACKGROUND,
            hover_color=PRIMARY_ACTION_HOVER,
            text_color=ON_ACCENT_TEXT,
        )
        self.import_button.pack(fill="x", padx=24, pady=8)

        self.start_recording_button = ctk.CTkButton(
            sidebar,
            text="Start Recording",
            command=self.start_recording,
            fg_color=PRIMARY_ACTION_BACKGROUND,
            hover_color=PRIMARY_ACTION_HOVER,
            text_color=ON_ACCENT_TEXT,
        )
        self.start_recording_button.pack(fill="x", padx=24, pady=8)

        self.stop_recording_button = ctk.CTkButton(
            sidebar,
            text="Stop Recording",
            command=self.stop_recording,
            fg_color=DANGER_BACKGROUND,
            hover_color=DANGER_HOVER,
            text_color=ON_ACCENT_TEXT,
        )
        self.stop_recording_button.pack(fill="x", padx=24, pady=8)

        self.separate_button = ctk.CTkButton(
            sidebar,
            text="Separate Audio",
            command=self.separate_audio,
            fg_color=PRIMARY_ACTION_BACKGROUND,
            hover_color=PRIMARY_ACTION_HOVER,
            text_color=ON_ACCENT_TEXT,
        )
        self.separate_button.pack(fill="x", padx=24, pady=8)

        ctk.CTkButton(
            sidebar,
            text="Stop Playback",
            command=self.stop_playback,
            fg_color=CONTROL_BACKGROUND,
            hover_color=CONTROL_HOVER,
            border_width=1,
            border_color=CONTROL_BORDER,
            text_color=PRIMARY_TEXT,
        ).pack(fill="x", padx=24, pady=8)

        self.back_button = ctk.CTkButton(
            sidebar,
            text="Go Back",
            command=self.show_home,
            fg_color=CONTROL_BACKGROUND,
            hover_color=CONTROL_HOVER,
            border_width=1,
            border_color=CONTROL_BORDER,
            text_color=PRIMARY_TEXT,
        )
        self.back_button.pack(side="bottom", fill="x", padx=24, pady=32)

        theme_controls = ctk.CTkFrame(sidebar, fg_color="transparent")
        theme_controls.pack(side="bottom", fill="x", padx=24, pady=(0, 8))
        ctk.CTkLabel(
            theme_controls,
            text="Theme",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", pady=(0, 4))
        self.theme_selector = ctk.CTkSegmentedButton(
            theme_controls,
            values=["Dark", "Light"],
            variable=self.appearance_mode_var,
            command=self.set_appearance_mode,
            selected_color=SELECTED_SEGMENT_BACKGROUND,
            selected_hover_color=SELECTED_SEGMENT_HOVER,
            unselected_color=CONTROL_BACKGROUND,
            unselected_hover_color=CONTROL_HOVER,
            text_color=PRIMARY_TEXT,
        )
        self.theme_selector.pack(fill="x")

        content = ctk.CTkFrame(self.workspace_frame, fg_color="transparent")
        content.pack(side="left", fill="both", expand=True, padx=42, pady=(30, 28))

        ctk.CTkLabel(
            content,
            text="Separate a two-speaker recording",
            font=ctk.CTkFont(size=30, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            content,
            text="Select an audio file or record from your microphone.",
            font=ctk.CTkFont(size=15),
            text_color=SECONDARY_TEXT,
        ).pack(anchor="w", pady=(6, 28))

        input_card = ctk.CTkFrame(
            content,
            fg_color=CARD_BACKGROUND,
            corner_radius=10,
            border_width=1,
            border_color=SURFACE_BORDER,
        )
        input_card.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(
            input_card,
            text="Selected input",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(14, 2))
        ctk.CTkLabel(
            input_card,
            textvariable=self.selected_input_var,
            anchor="w",
            justify="left",
            wraplength=650,
            text_color=SECONDARY_TEXT,
        ).pack(fill="x", padx=18, pady=(0, 14))

        self.status_label = ctk.CTkLabel(
            content,
            textvariable=self.status_var,
            anchor="w",
            justify="left",
            wraplength=650,
            text_color=SECONDARY_TEXT,
        )
        self.status_label.pack(fill="x", pady=(0, 8))

        self.activity_progress_bar = ctk.CTkProgressBar(
            content,
            height=8,
            fg_color=("#E5E5E5", "#303030"),
            progress_color=PRIMARY_ACTION_BACKGROUND,
        )
        self.activity_progress_bar.pack(fill="x", pady=(0, 16))
        self.activity_progress_bar.set(0)

        controls = ctk.CTkFrame(content, fg_color="transparent")
        controls.pack(fill="x")
        controls.grid_columnconfigure((0, 1), weight=1)

        self.play_original_button = self._create_audio_button(
            controls, "Play Original", self.play_original, 0, 0
        )
        self.save_original_button = self._create_audio_button(
            controls, "Save Original", self.save_original, 0, 1
        )
        self.play_speaker1_button = self._create_audio_button(
            controls, "Play Speaker 1", lambda: self.play_separated(0), 1, 0
        )
        self.save_speaker1_button = self._create_audio_button(
            controls, "Save Speaker 1", lambda: self.save_separated(0), 1, 1
        )
        self.play_speaker2_button = self._create_audio_button(
            controls, "Play Speaker 2", lambda: self.play_separated(1), 2, 0
        )
        self.save_speaker2_button = self._create_audio_button(
            controls, "Save Speaker 2", lambda: self.save_separated(1), 2, 1
        )

        waveform_card = ctk.CTkFrame(
            content,
            fg_color=CARD_BACKGROUND,
            corner_radius=10,
            border_width=1,
            border_color=SURFACE_BORDER,
        )
        waveform_card.pack(fill="both", expand=True, pady=(18, 0))
        ctk.CTkLabel(
            waveform_card,
            text="Waveform",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(12, 2))
        self.waveform_canvas = Canvas(
            waveform_card,
            height=225,
            background=self._waveform_palette()["background"],
            highlightthickness=0,
            borderwidth=0,
        )
        self.waveform_canvas.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.waveform_canvas.bind("<Configure>", self._on_waveform_canvas_resize)
        self.waveform_canvas.bind("<Button-1>", self._seek_from_waveform)

        self.refresh_microphones(show_status=False)
        self._update_control_states()
        self._show_waveform_message("Select a track and press Play to view its waveform.")

    @staticmethod
    def _create_audio_button(
        parent: ctk.CTkFrame,
        text: str,
        command: Any,
        row: int,
        column: int,
    ) -> ctk.CTkButton:
        button = ctk.CTkButton(
            parent,
            text=text,
            command=command,
            fg_color=AUDIO_BUTTON_BACKGROUND,
            hover_color=AUDIO_BUTTON_HOVER,
            border_width=1,
            border_color=CONTROL_BORDER,
            text_color=PRIMARY_TEXT,
            height=42,
        )
        padding = (0, 12) if column == 0 else (12, 0)
        button.grid(row=row, column=column, sticky="ew", padx=padding, pady=8)
        return button

    def _waveform_palette(self) -> dict[str, str]:
        if self.appearance_mode_var.get() == "Light":
            return {
                "background": "#FFFFFF",
                "text": "#1B1B1B",
                "muted_text": "#605E5C",
                "grid": "#E1DFDD",
                "wave": "#0078D4",
                "cursor": "#005A9E",
                "time": "#005A9E",
            }
        return {
            "background": "#1d1d1d",
            "text": "#f2f2f2",
            "muted_text": "#a8a8a8",
            "grid": "#4b4b4b",
            "wave": "#54c6e9",
            "cursor": "#ffbd59",
            "time": "#ffcf82",
        }

    def set_appearance_mode(self, mode: str) -> None:
        """Switch the CustomTkinter controls and native waveform canvas together."""
        normalized_mode = "Light" if mode.lower() == "light" else "Dark"
        self.appearance_mode_var.set(normalized_mode)
        ctk.set_appearance_mode(normalized_mode.lower())
        self.waveform_canvas.configure(background=self._waveform_palette()["background"])
        self._draw_current_waveform()

    def _start_activity_progress(self) -> None:
        """Animate an activity bar when the duration of work is unknown."""
        self._stop_activity_progress(reset=False)
        self._activity_progress_value = 0.1
        self._activity_progress_direction = 1.0
        self.activity_progress_bar.set(self._activity_progress_value)
        self._animate_activity_progress()

    def _animate_activity_progress(self) -> None:
        if not (self.is_recording or self.is_processing):
            self._stop_activity_progress()
            return

        self._activity_progress_value += 0.025 * self._activity_progress_direction
        if self._activity_progress_value >= 0.9:
            self._activity_progress_value = 0.9
            self._activity_progress_direction = -1.0
        elif self._activity_progress_value <= 0.1:
            self._activity_progress_value = 0.1
            self._activity_progress_direction = 1.0
        self.activity_progress_bar.set(self._activity_progress_value)
        try:
            self._activity_progress_timer_id = self.root.after(45, self._animate_activity_progress)
        except Exception:
            self._activity_progress_timer_id = None

    def _stop_activity_progress(self, reset: bool = True) -> None:
        if self._activity_progress_timer_id is not None:
            try:
                self.root.after_cancel(self._activity_progress_timer_id)
            except Exception:
                pass
        self._activity_progress_timer_id = None
        if reset:
            self._activity_progress_value = 0.0
            self.activity_progress_bar.set(0)

    def _on_waveform_canvas_resize(self, _event: Any) -> None:
        self._draw_current_waveform()

    @staticmethod
    def _to_mono_samples(waveform: Any) -> np.ndarray:
        """Convert a tensor/array into a one-dimensional waveform for drawing."""
        if hasattr(waveform, "detach"):
            samples = waveform.detach().cpu().numpy()
        else:
            samples = np.asarray(waveform)

        if samples.ndim == 0:
            return np.empty(0, dtype=np.float32)
        if samples.ndim == 1:
            mono = samples
        elif samples.ndim == 2:
            # Torchaudio gives [channels, frames]; sounddevice gives [frames, channels].
            mono = samples.mean(axis=0) if samples.shape[0] <= samples.shape[1] else samples.mean(axis=1)
        else:
            mono = samples.reshape(-1)
        return np.ascontiguousarray(mono, dtype=np.float32)

    def _show_waveform_message(self, message: str) -> None:
        self._displayed_samples = np.empty(0, dtype=np.float32)
        self._waveform_empty_message = message
        self._waveform_cursor_item = None
        self._waveform_time_item = None
        self._draw_current_waveform()

    def _set_waveform_display(
        self,
        waveform: Any,
        sample_rate: int,
        title: str,
        cursor_seconds: float = 0.0,
        live: bool = False,
        live_elapsed_seconds: float = 0.0,
    ) -> None:
        samples = self._to_mono_samples(waveform)
        if samples.size == 0:
            self._show_waveform_message("No waveform data is available.")
            return

        self._displayed_samples = samples
        self._displayed_sample_rate = max(int(sample_rate), 1)
        self._displayed_title = title
        self._waveform_is_live = live
        self._waveform_cursor_seconds = cursor_seconds
        self._live_elapsed_seconds = live_elapsed_seconds
        self._draw_current_waveform()

    def _draw_current_waveform(self) -> None:
        canvas = self.waveform_canvas
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        if width < 80 or height < 80:
            return

        canvas.delete("all")
        palette = self._waveform_palette()
        samples = self._displayed_samples
        if samples.size == 0:
            canvas.create_text(
                width / 2,
                height / 2,
                text=self._waveform_empty_message,
                fill=palette["muted_text"],
                font=("Segoe UI", 11),
            )
            return

        plot_left, plot_right = 52.0, float(width - 14)
        plot_top, plot_bottom = 34.0, float(height - 30)
        plot_height = max(plot_bottom - plot_top, 1.0)
        duration = samples.size / self._displayed_sample_rate
        baseline = (plot_top + plot_bottom) / 2
        self._waveform_plot_bounds = (plot_left, plot_right, plot_top, plot_bottom)

        canvas.create_text(
            plot_left,
            14,
            anchor="w",
            text=self._displayed_title,
            fill=palette["text"],
            font=("Segoe UI", 10, "bold"),
        )
        canvas.create_line(plot_left, baseline, plot_right, baseline, fill=palette["grid"])

        for tick in range(5):
            fraction = tick / 4
            x = plot_left + (plot_right - plot_left) * fraction
            canvas.create_line(x, plot_bottom, x, plot_bottom + 4, fill=palette["muted_text"])
            canvas.create_text(
                x,
                plot_bottom + 14,
                text=f"{duration * fraction:.1f}s",
                fill=palette["muted_text"],
                font=("Segoe UI", 8),
            )

        point_count = max(2, min(int(plot_right - plot_left), 900))
        sample_indices = np.linspace(0, samples.size - 1, point_count, dtype=np.int64)
        display_values = samples[sample_indices]
        peak = max(float(np.max(np.abs(samples))), 1e-7)
        x_values = np.linspace(plot_left, plot_right, point_count)
        y_values = baseline - (display_values / peak) * (plot_height * 0.42)
        coordinates = np.column_stack((x_values, y_values)).ravel().tolist()
        canvas.create_line(*coordinates, fill=palette["wave"], width=1.4)

        self._waveform_cursor_item = canvas.create_line(
            plot_left,
            plot_top,
            plot_left,
            plot_bottom,
            fill=palette["cursor"],
            width=2,
        )
        self._waveform_time_item = canvas.create_text(
            plot_right,
            14,
            anchor="e",
            fill=palette["time"],
            font=("Segoe UI", 10, "bold"),
        )
        self._move_waveform_cursor(self._waveform_cursor_seconds)

    @staticmethod
    def _format_waveform_time(seconds: float) -> str:
        seconds = max(seconds, 0.0)
        minutes, remainder = divmod(seconds, 60)
        return f"{int(minutes):02d}:{remainder:05.2f}"

    def _move_waveform_cursor(self, cursor_seconds: float) -> None:
        if self._waveform_cursor_item is None or self._waveform_time_item is None:
            return

        duration = self._displayed_samples.size / self._displayed_sample_rate
        cursor_seconds = min(max(cursor_seconds, 0.0), duration)
        self._waveform_cursor_seconds = cursor_seconds
        left, right, top, bottom = self._waveform_plot_bounds
        progress = cursor_seconds / duration if duration else 0.0
        x = left + (right - left) * progress
        self.waveform_canvas.coords(self._waveform_cursor_item, x, top, x, bottom)
        if self._waveform_is_live:
            time_text = f"Recording {self._format_waveform_time(self._live_elapsed_seconds)}"
        else:
            time_text = (
                f"{self._format_waveform_time(cursor_seconds)} / "
                f"{self._format_waveform_time(duration)}"
            )
        self.waveform_canvas.itemconfigure(self._waveform_time_item, text=time_text)

    def _start_live_waveform_updates(self) -> None:
        self._cancel_live_waveform_updates()
        self._live_recording_started_at = perf_counter()
        self._update_live_waveform()

    def _update_live_waveform(self) -> None:
        if not self.is_recording:
            self._live_waveform_timer_id = None
            return

        samples, sample_rate = self._recent_recording_samples()
        elapsed = (
            perf_counter() - self._live_recording_started_at
            if self._live_recording_started_at is not None
            else 0.0
        )
        if samples.size:
            self._set_waveform_display(
                samples,
                sample_rate,
                "Microphone recording (live - latest 8 seconds)",
                cursor_seconds=samples.size / sample_rate,
                live=True,
                live_elapsed_seconds=elapsed,
            )
        else:
            self._show_waveform_message("Listening to the microphone...")

        try:
            self._live_waveform_timer_id = self.root.after(80, self._update_live_waveform)
        except Exception:
            self._live_waveform_timer_id = None

    def _recent_recording_samples(self, seconds: float = 8.0) -> tuple[np.ndarray, int]:
        sample_rate = self._recording_sample_rate or DEFAULT_RECORDING_SAMPLE_RATE
        remaining_frames = int(sample_rate * seconds)
        recent_chunks: list[np.ndarray] = []
        with self._recording_lock:
            for chunk in reversed(self._recording_chunks):
                if remaining_frames <= 0:
                    break
                if chunk.shape[0] > remaining_frames:
                    recent_chunks.append(chunk[-remaining_frames:].copy())
                    break
                recent_chunks.append(chunk.copy())
                remaining_frames -= chunk.shape[0]

        if not recent_chunks:
            return np.empty(0, dtype=np.float32), sample_rate
        frames = np.concatenate(list(reversed(recent_chunks)), axis=0)
        return self._to_mono_samples(frames), sample_rate

    def _cancel_live_waveform_updates(self) -> None:
        if self._live_waveform_timer_id is not None:
            try:
                self.root.after_cancel(self._live_waveform_timer_id)
            except Exception:
                pass
        self._live_waveform_timer_id = None
        self._live_recording_started_at = None

    @staticmethod
    def _to_playback_audio(waveform: Any) -> np.ndarray:
        if hasattr(waveform, "detach"):
            audio = waveform.detach().cpu().numpy()
        else:
            audio = np.asarray(waveform)

        if audio.ndim == 1:
            audio = audio[:, np.newaxis]
        elif audio.ndim == 2 and audio.shape[0] <= audio.shape[1]:
            audio = audio.transpose(1, 0)
        elif audio.ndim != 2:
            raise ValueError("Audio must have one or two dimensions.")
        if audio.shape[0] == 0:
            raise ValueError("Audio has no samples to play.")
        return np.ascontiguousarray(np.nan_to_num(audio, copy=False), dtype=np.float32)

    def _play_waveform(self, waveform: Any, sample_rate: int, title: str) -> None:
        audio = self._to_playback_audio(waveform)
        self._seekable_audio = audio
        self._seekable_sample_rate = sample_rate
        self._seekable_title = title
        self._set_waveform_display(waveform, sample_rate, title)
        self._start_playback_at(audio, sample_rate, 0)

    def _start_playback_at(
        self,
        audio: np.ndarray,
        sample_rate: int,
        start_frame: int,
    ) -> None:
        """Create a stream that starts at a requested waveform frame."""
        self._stop_playback_stream()
        start_frame = min(max(start_frame, 0), audio.shape[0] - 1)

        with self._playback_lock:
            self._playback_audio = audio
            self._playback_frame = start_frame
            self._playback_total_frames = audio.shape[0]
            self._playback_sample_rate = sample_rate

        stream: sd.OutputStream | None = None
        try:
            stream = sd.OutputStream(
                samplerate=sample_rate,
                channels=audio.shape[1],
                dtype="float32",
                callback=self._playback_callback,
            )
            self._playback_stream = stream
            stream.start()
        except Exception:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            self._playback_stream = None
            with self._playback_lock:
                self._playback_audio = None
            raise

        self._move_waveform_cursor(start_frame / sample_rate)
        self._update_playback_cursor()

    def _seek_from_waveform(self, event: Any) -> None:
        """Restart the displayed track at the time clicked on the waveform."""
        if (
            self.is_recording
            or self._waveform_is_live
            or self._seekable_audio is None
            or self._seekable_sample_rate <= 0
        ):
            return

        left, right, top, bottom = self._waveform_plot_bounds
        if not (left <= event.x <= right and top <= event.y <= bottom):
            return

        fraction = (event.x - left) / max(right - left, 1.0)
        audio = self._seekable_audio
        frame = min(audio.shape[0] - 1, max(0, int(fraction * audio.shape[0])))
        try:
            self._start_playback_at(audio, self._seekable_sample_rate, frame)
            self._set_status(
                f"Playing {self._seekable_title} from "
                f"{self._format_waveform_time(frame / self._seekable_sample_rate)}."
            )
        except Exception as error:
            self._audio_action_failed("seek within the waveform", error)

    def _playback_callback(self, outdata: np.ndarray, frames: int, _time: Any, _status: Any) -> None:
        outdata.fill(0)
        with self._playback_lock:
            audio = self._playback_audio
            start_frame = self._playback_frame
            if audio is None or start_frame >= self._playback_total_frames:
                raise sd.CallbackStop()

            end_frame = min(start_frame + frames, self._playback_total_frames)
            output_frames = end_frame - start_frame
            outdata[:output_frames] = audio[start_frame:end_frame]
            self._playback_frame = end_frame
            finished = end_frame >= self._playback_total_frames

        if finished:
            raise sd.CallbackStop()

    def _update_playback_cursor(self) -> None:
        stream = self._playback_stream
        if stream is None:
            self._playback_timer_id = None
            return

        with self._playback_lock:
            frame = self._playback_frame
            total_frames = self._playback_total_frames
            sample_rate = self._playback_sample_rate
        if total_frames <= 0 or sample_rate <= 0:
            self._playback_timer_id = None
            return

        try:
            stream_active = stream.active
            latency = float(stream.latency)
        except Exception:
            stream_active = False
            latency = 0.0

        duration = total_frames / sample_rate
        if frame >= total_frames and not stream_active:
            cursor_seconds = duration
        else:
            cursor_seconds = min(max(frame / sample_rate - latency, 0.0), duration)
        self._move_waveform_cursor(cursor_seconds)

        if frame >= total_frames and not stream_active:
            self._playback_timer_id = None
            self._close_finished_playback_stream(stream)
            self._set_status("Playback finished.")
            return

        try:
            self._playback_timer_id = self.root.after(35, self._update_playback_cursor)
        except Exception:
            self._playback_timer_id = None

    def _cancel_playback_cursor(self) -> None:
        if self._playback_timer_id is not None:
            try:
                self.root.after_cancel(self._playback_timer_id)
            except Exception:
                pass
        self._playback_timer_id = None

    def _close_finished_playback_stream(self, stream: sd.OutputStream) -> None:
        if stream is not self._playback_stream:
            return
        self._playback_stream = None
        with self._playback_lock:
            self._playback_audio = None
        try:
            stream.close()
        except Exception:
            pass

    def _stop_playback_stream(self) -> None:
        self._cancel_playback_cursor()
        stream = self._playback_stream
        self._playback_stream = None
        with self._playback_lock:
            self._playback_audio = None
        if stream is None:
            return
        try:
            stream.abort()
        except Exception:
            try:
                stream.stop()
            except Exception:
                pass
        try:
            stream.close()
        except Exception:
            pass

    def show_home(self) -> None:
        self.workspace_frame.pack_forget()
        self.home_frame.pack(fill="both", expand=True)

    def show_workspace(self) -> None:
        self.home_frame.pack_forget()
        self.workspace_frame.pack(fill="both", expand=True)

    def refresh_microphones(self, show_status: bool = True) -> None:
        """Refresh the list of laptop, USB, headset, and other input devices."""
        if self.is_recording or self.is_processing:
            return

        previous_selection = self.microphone_device_var.get()
        try:
            default_device = sd.query_devices(kind="input")
            all_devices = sd.query_devices()
            host_apis = sd.query_hostapis()
        except Exception as error:
            self._microphone_devices = {}
            self.microphone_device_var.set("No input device found")
            self.microphone_device_menu.configure(values=["No input device found"])
            self._update_control_states()
            if show_status:
                self._set_status(f"No microphone is available: {error}", "#ff8a8a")
            return

        default_label = f"Windows default: {default_device['name']}"
        microphone_devices: dict[str, int | None] = {default_label: None}
        choices = [default_label]
        for index, device in enumerate(all_devices):
            if int(device["max_input_channels"]) < 1:
                continue
            host_api_name = host_apis[int(device["hostapi"])]["name"]
            label = f"{index}: {device['name']} [{host_api_name}]"
            microphone_devices[label] = index
            choices.append(label)

        self._microphone_devices = microphone_devices
        self.microphone_device_menu.configure(values=choices)
        self.microphone_device_var.set(
            previous_selection if previous_selection in microphone_devices else default_label
        )
        self._update_control_states()
        if show_status:
            self._set_status(f"Microphone selected: {self.microphone_device_var.get()}")

    def change_input_mode(self) -> None:
        """Switch between an imported file and a new microphone recording."""
        if self.is_recording:
            self.input_mode_var.set("microphone")
            self._set_status("Stop the current recording before changing the input source.", "#ffcc66")
            return
        if self.is_processing:
            return

        self._clear_selected_input()
        if self.input_mode_var.get() == "microphone":
            self.refresh_microphones(show_status=False)
            if self._microphone_devices:
                self.selected_input_var.set("No microphone recording yet")
                self._set_status(
                    "Choose your laptop or external microphone, then press Start Recording."
                )
            else:
                self.selected_input_var.set("No microphone found")
                self._set_status("No microphone was found. Connect one, then press Refresh Microphones.", "#ff8a8a")
        else:
            self.selected_input_var.set("No audio file selected")
            self._set_status("Choose an audio file to begin.")
        self._update_control_states()

    def select_audio(self) -> None:
        if self.is_recording or self.is_processing or self.input_mode_var.get() != "file":
            return

        selected_path = filedialog.askopenfilename(
            title="Select an audio file",
            filetypes=AUDIO_FILE_TYPES,
        )
        if not selected_path:
            return

        self._clear_selected_input()
        self.source_path = Path(selected_path)
        self.source_kind = "file"
        self.selected_input_var.set(self.source_path.name)
        self._set_status("Audio selected. You can play it or start separation.")
        self._update_control_states()

    def start_recording(self) -> None:
        """Begin a non-blocking mono recording from the chosen microphone."""
        if (
            self.is_recording
            or self.is_processing
            or self.input_mode_var.get() != "microphone"
        ):
            return

        self._clear_selected_input()
        self.stop_playback()
        stream: sd.InputStream | None = None
        try:
            device_index, sample_rate, device_name = self._get_input_device_settings()
            with self._recording_lock:
                self._recording_chunks = []
                self._recording_warnings = []
            stream = sd.InputStream(
                device=device_index,
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                callback=self._recording_callback,
            )
            stream.start()
        except Exception as error:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            self._recording_sample_rate = None
            self._set_status(f"Unable to start microphone recording: {error}", "#ff8a8a")
            self._update_control_states()
            messagebox.showerror("Microphone error", f"Unable to start recording.\n\n{error}")
            return

        self.recording_stream = stream
        self._recording_sample_rate = sample_rate
        self.is_recording = True
        self.selected_input_var.set(f"Recording from {device_name} at {sample_rate:,} Hz")
        self._set_status("Recording... Press Stop Recording when you are finished.", "#ffcc66")
        self._update_control_states()
        self._start_activity_progress()
        self._start_live_waveform_updates()

    def stop_recording(self) -> None:
        """Finish recording and use the resulting temporary WAV as the input."""
        if not self.is_recording or self.recording_stream is None:
            return

        stream = self.recording_stream
        self.recording_stream = None
        self.is_recording = False
        self._cancel_live_waveform_updates()
        self._stop_activity_progress()
        self._set_status("Stopping recording and preparing the audio...", "#ffcc66")
        stop_error: Exception | None = None
        try:
            stream.stop()
        except Exception as error:
            stop_error = error
        finally:
            try:
                stream.close()
            except Exception:
                pass

        with self._recording_lock:
            chunks = list(self._recording_chunks)
            warnings = list(self._recording_warnings)
        sample_rate = self._recording_sample_rate
        self._recording_sample_rate = None

        if stop_error is not None:
            self.selected_input_var.set("No microphone recording captured")
            self._set_status(f"Unable to stop microphone recording: {stop_error}", "#ff8a8a")
            self._update_control_states()
            messagebox.showerror("Microphone error", f"Unable to stop recording.\n\n{stop_error}")
            return

        if not chunks or sample_rate is None:
            self.selected_input_var.set("No microphone recording captured")
            self._set_status("No audio was captured. Try recording again.", "#ff8a8a")
            self._update_control_states()
            return

        recording_directory: TemporaryDirectory[str] | None = None
        try:
            waveform = self._recording_chunks_to_waveform(chunks)
            if waveform.numel() == 0:
                raise ValueError("The microphone did not provide any audio samples.")

            recording_directory = TemporaryDirectory(prefix="speech-separation-")
            recording_path = Path(recording_directory.name) / "microphone_recording.wav"
            torchaudio.save(str(recording_path), waveform, sample_rate)
        except Exception as error:
            if recording_directory is not None:
                recording_directory.cleanup()
            self.selected_input_var.set("No microphone recording captured")
            self._set_status(f"Unable to save microphone recording: {error}", "#ff8a8a")
            self._update_control_states()
            messagebox.showerror("Microphone error", f"Unable to save the recording.\n\n{error}")
            return

        self._recording_directory = recording_directory
        self.source_path = recording_path
        self.source_kind = "microphone"
        duration = waveform.shape[1] / sample_rate
        self._seekable_audio = self._to_playback_audio(waveform)
        self._seekable_sample_rate = sample_rate
        self._seekable_title = "Microphone recording"
        self._set_waveform_display(waveform, sample_rate, "Microphone recording")
        self.selected_input_var.set(
            f"Microphone recording - {duration:.1f} seconds at {sample_rate:,} Hz"
        )
        warning_note = "" if not warnings else " The microphone reported an audio warning."
        self._set_status(
            f"Recording ready. You can play it, save it, or start separation.{warning_note}",
            "#91e59a",
        )
        self._update_control_states()

    @staticmethod
    def _recording_chunks_to_waveform(chunks: list[np.ndarray]) -> torch.Tensor:
        """Convert sounddevice's [frames, channels] chunks to [channels, frames]."""
        frames = np.concatenate(chunks, axis=0)
        return torch.from_numpy(frames.T.copy())

    def _recording_callback(self, indata: np.ndarray, _frames: int, _time: Any, status: Any) -> None:
        """Receive data on sounddevice's thread; do not interact with Tk here."""
        with self._recording_lock:
            self._recording_chunks.append(indata.copy())
            if status:
                self._recording_warnings.append(str(status))

    def _get_input_device_settings(self) -> tuple[int | None, int, str]:
        """Return the selected device index, its sample rate, and its name."""
        selection = self.microphone_device_var.get()
        if selection not in self._microphone_devices:
            raise RuntimeError("Choose a microphone from the device list first.")

        device_index = self._microphone_devices[selection]
        if device_index is None:
            device_info = sd.query_devices(kind="input")
        else:
            device_info = sd.query_devices(device=device_index)
        if int(device_info["max_input_channels"]) < 1:
            raise RuntimeError("The selected device has no microphone channel.")
        sample_rate = int(device_info.get("default_samplerate", DEFAULT_RECORDING_SAMPLE_RATE))
        if sample_rate <= 0:
            sample_rate = DEFAULT_RECORDING_SAMPLE_RATE
        sd.check_input_settings(
            device=device_index,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        return device_index, sample_rate, str(device_info["name"])

    def _clear_selected_input(self) -> None:
        self._cancel_live_waveform_updates()
        self._stop_playback_stream()
        self._seekable_audio = None
        self._seekable_sample_rate = 0
        self._seekable_title = ""
        self.source_path = None
        self.source_kind = None
        self.separated_sources = None
        self.separated_sample_rate = DEFAULT_MODEL_SAMPLE_RATE
        self._discard_recording_file()
        self._show_waveform_message("Select a track and press Play to view its waveform.")

    def _discard_recording_file(self) -> None:
        if self._recording_directory is not None:
            try:
                self._recording_directory.cleanup()
            except OSError:
                pass
            self._recording_directory = None

    def separate_audio(self) -> None:
        if self.is_processing or self.is_recording:
            return
        if self.source_path is None or not self.source_path.is_file():
            self._set_status(
                "Select a valid audio file or finish a microphone recording first.",
                "#ff8a8a",
            )
            messagebox.showwarning(
                "No audio selected",
                "Please choose an audio file or record from the microphone first.",
            )
            return

        self.is_processing = True
        self._set_status("Fast CPU voice separation in progress. This may take a moment.")
        self._update_control_states()
        self._start_activity_progress()

        worker = Thread(target=self._separate_in_background, args=(self.source_path,), daemon=True)
        worker.start()

    def _separate_in_background(self, audio_path: Path) -> None:
        try:
            separator = self._get_separator()
            if not separator.cache_is_ready():
                self.root.after(
                    0,
                    self._set_status,
                    "Preparing Fast Conv-TasNet. The first use downloads about 20 MB; please keep this window open.",
                )
            else:
                self.root.after(
                    0,
                    self._set_status,
                    "Loading Fast Conv-TasNet and separating the two speakers.",
                )
            speaker1, speaker2, sample_rate, details = separator.separate(audio_path)
        except Exception as error:
            message = str(error) or error.__class__.__name__
            self.root.after(0, self._separation_failed, message)
            return

        self.root.after(
            0,
            self._separation_finished,
            speaker1,
            speaker2,
            sample_rate,
            details,
        )

    def _get_separator(self) -> FastConvTasNetSeparator:
        if self.separator is None:
            self.separator = FastConvTasNetSeparator()
        return self.separator

    @staticmethod
    def _load_model_input(audio_path: Path, sample_rate: int) -> torch.Tensor:
        """Load one mono track at the separator's required sample rate."""
        waveform, input_sample_rate = torchaudio.load(str(audio_path))
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if input_sample_rate != sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                input_sample_rate,
                sample_rate,
            )
        return waveform

    @staticmethod
    def _input_sample_rate(audio_path: Path) -> int:
        """Read the original rate before selecting a model suited to the recording."""
        try:
            return int(torchaudio.info(str(audio_path)).sample_rate)
        except Exception:
            return DEFAULT_RECORDING_SAMPLE_RATE

    @staticmethod
    def _normalize_separated_sources(
        estimates: torch.Tensor,
        mixture: torch.Tensor,
    ) -> torch.Tensor:
        """Use one peak for both tracks so weak artifacts stay weak."""
        estimate_peak = estimates.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        mixture_peak = mixture.abs().amax(dim=1, keepdim=True).unsqueeze(-1)
        return estimates / estimate_peak * mixture_peak

    @classmethod
    def _apply_wiener_postfilter(
        cls,
        mixture: torch.Tensor,
        estimates: torch.Tensor,
    ) -> torch.Tensor:
        """Sharpen the two estimates with mixture-consistent spectral masks.

        A separator can leave a quiet copy of one voice in the other channel.
        Re-applying the original mixture through complementary masks reduces that
        residual copy while preserving the original mixture when both outputs
        are added together.
        """
        mixture_samples = mixture.detach().cpu().squeeze(0).flatten().float()
        sample_count = mixture_samples.numel()
        if sample_count < 64:
            return estimates.detach().cpu()
        source1, source2 = cls._extract_two_sources(estimates)
        source1 = cls._fit_audio_length(source1, sample_count)
        source2 = cls._fit_audio_length(source2, sample_count)
        n_fft = min(512, sample_count)
        if n_fft % 2:
            n_fft -= 1
        if n_fft < 64:
            return estimates.detach().cpu()
        hop_length = max(1, n_fft // 4)
        window = torch.hann_window(n_fft)
        mixture_spectrum = torch.stft(
            mixture_samples,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )
        source1_spectrum = torch.stft(
            source1,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )
        source2_spectrum = torch.stft(
            source2,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            return_complex=True,
        )
        # A mild exponent reduces leakage without the harsh artifacts of a hard mask.
        mask_power = 1.5
        magnitude1 = source1_spectrum.abs().pow(mask_power)
        magnitude2 = source2_spectrum.abs().pow(mask_power)
        mask1 = magnitude1 / (magnitude1 + magnitude2).clamp_min(1e-8)
        mask2 = 1.0 - mask1
        filtered1 = torch.istft(
            mixture_spectrum * mask1,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            length=sample_count,
        )
        filtered2 = torch.istft(
            mixture_spectrum * mask2,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            length=sample_count,
        )
        return torch.stack((filtered1, filtered2), dim=-1).unsqueeze(0)

    @staticmethod
    def _frame_rms(samples: torch.Tensor, frame_size: int, hop_size: int) -> torch.Tensor:
        samples = samples.detach().cpu().flatten()
        if samples.numel() < frame_size:
            samples = torch.nn.functional.pad(samples, (0, frame_size - samples.numel()))
        return samples.unfold(0, frame_size, hop_size).pow(2).mean(dim=1).sqrt()

    @classmethod
    def _should_keep_original_mix(
        cls,
        mixture: torch.Tensor,
        estimates: torch.Tensor,
        sample_rate: int,
    ) -> tuple[bool, float, float]:
        """Return whether a two-source result lacks sustained simultaneous speech.

        This is deliberately conservative: it only bypasses separation when the
        estimated tracks do not show enough balanced, simultaneous activity.
        """
        source1, source2 = cls._extract_two_sources(estimates)
        mixture_samples = mixture.detach().cpu().squeeze(0)
        common_length = min(mixture_samples.numel(), source1.numel(), source2.numel())
        if common_length == 0:
            return True, 0.0, 0.0

        frame_size = max(1, int(sample_rate * OVERLAP_FRAME_SECONDS))
        hop_size = max(1, int(sample_rate * OVERLAP_HOP_SECONDS))
        mixture_rms = cls._frame_rms(mixture_samples[:common_length], frame_size, hop_size)
        source1_rms = cls._frame_rms(source1[:common_length], frame_size, hop_size)
        source2_rms = cls._frame_rms(source2[:common_length], frame_size, hop_size)
        frame_count = min(mixture_rms.numel(), source1_rms.numel(), source2_rms.numel())
        if frame_count == 0:
            return True, 0.0, 0.0

        mixture_rms = mixture_rms[:frame_count]
        source1_rms = source1_rms[:frame_count]
        source2_rms = source2_rms[:frame_count]
        speech_peak = torch.quantile(mixture_rms, 0.95)
        if speech_peak <= 1e-8:
            return True, 0.0, 0.0

        speech_frames = mixture_rms >= speech_peak * 0.08
        speech_count = int(speech_frames.sum().item())
        if speech_count == 0:
            return True, 0.0, 0.0

        source1_share = source1_rms / (source1_rms + source2_rms).clamp_min(1e-8)
        both_sources_present = (
            (source1_share >= MIN_SOURCE_ENERGY_SHARE)
            & (source1_share <= 1.0 - MIN_SOURCE_ENERGY_SHARE)
        )
        overlap_frames = both_sources_present & speech_frames
        overlap_count = int(overlap_frames.sum().item())
        overlap_ratio = overlap_count / speech_count
        overlap_seconds = overlap_count * hop_size / sample_rate
        sustained_overlap = (
            overlap_seconds >= MIN_SUSTAINED_OVERLAP_SECONDS
            or overlap_ratio >= MIN_OVERLAP_FRAME_RATIO
        )
        return not sustained_overlap, overlap_ratio, overlap_seconds

    @staticmethod
    def _fit_audio_length(samples: Any, length: int) -> torch.Tensor:
        """Return a one-dimensional CPU waveform with exactly ``length`` samples."""
        values = samples.detach().cpu().flatten().float()
        if values.numel() >= length:
            return values[:length].contiguous()
        return torch.nn.functional.pad(values, (0, length - values.numel()))

    @staticmethod
    def _bridge_and_prune_frames(
        mask: torch.Tensor,
        *,
        min_true_frames: int = 1,
        max_gap_frames: int = 0,
        barrier: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Join brief pauses and remove isolated activity without crossing a barrier."""
        values = mask.detach().cpu().bool().clone()
        if values.numel() == 0:
            return values
        blocked = (
            barrier.detach().cpu().bool()
            if barrier is not None
            else torch.zeros_like(values)
        )

        if max_gap_frames > 0:
            index = 0
            while index < values.numel():
                if values[index]:
                    index += 1
                    continue
                gap_end = index
                while gap_end < values.numel() and not values[gap_end]:
                    gap_end += 1
                gap_size = gap_end - index
                can_bridge = (
                    index > 0
                    and gap_end < values.numel()
                    and values[index - 1]
                    and values[gap_end]
                    and gap_size <= max_gap_frames
                    and not bool(blocked[index:gap_end].any())
                )
                if can_bridge:
                    values[index:gap_end] = True
                index = gap_end

        if min_true_frames > 1:
            index = 0
            while index < values.numel():
                if not values[index]:
                    index += 1
                    continue
                run_end = index
                while run_end < values.numel() and values[run_end]:
                    run_end += 1
                if run_end - index < min_true_frames:
                    values[index:run_end] = False
                index = run_end
        return values

    @staticmethod
    def _frame_mask_to_intervals(
        mask: torch.Tensor,
        hop_size: int,
        frame_size: int,
        sample_count: int,
    ) -> list[tuple[int, int]]:
        """Convert an activity-frame mask into merged sample intervals."""
        values = mask.detach().cpu().bool().tolist()
        intervals: list[tuple[int, int]] = []
        index = 0
        while index < len(values):
            if not values[index]:
                index += 1
                continue
            frame_end = index
            while frame_end < len(values) and values[frame_end]:
                frame_end += 1
            start = index * hop_size
            end = min(sample_count, (frame_end - 1) * hop_size + frame_size)
            if end > start:
                if intervals and start <= intervals[-1][1]:
                    old_start, old_end = intervals[-1]
                    intervals[-1] = (old_start, max(old_end, end))
                else:
                    intervals.append((start, end))
            index = frame_end
        return intervals

    @staticmethod
    def _intervals_to_mask(
        intervals: list[tuple[int, int]],
        sample_count: int,
    ) -> torch.Tensor:
        mask = torch.zeros(sample_count, dtype=torch.bool)
        for start, end in intervals:
            start = max(0, min(sample_count, start))
            end = max(start, min(sample_count, end))
            if end > start:
                mask[start:end] = True
        return mask

    @classmethod
    def _feather_mask(cls, hard_mask: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Add a short linear fade at mask boundaries to avoid audible clicks."""
        values = hard_mask.detach().cpu().bool()
        weight = values.float()
        fade_samples = max(1, int(sample_rate * BOUNDARY_CROSSFADE_SECONDS))
        intervals = cls._frame_mask_to_intervals(values, 1, 1, values.numel())
        for start, end in intervals:
            before = min(fade_samples, start)
            if before:
                fade_in = torch.linspace(0.0, 1.0, before + 1)[:-1]
                weight[start - before : start] = torch.maximum(
                    weight[start - before : start],
                    fade_in,
                )
            after = min(fade_samples, values.numel() - end)
            if after:
                fade_out = torch.linspace(1.0, 0.0, after + 1)[1:]
                weight[end : end + after] = torch.maximum(
                    weight[end : end + after],
                    fade_out,
                )
        return weight

    @classmethod
    def _build_activity_masks(
        cls,
        mixture: torch.Tensor,
        raw_estimates: torch.Tensor,
        sample_rate: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Identify speech frames and sustained two-voice frames from SepFormer output."""
        mixture_samples = mixture.detach().cpu().squeeze(0).flatten().float()
        source1, source2 = cls._extract_two_sources(raw_estimates)
        sample_count = mixture_samples.numel()
        source1 = cls._fit_audio_length(source1, sample_count)
        source2 = cls._fit_audio_length(source2, sample_count)

        frame_size = max(1, int(sample_rate * OVERLAP_FRAME_SECONDS))
        hop_size = max(1, int(sample_rate * OVERLAP_HOP_SECONDS))
        mixture_rms = cls._frame_rms(mixture_samples, frame_size, hop_size)
        source1_rms = cls._frame_rms(source1, frame_size, hop_size)
        source2_rms = cls._frame_rms(source2, frame_size, hop_size)
        frame_count = min(mixture_rms.numel(), source1_rms.numel(), source2_rms.numel())
        if frame_count == 0:
            empty = torch.zeros(0, dtype=torch.bool)
            return empty, empty, frame_size, hop_size

        mixture_rms = mixture_rms[:frame_count]
        source1_rms = source1_rms[:frame_count]
        source2_rms = source2_rms[:frame_count]
        speech_peak = torch.quantile(mixture_rms, 0.95)
        if speech_peak <= 1e-8:
            empty = torch.zeros(frame_count, dtype=torch.bool)
            return empty, empty, frame_size, hop_size

        speech_frames = mixture_rms >= speech_peak * 0.08
        source1_share = source1_rms / (source1_rms + source2_rms).clamp_min(1e-8)
        overlap_candidates = speech_frames & (
            (source1_share >= MIN_SOURCE_ENERGY_SHARE)
            & (source1_share <= 1.0 - MIN_SOURCE_ENERGY_SHARE)
        )
        min_overlap_frames = max(
            1,
            round(MIN_SUSTAINED_OVERLAP_SECONDS * sample_rate / hop_size),
        )
        max_gap_frames = max(1, round(0.08 * sample_rate / hop_size))
        overlap_frames = cls._bridge_and_prune_frames(
            overlap_candidates,
            min_true_frames=min_overlap_frames,
            max_gap_frames=max_gap_frames,
        )
        return speech_frames, overlap_frames, frame_size, hop_size

    @classmethod
    def _build_speech_activity_mask(
        cls,
        mixture: torch.Tensor,
        sample_rate: int,
    ) -> tuple[torch.Tensor, int, int]:
        """Find speech from the mixture itself, not from separator leakage."""
        samples = mixture.detach().cpu().squeeze(0).flatten().float()
        frame_size = max(1, int(sample_rate * OVERLAP_FRAME_SECONDS))
        hop_size = max(1, int(sample_rate * OVERLAP_HOP_SECONDS))
        rms = cls._frame_rms(samples, frame_size, hop_size)
        if rms.numel() == 0:
            return torch.zeros(0, dtype=torch.bool), frame_size, hop_size
        speech_peak = torch.quantile(rms, 0.95)
        if speech_peak <= 1e-8:
            return torch.zeros(rms.numel(), dtype=torch.bool), frame_size, hop_size
        return rms >= speech_peak * 0.08, frame_size, hop_size

    @classmethod
    def _build_routing_intervals(
        cls,
        speech_frames: torch.Tensor,
        frame_size: int,
        hop_size: int,
        sample_count: int,
        sample_rate: int,
    ) -> list[tuple[int, int]]:
        """Make short, speech-only decisions so turns do not merge together."""
        activity = cls._bridge_and_prune_frames(
            speech_frames,
            max_gap_frames=max(
                1,
                round(ROUTING_REGION_GAP_SECONDS * sample_rate / hop_size),
            ),
        )
        active_intervals = cls._frame_mask_to_intervals(
            activity,
            hop_size,
            frame_size,
            sample_count,
        )
        max_window = max(
            int(sample_rate * MIN_SOLO_REGION_SECONDS),
            int(sample_rate * ROUTING_WINDOW_SECONDS),
        )
        minimum = int(sample_rate * MIN_SOLO_REGION_SECONDS)
        intervals: list[tuple[int, int]] = []
        for start, end in active_intervals:
            cursor = start
            while cursor < end:
                window_end = min(end, cursor + max_window)
                if end - window_end < minimum and intervals and intervals[-1][1] == cursor:
                    previous_start, _ = intervals[-1]
                    intervals[-1] = (previous_start, end)
                    break
                intervals.append((cursor, window_end))
                cursor = window_end
        return intervals

    @classmethod
    def _embedding_from_samples(
        cls,
        speaker_encoder: Any,
        samples: torch.Tensor,
        sample_rate: int,
    ) -> torch.Tensor | None:
        """Create one normalized ECAPA embedding, or return None for unusable audio."""
        waveform = samples.detach().cpu().flatten().float()
        if waveform.numel() < int(sample_rate * MIN_SOLO_REGION_SECONDS):
            return None
        waveform = waveform - waveform.mean()
        peak = waveform.abs().amax()
        if peak <= 1e-6:
            return None
        waveform = waveform / peak
        waveform = waveform.unsqueeze(0)
        if sample_rate != SPEAKER_ENCODER_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                SPEAKER_ENCODER_SAMPLE_RATE,
            )
        try:
            with torch.inference_mode():
                embedding = speaker_encoder.encode_batch(waveform, normalize=True)
        except Exception:
            return None
        embedding = embedding.detach().cpu().flatten().float()
        if embedding.numel() == 0 or not torch.isfinite(embedding).all():
            return None
        return torch.nn.functional.normalize(embedding, dim=0)

    @classmethod
    def _embed_sample_batch(
        cls,
        speaker_encoder: Any,
        samples_list: list[torch.Tensor],
        sample_rate: int,
    ) -> list[torch.Tensor | None]:
        """Embed many clips together so routing does not become CPU-bound."""
        results: list[torch.Tensor | None] = [None] * len(samples_list)
        prepared: list[tuple[int, torch.Tensor]] = []
        minimum = int(sample_rate * MIN_SOLO_REGION_SECONDS)
        for index, samples in enumerate(samples_list):
            waveform = samples.detach().cpu().flatten().float()
            if waveform.numel() < minimum:
                continue
            waveform = waveform - waveform.mean()
            peak = waveform.abs().amax()
            if peak <= 1e-6:
                continue
            waveform = waveform / peak
            if sample_rate != SPEAKER_ENCODER_SAMPLE_RATE:
                waveform = torchaudio.functional.resample(
                    waveform.unsqueeze(0),
                    sample_rate,
                    SPEAKER_ENCODER_SAMPLE_RATE,
                ).squeeze(0)
            prepared.append((index, waveform))

        for batch_start in range(0, len(prepared), EMBEDDING_BATCH_SIZE):
            batch = prepared[batch_start : batch_start + EMBEDDING_BATCH_SIZE]
            if not batch:
                continue
            indices, waveforms = zip(*batch)
            max_length = max(waveform.numel() for waveform in waveforms)
            padded = torch.nn.utils.rnn.pad_sequence(waveforms, batch_first=True)
            lengths = torch.tensor(
                [waveform.numel() / max_length for waveform in waveforms],
                dtype=torch.float32,
            )
            try:
                with torch.inference_mode():
                    encoded = speaker_encoder.encode_batch(
                        padded,
                        wav_lens=lengths,
                        normalize=True,
                    )
            except Exception:
                continue
            for index, embedding in zip(indices, encoded):
                embedding = embedding.detach().cpu().flatten().float()
                if embedding.numel() and torch.isfinite(embedding).all():
                    results[index] = torch.nn.functional.normalize(embedding, dim=0)
        return results

    @classmethod
    def _embed_region(
        cls,
        speaker_encoder: Any,
        samples: torch.Tensor,
        sample_rate: int,
    ) -> torch.Tensor | None:
        """Average several short embeddings so a long turn is less sensitive to words."""
        values = samples.detach().cpu().flatten().float()
        minimum = int(sample_rate * MIN_SOLO_REGION_SECONDS)
        if values.numel() < minimum:
            return None
        window_size = max(minimum, int(sample_rate * EMBEDDING_WINDOW_SECONDS))
        hop_size = max(minimum, int(sample_rate * EMBEDDING_HOP_SECONDS))
        if values.numel() <= window_size:
            starts = [0]
        else:
            starts = list(range(0, values.numel() - window_size + 1, hop_size))
            tail_start = values.numel() - window_size
            if starts[-1] != tail_start:
                starts.append(tail_start)

        embeddings = [
            embedding
            for embedding in cls._embed_sample_batch(
                speaker_encoder,
                [values[start : start + window_size] for start in starts],
                sample_rate,
            )
            if embedding is not None
        ]
        if not embeddings:
            return None
        return torch.nn.functional.normalize(torch.stack(embeddings).mean(dim=0), dim=0)

    @classmethod
    def _collect_solo_regions(
        cls,
        mixture_samples: torch.Tensor,
        speech_frames: torch.Tensor,
        overlap_frames: torch.Tensor,
        frame_size: int,
        hop_size: int,
        sample_rate: int,
        speaker_encoder: Any,
    ) -> list[dict[str, Any]]:
        """Collect long enough non-overlap speech turns and their voice embeddings."""
        solo_frames = speech_frames & ~overlap_frames
        solo_frames = cls._bridge_and_prune_frames(
            solo_frames,
            max_gap_frames=max(1, round(SOLO_REGION_GAP_SECONDS * sample_rate / hop_size)),
            barrier=overlap_frames,
        )
        intervals = cls._frame_mask_to_intervals(
            solo_frames,
            hop_size,
            frame_size,
            mixture_samples.numel(),
        )
        regions: list[dict[str, Any]] = []
        for start, end in intervals:
            if end - start < int(sample_rate * MIN_SOLO_REGION_SECONDS):
                continue
            embedding = cls._embed_region(
                speaker_encoder,
                mixture_samples[start:end],
                sample_rate,
            )
            if embedding is not None:
                regions.append({"start": start, "end": end, "embedding": embedding})
        return regions

    @staticmethod
    def _cosine_score(first: torch.Tensor, second: torch.Tensor) -> float:
        first = torch.nn.functional.normalize(first.float(), dim=0)
        second = torch.nn.functional.normalize(second.float(), dim=0)
        return float(torch.dot(first, second).item())

    @staticmethod
    def _mean_embedding(embeddings: list[torch.Tensor]) -> torch.Tensor:
        return torch.nn.functional.normalize(torch.stack(embeddings).mean(dim=0), dim=0)

    @classmethod
    def _classify_embedding(
        cls,
        embedding: torch.Tensor | None,
        profiles: list[torch.Tensor],
    ) -> tuple[int | None, float]:
        """Return a conservative speaker label and its best cosine score."""
        if embedding is None or not profiles:
            return None, float("-inf")
        scores = [cls._cosine_score(embedding, profile) for profile in profiles]
        best_index = max(range(len(scores)), key=lambda index: scores[index])
        best_score = scores[best_index]
        if best_score < MIN_PROFILE_MATCH_SCORE:
            return None, best_score
        if len(scores) == 1:
            return 0, best_score
        runner_up = max(
            score for index, score in enumerate(scores) if index != best_index
        )
        if best_score - runner_up < MIN_PROFILE_MATCH_MARGIN:
            return None, best_score
        return best_index, best_score

    @classmethod
    def _build_speaker_profiles(
        cls,
        regions: list[dict[str, Any]],
        sample_rate: int,
    ) -> tuple[list[torch.Tensor], list[int]]:
        """Conservatively cluster solo turns into one or two stable speakers."""
        if not regions:
            return [], []

        embeddings = [region["embedding"] for region in regions]
        if len(embeddings) == 1:
            return [embeddings[0]], [0]

        first_profile = embeddings[0]
        candidate_index = min(
            range(1, len(embeddings)),
            key=lambda index: cls._cosine_score(first_profile, embeddings[index]),
        )
        if cls._cosine_score(first_profile, embeddings[candidate_index]) > NEW_SPEAKER_MAX_SIMILARITY:
            return [first_profile], [0] * len(regions)

        profiles = [first_profile, embeddings[candidate_index]]
        assignments: list[int] = [0] * len(regions)
        for _ in range(4):
            assignments = [
                0
                if cls._cosine_score(embedding, profiles[0])
                >= cls._cosine_score(embedding, profiles[1])
                else 1
                for embedding in embeddings
            ]
            grouped = [
                [embedding for embedding, assignment in zip(embeddings, assignments) if assignment == index]
                for index in range(2)
            ]
            if not grouped[0] or not grouped[1]:
                return [first_profile], [0] * len(regions)
            profiles = [cls._mean_embedding(group) for group in grouped]

        if assignments[0] == 1:
            profiles = [profiles[1], profiles[0]]
            assignments = [1 - assignment for assignment in assignments]

        second_regions = [
            region for region, assignment in zip(regions, assignments) if assignment == 1
        ]
        second_duration = sum(
            region["end"] - region["start"] for region in second_regions
        ) / sample_rate
        profiles_are_distinct = (
            cls._cosine_score(profiles[0], profiles[1]) <= NEW_SPEAKER_MAX_SIMILARITY
        )
        enough_second_voice = (
            len(second_regions) >= MIN_SECOND_PROFILE_REGIONS
            or second_duration >= MIN_SECOND_PROFILE_SECONDS
        )
        if not profiles_are_distinct or not enough_second_voice:
            return [profiles[0]], [0] * len(regions)
        return profiles, assignments

    @classmethod
    def _orient_overlap_sources(
        cls,
        source1: torch.Tensor,
        source2: torch.Tensor,
        overlap_intervals: list[tuple[int, int]],
        sample_rate: int,
        speaker_encoder: Any | None,
        profiles: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Keep SepFormer channels attached to the same speaker across overlap turns."""
        routed1 = source1.clone()
        routed2 = source2.clone()
        if speaker_encoder is None or not profiles:
            return routed1, routed2, 0

        matched_regions = 0
        for start, end in overlap_intervals:
            first_embedding = cls._embed_region(
                speaker_encoder,
                source1[start:end],
                sample_rate,
            )
            second_embedding = cls._embed_region(
                speaker_encoder,
                source2[start:end],
                sample_rate,
            )
            if first_embedding is None or second_embedding is None:
                continue

            should_swap = False
            if len(profiles) >= 2:
                same_score = (
                    cls._cosine_score(first_embedding, profiles[0])
                    + cls._cosine_score(second_embedding, profiles[1])
                )
                swapped_score = (
                    cls._cosine_score(second_embedding, profiles[0])
                    + cls._cosine_score(first_embedding, profiles[1])
                )
                should_swap = swapped_score > same_score
            else:
                should_swap = (
                    cls._cosine_score(second_embedding, profiles[0])
                    > cls._cosine_score(first_embedding, profiles[0]) + PROFILE_ASSIGNMENT_MARGIN
                )
            if should_swap:
                routed1[start:end] = source2[start:end]
                routed2[start:end] = source1[start:end]
            matched_regions += 1
        return routed1, routed2, matched_regions

    @classmethod
    def _reconstruct_hybrid_tracks(
        cls,
        mixture: torch.Tensor,
        raw_estimates: torch.Tensor,
        estimates: torch.Tensor,
        sample_rate: int,
        speaker_encoder: Any | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Use identity evidence to prevent separator leakage from becoming speech."""
        del raw_estimates  # Energy in the separator outputs is not overlap evidence.
        mixture_samples = mixture.detach().cpu().squeeze(0).flatten().float()
        sample_count = mixture_samples.numel()
        source1, source2 = cls._extract_two_sources(estimates)
        source1 = cls._fit_audio_length(source1, sample_count)
        source2 = cls._fit_audio_length(source2, sample_count)

        speech_frames, frame_size, hop_size = cls._build_speech_activity_mask(
            mixture,
            sample_rate,
        )
        regions: list[dict[str, Any]] = []
        profiles: list[torch.Tensor] = []
        if speaker_encoder is not None and speech_frames.numel():
            # Profile the original mixture. A separator's weak second channel is
            # never allowed to invent a new speaker profile.
            regions = cls._collect_solo_regions(
                mixture_samples,
                speech_frames,
                torch.zeros_like(speech_frames),
                frame_size,
                hop_size,
                sample_rate,
                speaker_encoder,
            )
            profiles, _ = cls._build_speaker_profiles(regions, sample_rate)

        routing_intervals = cls._build_routing_intervals(
            speech_frames,
            frame_size,
            hop_size,
            sample_count,
            sample_rate,
        )
        overlap_mask = torch.zeros(sample_count, dtype=torch.bool)
        speaker2_solo_mask = torch.zeros(sample_count, dtype=torch.bool)
        routed1 = source1.clone()
        routed2 = source2.clone()
        matched_overlap_regions = 0
        unresolved_regions = 0

        if speaker_encoder is not None and profiles:
            mixture_embeddings = cls._embed_sample_batch(
                speaker_encoder,
                [mixture_samples[start:end] for start, end in routing_intervals],
                sample_rate,
            )
            mixture_decisions = [
                cls._classify_embedding(embedding, profiles)
                for embedding in mixture_embeddings
            ]
            # A loud speaker can dominate a real overlap in the mixture. Verify
            # both separator outputs whenever two profiles are known instead of
            # trusting a seemingly confident mixture label.
            ambiguous_indices = list(range(len(routing_intervals))) if len(profiles) >= 2 else []
            source_embeddings: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
            if ambiguous_indices:
                first_clips = [
                    source1[routing_intervals[index][0] : routing_intervals[index][1]]
                    for index in ambiguous_indices
                ]
                second_clips = [
                    source2[routing_intervals[index][0] : routing_intervals[index][1]]
                    for index in ambiguous_indices
                ]
                first_embeddings = cls._embed_sample_batch(
                    speaker_encoder,
                    first_clips,
                    sample_rate,
                )
                second_embeddings = cls._embed_sample_batch(
                    speaker_encoder,
                    second_clips,
                    sample_rate,
                )
                source_embeddings = dict(
                    zip(ambiguous_indices, zip(first_embeddings, second_embeddings))
                )

            for index, (start, end) in enumerate(routing_intervals):
                mixture_label, _ = mixture_decisions[index]
                first_embedding, second_embedding = source_embeddings.get(
                    index,
                    (None, None),
                )
                first_label, _ = cls._classify_embedding(first_embedding, profiles)
                second_label, _ = cls._classify_embedding(second_embedding, profiles)

                different_known_sources = (
                    len(profiles) >= 2
                    and first_embedding is not None
                    and second_embedding is not None
                    and first_label is not None
                    and second_label is not None
                    and first_label != second_label
                    and cls._cosine_score(first_embedding, second_embedding)
                    <= MAX_DIFFERENT_SOURCE_SIMILARITY
                )
                if different_known_sources:
                    overlap_mask[start:end] = True
                    if first_label == 1:
                        routed1[start:end] = source2[start:end]
                        routed2[start:end] = source1[start:end]
                    matched_overlap_regions += 1
                    continue

                # A confident label receives the original mixture only. This is
                # the anti-leakage step that keeps a solo turn out of the other
                # speaker track even if SepFormer emits a weak copy there.
                label = mixture_label
                if label is None:
                    known_labels = [
                        candidate
                        for candidate in (first_label, second_label)
                        if candidate is not None
                    ]
                    if len(set(known_labels)) == 1 and known_labels:
                        label = known_labels[0]
                if label == 1:
                    speaker2_solo_mask[start:end] = True
                elif label is None:
                    unresolved_regions += 1

        speaker2_solo_mask &= ~overlap_mask
        overlap_weight = cls._feather_mask(overlap_mask, sample_rate)
        solo2_weight = cls._feather_mask(speaker2_solo_mask, sample_rate)
        base_weight = (1.0 - overlap_weight).clamp(0.0, 1.0)
        solo2_weight = (solo2_weight * base_weight).clamp(0.0, 1.0)

        speaker1 = (
            mixture_samples * base_weight * (1.0 - solo2_weight)
            + routed1 * overlap_weight
        ).contiguous()
        speaker2 = (
            mixture_samples * base_weight * solo2_weight
            + routed2 * overlap_weight
        ).contiguous()

        speech_intervals = cls._frame_mask_to_intervals(
            speech_frames,
            hop_size,
            frame_size,
            sample_count,
        )
        speech_mask = cls._intervals_to_mask(speech_intervals, sample_count)
        speech_count = max(1, int(speech_mask.sum().item()))
        overlap_ratio = float(overlap_mask.sum().item()) / speech_count
        details = {
            "identity_matching_available": speaker_encoder is not None,
            "profile_count": len(profiles),
            "solo_region_count": len(regions),
            "matched_overlap_regions": matched_overlap_regions,
            "unresolved_region_count": unresolved_regions,
            "overlap_seconds": float(overlap_mask.sum().item()) / sample_rate,
            "overlap_ratio": overlap_ratio,
        }
        return speaker1, speaker2, details

    def _separation_finished(
        self,
        speaker1: Any,
        speaker2: Any,
        sample_rate: int,
        details: dict[str, Any],
    ) -> None:
        self.separated_sources = (speaker1, speaker2)
        self.separated_sample_rate = sample_rate
        self.is_processing = False
        self._stop_activity_progress()
        if details.get("silent_input"):
            self._set_status(
                "The selected recording is silent, so both speaker tracks are silent.",
                "#91e59a",
            )
        else:
            chunk_count = int(details.get("chunk_count", 1))
            reordered_chunks = int(details.get("reordered_chunks", 0))
            download_prefix = (
                "Fast Conv-TasNet download completed. " if details.get("downloaded_model") else ""
            )
            ordering_note = (
                f" Voice-profile tracking aligned {reordered_chunks} chunk"
                f"{'s' if reordered_chunks != 1 else ''}."
                if reordered_chunks
                else ""
            )
            tracker_note = (
                " Local voice-profile tracking was used."
                if details.get("identity_tracking_available") and not ordering_note
                else ""
            )
            fallback_note = (
                " A smaller memory-safe analysis window was used."
                if details.get("used_fallback_window")
                else ""
            )
            self._set_status(
                f"{download_prefix}Fast CPU separation complete: Speaker 1 and "
                f"Speaker 2 are ready ({chunk_count} analysis chunk"
                f"{'s' if chunk_count != 1 else ''}).{ordering_note}{tracker_note}{fallback_note}",
                "#91e59a",
            )
        self._update_control_states()

    def _separation_failed(self, message: str) -> None:
        self.is_processing = False
        self._stop_activity_progress()
        self._set_status(f"Could not separate the audio: {message}", "#ff8a8a")
        self._update_control_states()
        messagebox.showerror("Separation failed", message)

    def play_original(self) -> None:
        if self.source_path is None or self.is_recording:
            return
        try:
            waveform, sample_rate = torchaudio.load(str(self.source_path))
            self._play_waveform(waveform, sample_rate, "Original audio")
            self._set_status("Playing original audio.")
        except Exception as error:
            self._audio_action_failed("play the original audio", error)

    def play_separated(self, speaker_index: int) -> None:
        if self.separated_sources is None or self.is_recording:
            return
        try:
            waveform = self.separated_sources[speaker_index].unsqueeze(0)
            self._play_waveform(
                waveform,
                self.separated_sample_rate,
                f"Speaker {speaker_index + 1}",
            )
            self._set_status(f"Playing Speaker {speaker_index + 1}.")
        except Exception as error:
            self._audio_action_failed(f"play Speaker {speaker_index + 1}", error)

    def stop_playback(self) -> None:
        try:
            self._stop_playback_stream()
            self._set_status("Playback stopped.")
        except Exception as error:
            self._audio_action_failed("stop playback", error)

    def save_original(self) -> None:
        if self.source_path is None or self.is_recording:
            return
        try:
            waveform, sample_rate = torchaudio.load(str(self.source_path))
            destination = self._ask_save_path(f"{self._source_save_stem()}_original.wav")
            if destination is None:
                return
            torchaudio.save(str(destination), waveform, sample_rate)
            self._set_status(f"Saved original audio to {destination.name}.", "#91e59a")
        except Exception as error:
            self._audio_action_failed("save the original audio", error)

    def save_separated(self, speaker_index: int) -> None:
        if self.separated_sources is None or self.is_recording:
            return
        try:
            destination = self._ask_save_path(
                f"{self._source_save_stem()}_speaker{speaker_index + 1}.wav"
            )
            if destination is None:
                return
            waveform = self.separated_sources[speaker_index].unsqueeze(0)
            torchaudio.save(str(destination), waveform, self.separated_sample_rate)
            self._set_status(f"Saved Speaker {speaker_index + 1} to {destination.name}.", "#91e59a")
        except Exception as error:
            self._audio_action_failed(f"save Speaker {speaker_index + 1}", error)

    def _source_save_stem(self) -> str:
        if self.source_kind == "microphone":
            return "microphone_recording"
        return self.source_path.stem if self.source_path is not None else "audio"

    @staticmethod
    def _ask_save_path(suggested_name: str) -> Path | None:
        selected_path = filedialog.asksaveasfilename(
            title="Save audio",
            defaultextension=".wav",
            initialfile=suggested_name,
            filetypes=(("WAV files", "*.wav"),),
        )
        return Path(selected_path) if selected_path else None

    def _audio_action_failed(self, action: str, error: Exception) -> None:
        message = str(error) or error.__class__.__name__
        self._set_status(f"Unable to {action}: {message}", "#ff8a8a")
        messagebox.showerror("Audio error", f"Unable to {action}.\n\n{message}")

    def _update_control_states(self) -> None:
        """Enable only controls that are valid for the current workflow state."""
        has_input = self.source_path is not None and self.source_path.is_file()
        can_change_input = not self.is_processing and not self.is_recording
        file_mode = self.input_mode_var.get() == "file"
        microphone_available = bool(self._microphone_devices)
        microphone_mode = not file_mode

        mode_state = "normal" if can_change_input else "disabled"
        self.file_mode_button.configure(state=mode_state)
        self.microphone_mode_button.configure(state=mode_state)
        self.import_button.configure(
            state="normal" if can_change_input and file_mode else "disabled"
        )
        microphone_selector_state = (
            "normal" if can_change_input and microphone_mode else "disabled"
        )
        self.microphone_device_menu.configure(
            state="normal" if microphone_selector_state == "normal" and microphone_available else "disabled"
        )
        self.refresh_microphones_button.configure(state=microphone_selector_state)
        self.start_recording_button.configure(
            state="normal"
            if can_change_input and microphone_mode and microphone_available
            else "disabled"
        )
        self.stop_recording_button.configure(
            state="normal" if self.is_recording else "disabled"
        )
        self.separate_button.configure(
            state="normal" if has_input and can_change_input else "disabled"
        )
        self.back_button.configure(state="disabled" if self.is_recording else "normal")
        self._set_original_controls(has_input and can_change_input)
        self._set_separated_controls(
            self.separated_sources is not None and can_change_input
        )

    def _set_original_controls(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.play_original_button.configure(state=state)
        self.save_original_button.configure(state=state)

    def _set_separated_controls(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for button in (
            self.play_speaker1_button,
            self.save_speaker1_button,
            self.play_speaker2_button,
            self.save_speaker2_button,
        ):
            button.configure(state=state)

    def _set_status(self, message: str, color: Any = SECONDARY_TEXT) -> None:
        self.status_var.set(message)
        self.status_label.configure(text_color=color)

    def _close_recording_stream(self) -> None:
        stream = self.recording_stream
        self.recording_stream = None
        self.is_recording = False
        if stream is None:
            return
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    def close(self) -> None:
        self._stop_activity_progress()
        self._cancel_live_waveform_updates()
        self._stop_playback_stream()
        self._close_recording_stream()
        self._discard_recording_file()
        self.root.destroy()


def main() -> None:
    # ClearVoice stores the downloaded checkpoint relative to the current
    # directory.  Set it once so the cache is always beside this program.
    os.chdir(APP_DIRECTORY)
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")

    root = ctk.CTk()
    SpeechSeparationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
