"""Standalone desktop GUI for the released NASS two-speaker separator.

Run this application from the main project environment:

    ./.venv/Scripts/python.exe ./NASSpeakerSeparation.py

NASS itself stays isolated in .nass_venv because the released checkpoint uses
an older SpeechBrain and PyTorch stack.  This GUI records or imports audio in
the main environment, then runs nass_inference.py in .nass_venv as a separate
process.  It does not change the web interface or its model adapters.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter
from tkinter import filedialog, messagebox
from typing import Callable

import customtkinter as ctk
import numpy as np
import sounddevice as sd
import soundfile as sf


PROJECT_DIRECTORY = Path(__file__).resolve().parent
NASS_PYTHON = PROJECT_DIRECTORY / ".nass_venv" / "Scripts" / "python.exe"
NASS_SCRIPT = PROJECT_DIRECTORY / "nass_inference.py"
NASS_SOURCE = PROJECT_DIRECTORY / "third_party" / "NASS-main" / "speechbrain"
NASS_CHECKPOINT = (
    NASS_SOURCE
    / "recipes"
    / "LibriMix"
    / "separation"
    / "results"
    / "sepformer-libri2mix"
    / "1234"
    / "save"
)
RECORDING_DIRECTORY = PROJECT_DIRECTORY / "nass_gui_recordings"
RESULTS_DIRECTORY = PROJECT_DIRECTORY / "nass_gui_outputs"
RECORDING_SAMPLE_RATE = 16_000
RECORDING_BLOCKSIZE = 1_024


COLORS = {
    "background": ("#f3f3f3", "#202020"),
    "surface": ("#ffffff", "#2d2d30"),
    "surface_alt": ("#f7f7f7", "#252526"),
    "text": ("#1f1f1f", "#f5f5f5"),
    "muted": ("#52616b", "#b8c0c8"),
    "border": ("#d6d6d6", "#474747"),
    "accent": ("#0078d4", "#2d9bf0"),
    "accent_hover": ("#0067b8", "#1f85d1"),
    "danger": ("#c42b1c", "#e06c5d"),
}


@dataclass
class AudioTrack:
    """An editable GUI reference to a mono waveform and its source rate."""

    key: str
    label: str
    samples: np.ndarray
    sample_rate: int
    path: Path | None = None

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return len(self.samples) / self.sample_rate


def format_time(seconds: float) -> str:
    """Format a time position as minutes and seconds for the waveform UI."""

    seconds = max(0.0, float(seconds))
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes:02d}:{remainder:02d}"


def safe_mono(samples: np.ndarray) -> np.ndarray:
    """Return a finite, mono float32 waveform from SoundFile data."""

    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    data = np.nan_to_num(data.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(data, dtype=np.float32)


class NASSpeakerSeparationApp:
    """NASS desktop workflow with local file/microphone input and playback."""

    def __init__(self, root: ctk.CTk) -> None:
        self.root = root
        self.root.title("NASS Two Speaker Separation")
        self.root.geometry("1260x790")
        self.root.minsize(1040, 680)
        self.root.configure(fg_color=COLORS["background"])
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        self.tracks: dict[str, AudioTrack] = {}
        self.source_path: Path | None = None
        self.last_output_directory: Path | None = None
        self.busy = False

        self.microphone_devices: dict[str, int] = {}
        self.recording_stream: sd.InputStream | None = None
        self.recording_chunks: list[np.ndarray] = []
        self.recording_lock = Lock()
        self.recording = False
        self.recording_started_at: float | None = None
        self.recording_after_id: str | None = None
        self.recording_warning = ""

        self.playing_key: str | None = None
        self.playback_started_at: float | None = None
        self.playback_start_seconds = 0.0
        self.playback_after_id: str | None = None

        self.status_var = tk.StringVar(value="Ready. Import a file or record through a microphone.")
        self.source_var = tk.StringVar(value="No mixture loaded")
        self.duration_var = tk.StringVar(value="Duration: --")
        self.microphone_var = tk.StringVar(value="No input device selected")
        self.track_time_vars: dict[str, tk.StringVar] = {}
        self.waveform_canvases: dict[str, tk.Canvas] = {}
        self.play_buttons: dict[str, ctk.CTkButton] = {}

        self._build_sidebar()
        self._build_workspace()
        self.refresh_microphones()
        self._redraw_all_waveforms()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(
            self.root,
            width=270,
            corner_radius=0,
            fg_color=COLORS["surface"],
            border_width=1,
            border_color=COLORS["border"],
        )
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            sidebar,
            text="NASS",
            font=ctk.CTkFont(size=31, weight="bold"),
            text_color=COLORS["text"],
        ).grid(row=0, column=0, padx=22, pady=(25, 1), sticky="w")
        ctk.CTkLabel(
            sidebar,
            text="Noise-Aware Speech Separation",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLORS["accent"],
        ).grid(row=1, column=0, padx=22, pady=(0, 18), sticky="w")
        ctk.CTkLabel(
            sidebar,
            text=(
                "NASS runs in its own Python 3.10 environment. "
                "It saves two speech tracks and an estimated noise track."
            ),
            font=ctk.CTkFont(size=12),
            text_color=COLORS["muted"],
            justify="left",
            wraplength=225,
        ).grid(row=2, column=0, padx=22, pady=(0, 20), sticky="ew")

        ctk.CTkLabel(
            sidebar,
            text="INPUT",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLORS["muted"],
        ).grid(row=3, column=0, padx=22, pady=(0, 7), sticky="w")
        self.import_button = ctk.CTkButton(
            sidebar,
            text="Import mixed audio",
            command=self.import_audio,
            height=36,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
        )
        self.import_button.grid(row=4, column=0, padx=22, pady=4, sticky="ew")

        ctk.CTkLabel(
            sidebar,
            text="MICROPHONE",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLORS["muted"],
        ).grid(row=5, column=0, padx=22, pady=(20, 7), sticky="w")
        self.microphone_menu = ctk.CTkOptionMenu(
            sidebar,
            variable=self.microphone_var,
            values=["No input device selected"],
            height=34,
            fg_color=COLORS["surface_alt"],
            button_color=COLORS["accent"],
            button_hover_color=COLORS["accent_hover"],
            text_color=COLORS["text"],
        )
        self.microphone_menu.grid(row=6, column=0, padx=22, pady=4, sticky="ew")
        self.refresh_microphones_button = ctk.CTkButton(
            sidebar,
            text="Refresh microphones",
            command=self.refresh_microphones,
            height=31,
            fg_color="transparent",
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            hover_color=COLORS["surface_alt"],
        )
        self.refresh_microphones_button.grid(row=7, column=0, padx=22, pady=(3, 8), sticky="ew")

        recording_controls = ctk.CTkFrame(sidebar, fg_color="transparent")
        recording_controls.grid(row=8, column=0, padx=22, pady=(0, 6), sticky="ew")
        recording_controls.grid_columnconfigure((0, 1), weight=1)
        self.start_recording_button = ctk.CTkButton(
            recording_controls,
            text="Start recording",
            command=self.start_recording,
            height=35,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
        )
        self.start_recording_button.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.stop_recording_button = ctk.CTkButton(
            recording_controls,
            text="Stop",
            command=self.stop_recording,
            height=35,
            fg_color=COLORS["danger"],
            hover_color=COLORS["danger"],
            state="disabled",
        )
        self.stop_recording_button.grid(row=0, column=1, padx=(4, 0), sticky="ew")

        ctk.CTkLabel(
            sidebar,
            text="SEPARATION",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLORS["muted"],
        ).grid(row=9, column=0, padx=22, pady=(21, 7), sticky="w")
        self.separate_button = ctk.CTkButton(
            sidebar,
            text="Separate with NASS",
            command=self.start_separation,
            height=42,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.separate_button.grid(row=10, column=0, padx=22, pady=(0, 5), sticky="ew")
        self.open_output_button = ctk.CTkButton(
            sidebar,
            text="Open latest output folder",
            command=self.open_output_folder,
            height=32,
            fg_color="transparent",
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            hover_color=COLORS["surface_alt"],
            state="disabled",
        )
        self.open_output_button.grid(row=11, column=0, padx=22, pady=4, sticky="ew")
        self.stop_playback_button = ctk.CTkButton(
            sidebar,
            text="Stop playback",
            command=lambda: self.stop_playback(show_status=True),
            height=32,
            fg_color="transparent",
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            hover_color=COLORS["surface_alt"],
        )
        self.stop_playback_button.grid(row=12, column=0, padx=22, pady=4, sticky="ew")

        ctk.CTkLabel(
            sidebar,
            text="THEME",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLORS["muted"],
        ).grid(row=13, column=0, padx=22, pady=(24, 7), sticky="w")
        self.theme_selector = ctk.CTkSegmentedButton(
            sidebar,
            values=["Light", "Dark"],
            command=self.change_theme,
            selected_color=COLORS["accent"],
            selected_hover_color=COLORS["accent_hover"],
            unselected_color=COLORS["surface_alt"],
            unselected_hover_color=COLORS["border"],
            text_color=COLORS["text"],
        )
        self.theme_selector.set("Light")
        self.theme_selector.grid(row=14, column=0, padx=22, pady=(0, 20), sticky="ew")

    def _build_workspace(self) -> None:
        workspace = ctk.CTkFrame(self.root, corner_radius=0, fg_color=COLORS["background"])
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.grid_rowconfigure(3, weight=1)
        workspace.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            workspace,
            text="Separate a two-speaker mixture with NASS",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color=COLORS["text"],
        ).grid(row=0, column=0, padx=28, pady=(25, 2), sticky="w")
        ctk.CTkLabel(
            workspace,
            text=(
                "Import an audio file or record through a laptop/external microphone. "
                "Click any waveform to play from that time position."
            ),
            font=ctk.CTkFont(size=13),
            text_color=COLORS["muted"],
        ).grid(row=1, column=0, padx=28, pady=(0, 16), sticky="w")

        status_card = ctk.CTkFrame(
            workspace,
            fg_color=COLORS["surface"],
            border_width=1,
            border_color=COLORS["border"],
        )
        status_card.grid(row=2, column=0, padx=28, pady=(0, 15), sticky="ew")
        status_card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            status_card,
            textvariable=self.source_var,
            anchor="w",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLORS["text"],
        ).grid(row=0, column=0, padx=16, pady=(12, 1), sticky="ew")
        ctk.CTkLabel(
            status_card,
            textvariable=self.duration_var,
            anchor="w",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["muted"],
        ).grid(row=1, column=0, padx=16, pady=(0, 5), sticky="ew")
        ctk.CTkLabel(
            status_card,
            textvariable=self.status_var,
            anchor="w",
            justify="left",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["muted"],
            wraplength=850,
        ).grid(row=2, column=0, padx=16, pady=(0, 7), sticky="ew")
        self.progress_bar = ctk.CTkProgressBar(
            status_card,
            height=8,
            progress_color=COLORS["accent"],
            fg_color=COLORS["border"],
        )
        self.progress_bar.grid(row=3, column=0, padx=16, pady=(0, 13), sticky="ew")
        self.progress_bar.set(0)

        self.waveform_scroll = ctk.CTkScrollableFrame(
            workspace,
            fg_color="transparent",
            corner_radius=0,
        )
        self.waveform_scroll.grid(row=3, column=0, padx=(25, 18), pady=(0, 18), sticky="nsew")
        self.waveform_scroll.grid_columnconfigure(0, weight=1)

        self._add_waveform_card(
            row=0,
            key="mixture",
            title="Original mixed audio",
            description="Input mixture. Click the waveform to play from the selected time.",
        )
        self._add_waveform_card(
            row=1,
            key="speaker1",
            title="Speaker 1",
            description="First NASS speech estimate.",
        )
        self._add_waveform_card(
            row=2,
            key="speaker2",
            title="Speaker 2",
            description="Second NASS speech estimate.",
        )
        self._add_waveform_card(
            row=3,
            key="noise",
            title="Estimated noise",
            description="Residual noise predicted by NASS. This is not a third speaker.",
        )

    def _add_waveform_card(self, row: int, key: str, title: str, description: str) -> None:
        card = ctk.CTkFrame(
            self.waveform_scroll,
            fg_color=COLORS["surface"],
            border_width=1,
            border_color=COLORS["border"],
        )
        card.grid(row=row, column=0, padx=3, pady=(0, 12), sticky="ew")
        card.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(card, fg_color="transparent")
        header.grid(row=0, column=0, padx=14, pady=(11, 2), sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text=title,
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=COLORS["text"],
        ).grid(row=0, column=0, sticky="w")
        self.track_time_vars[key] = tk.StringVar(value="00:00 / 00:00")
        ctk.CTkLabel(
            header,
            textvariable=self.track_time_vars[key],
            font=ctk.CTkFont(size=11),
            text_color=COLORS["muted"],
        ).grid(row=0, column=1, padx=(12, 9), sticky="e")
        play_button = ctk.CTkButton(
            header,
            text="Play",
            width=68,
            height=27,
            command=lambda selected_key=key: self.play_track(selected_key),
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            state="disabled",
        )
        play_button.grid(row=0, column=2, sticky="e")
        self.play_buttons[key] = play_button
        ctk.CTkLabel(
            card,
            text=description,
            anchor="w",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["muted"],
        ).grid(row=1, column=0, padx=14, pady=(0, 4), sticky="ew")

        canvas = tk.Canvas(card, height=104, highlightthickness=0, cursor="hand2")
        canvas.grid(row=2, column=0, padx=14, pady=(0, 13), sticky="ew")
        canvas.bind("<Button-1>", lambda event, selected_key=key: self.on_waveform_click(selected_key, event))
        canvas.bind("<Configure>", lambda _event, selected_key=key: self.draw_waveform(selected_key))
        self.waveform_canvases[key] = canvas

    def change_theme(self, selected_theme: str) -> None:
        ctk.set_appearance_mode(selected_theme)
        self.root.after(40, self._redraw_all_waveforms)

    def _canvas_colors(self) -> tuple[str, str, str, str]:
        if ctk.get_appearance_mode().lower() == "dark":
            return "#1e1e1e", "#373737", "#71b8ff", "#d7eaff"
        return "#ffffff", "#e4e9ef", "#167ac6", "#1f2933"

    def refresh_microphones(self) -> None:
        """Populate the microphone menu with devices that accept input."""

        devices: dict[str, int] = {}
        try:
            for index, device in enumerate(sd.query_devices()):
                if int(device["max_input_channels"]) > 0:
                    name = str(device["name"]).strip()
                    label = f"{index}: {name}"
                    devices[label] = index
        except Exception as error:
            self.status_var.set(f"Could not read microphone devices: {error}")
            return
        self.microphone_devices = devices
        values = list(devices) or ["No input device found"]
        self.microphone_menu.configure(values=values)
        if self.microphone_var.get() not in devices:
            self.microphone_var.set(values[0])
        self.status_var.set(
            f"{len(devices)} input device(s) available. "
            "Choose the laptop microphone or an external microphone before recording."
        )

    def import_audio(self) -> None:
        if self.busy or self.recording:
            return
        selected = filedialog.askopenfilename(
            title="Select a mixed audio file",
            filetypes=[
                ("Audio files", "*.wav *.flac *.mp3 *.ogg *.m4a"),
                ("WAV files", "*.wav"),
                ("All files", "*.*"),
            ],
        )
        if not selected:
            return
        path = Path(selected)
        try:
            samples, sample_rate = self._load_audio(path)
        except Exception as error:
            messagebox.showerror("Audio import failed", f"Could not load this file:\n\n{error}")
            return
        self._set_mixture(samples, sample_rate, path)
        self.status_var.set("Mixed audio loaded. Press Separate with NASS when ready.")

    @staticmethod
    def _load_audio(path: Path) -> tuple[np.ndarray, int]:
        samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        mono = safe_mono(samples)
        if len(mono) == 0:
            raise ValueError("The selected file contains no audio samples.")
        return mono, int(sample_rate)

    def _set_mixture(self, samples: np.ndarray, sample_rate: int, path: Path) -> None:
        self.stop_playback(show_status=False)
        self.tracks = {
            "mixture": AudioTrack(
                key="mixture",
                label="Original mixed audio",
                samples=safe_mono(samples),
                sample_rate=int(sample_rate),
                path=path,
            )
        }
        self.source_path = path
        self.last_output_directory = None
        self.open_output_button.configure(state="disabled")
        self.source_var.set(f"Input: {path.name}")
        self.duration_var.set(
            f"Duration: {format_time(self.tracks['mixture'].duration_seconds)}  |  "
            f"Sample rate: {sample_rate:,} Hz"
        )
        self._redraw_all_waveforms()

    def start_recording(self) -> None:
        if self.busy or self.recording:
            return
        selected = self.microphone_var.get()
        device_index = self.microphone_devices.get(selected)
        if device_index is None:
            messagebox.showwarning(
                "Select a microphone",
                "Choose a valid laptop or external input microphone, then try again.",
            )
            return
        self.stop_playback(show_status=False)
        self.recording_chunks = []
        self.recording_warning = ""
        self.recording_started_at = perf_counter()

        def callback(indata: np.ndarray, _frames: int, _time, status) -> None:
            if status:
                self.recording_warning = str(status)
            with self.recording_lock:
                self.recording_chunks.append(indata[:, 0].copy())

        try:
            self.recording_stream = sd.InputStream(
                device=device_index,
                samplerate=RECORDING_SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=RECORDING_BLOCKSIZE,
                callback=callback,
            )
            self.recording_stream.start()
        except Exception as error:
            self.recording_stream = None
            messagebox.showerror("Recording failed", f"Could not start the selected microphone:\n\n{error}")
            return

        self.recording = True
        self.import_button.configure(state="disabled")
        self.start_recording_button.configure(state="disabled")
        self.stop_recording_button.configure(state="normal")
        self.separate_button.configure(state="disabled")
        self.progress_bar.start()
        self.status_var.set("Recording from the selected microphone. Speak, then press Stop.")
        self._refresh_recording_waveform()

    def _refresh_recording_waveform(self) -> None:
        if not self.recording:
            return
        with self.recording_lock:
            recent_chunks = list(self.recording_chunks[-80:])
        if recent_chunks:
            preview = np.concatenate(recent_chunks)
            self.tracks["mixture"] = AudioTrack(
                key="mixture",
                label="Live microphone recording",
                samples=preview,
                sample_rate=RECORDING_SAMPLE_RATE,
            )
            elapsed = perf_counter() - (self.recording_started_at or perf_counter())
            self.source_var.set("Recording microphone input...")
            self.duration_var.set(f"Recorded: {format_time(elapsed)}  |  Preview shows the most recent audio")
            self.draw_waveform("mixture")
        self.recording_after_id = self.root.after(120, self._refresh_recording_waveform)

    def stop_recording(self) -> None:
        if not self.recording:
            return
        self.recording = False
        if self.recording_after_id is not None:
            try:
                self.root.after_cancel(self.recording_after_id)
            except tk.TclError:
                pass
            self.recording_after_id = None
        stream = self.recording_stream
        self.recording_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        with self.recording_lock:
            chunks = list(self.recording_chunks)
        self.recording_chunks = []
        self.progress_bar.stop()
        self.progress_bar.set(0)
        self.import_button.configure(state="normal")
        self.start_recording_button.configure(state="normal")
        self.stop_recording_button.configure(state="disabled")
        self.separate_button.configure(state="normal")
        if not chunks:
            self.status_var.set("No microphone audio was captured. Try recording again.")
            self.tracks.pop("mixture", None)
            self._redraw_all_waveforms()
            return

        samples = safe_mono(np.concatenate(chunks))
        if len(samples) < int(RECORDING_SAMPLE_RATE * 0.2):
            self.status_var.set("The recording was too short. Record at least one second of speech.")
            self.tracks.pop("mixture", None)
            self._redraw_all_waveforms()
            return
        RECORDING_DIRECTORY.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        recording_path = RECORDING_DIRECTORY / f"nass_recording_{timestamp}.wav"
        sf.write(str(recording_path), samples, RECORDING_SAMPLE_RATE)
        self._set_mixture(samples, RECORDING_SAMPLE_RATE, recording_path)
        warning = f" Microphone warning: {self.recording_warning}" if self.recording_warning else ""
        self.status_var.set(
            f"Recording saved as {recording_path.name}. Press Separate with NASS when ready.{warning}"
        )

    def _nass_ready(self) -> tuple[bool, str]:
        if not NASS_PYTHON.is_file():
            return False, "NASS Python was not found. Run .\\setup_nass.ps1 first."
        if not NASS_SCRIPT.is_file():
            return False, "nass_inference.py is missing from the project folder."
        if not NASS_SOURCE.is_dir() or not NASS_CHECKPOINT.is_dir():
            return False, "NASS source or checkpoint is missing. Run .\\setup_nass.ps1 first."
        return True, ""

    def start_separation(self) -> None:
        if self.busy:
            return
        if self.recording:
            messagebox.showwarning("Stop recording first", "Stop the microphone recording before separation.")
            return
        mixture = self.tracks.get("mixture")
        if mixture is None or self.source_path is None:
            messagebox.showwarning(
                "No mixed audio",
                "Import a mixed file or make a microphone recording before running NASS.",
            )
            return
        ready, message = self._nass_ready()
        if not ready:
            messagebox.showerror("NASS setup required", message)
            return

        self.stop_playback(show_status=False)
        self._set_busy(True)
        self.status_var.set(
            "NASS is loading and separating the recording. It is CPU-heavy and can take longer than Conv-TasNet."
        )
        self.progress_bar.start()
        source_path = self.source_path
        Thread(
            target=self._separation_worker,
            args=(source_path,),
            daemon=True,
            name="NASS-separation",
        ).start()

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.import_button.configure(state=state)
        self.refresh_microphones_button.configure(state=state)
        self.microphone_menu.configure(state=state)
        self.start_recording_button.configure(state=state)
        self.separate_button.configure(state=state)
        if busy:
            self.stop_recording_button.configure(state="disabled")

    def _separation_worker(self, mixture_path: Path) -> None:
        """Run NASS in the separate compatible environment, never in the GUI thread."""

        started = perf_counter()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_directory = RESULTS_DIRECTORY / f"nass_{timestamp}"
        output_directory.mkdir(parents=True, exist_ok=True)
        command = [
            str(NASS_PYTHON),
            str(NASS_SCRIPT),
            "--input",
            str(mixture_path.resolve()),
            "--output-dir",
            str(output_directory),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=str(PROJECT_DIRECTORY),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            log_path = output_directory / "nass_console.log"
            log_path.write_text(
                (completed.stdout or "")
                + ("\nSTDERR:\n" + completed.stderr if completed.stderr else ""),
                encoding="utf-8",
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "NASS returned an unknown error.").strip()
                raise RuntimeError(f"NASS did not finish.\n\n{detail[-1800:]}\n\nLog: {log_path}")

            report_path = output_directory / "nass_inference_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not report:
                raise RuntimeError("NASS completed without an inference report.")
            result = report[0]
            outputs = {name: Path(path) for name, path in result.get("outputs", {}).items()}
            required = ("speaker1_nass.wav", "speaker2_nass.wav")
            missing = [name for name in required if not outputs.get(name, Path()).is_file()]
            if missing:
                raise RuntimeError(f"NASS completed but did not write: {', '.join(missing)}")

            loaded_tracks: dict[str, AudioTrack] = {}
            mapping = {
                "speaker1_nass.wav": ("speaker1", "Speaker 1"),
                "speaker2_nass.wav": ("speaker2", "Speaker 2"),
                "noise_nass.wav": ("noise", "Estimated noise"),
            }
            for filename, (key, label) in mapping.items():
                output_path = outputs.get(filename)
                if output_path is not None and output_path.is_file():
                    samples, sample_rate = self._load_audio(output_path)
                    loaded_tracks[key] = AudioTrack(key, label, samples, sample_rate, output_path)

            elapsed = perf_counter() - started
            inference_seconds = float(result.get("inference_seconds", 0.0))
            self._schedule_ui(
                lambda: self._separation_success(
                    output_directory,
                    loaded_tracks,
                    inference_seconds,
                    elapsed,
                )
            )
        except Exception as error:
            self._schedule_ui(lambda: self._separation_failed(str(error)))

    def _schedule_ui(self, callback: Callable[[], None]) -> None:
        try:
            self.root.after(0, callback)
        except tk.TclError:
            pass

    def _separation_success(
        self,
        output_directory: Path,
        loaded_tracks: dict[str, AudioTrack],
        inference_seconds: float,
        elapsed: float,
    ) -> None:
        self.tracks.update(loaded_tracks)
        self.last_output_directory = output_directory
        self.open_output_button.configure(state="normal")
        self._set_busy(False)
        self.progress_bar.stop()
        self.progress_bar.set(1)
        self._redraw_all_waveforms()
        self.status_var.set(
            f"NASS separation finished. Model inference: {inference_seconds:.1f} s; "
            f"complete job: {elapsed:.1f} s. Outputs were saved in {output_directory.name}."
        )
        messagebox.showinfo(
            "NASS separation complete",
            "Speaker 1, Speaker 2, and the estimated noise output are ready.\n\n"
            f"Saved in:\n{output_directory}",
        )

    def _separation_failed(self, message: str) -> None:
        self._set_busy(False)
        self.progress_bar.stop()
        self.progress_bar.set(0)
        self.status_var.set("NASS separation failed. Read the error dialog and console log for details.")
        messagebox.showerror("NASS separation failed", message)

    def open_output_folder(self) -> None:
        if self.last_output_directory is None or not self.last_output_directory.is_dir():
            messagebox.showinfo("No output yet", "Run NASS separation first to create an output folder.")
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(self.last_output_directory))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.run(["open", str(self.last_output_directory)], check=False)
            else:
                subprocess.run(["xdg-open", str(self.last_output_directory)], check=False)
        except Exception as error:
            messagebox.showerror("Could not open folder", str(error))

    def on_waveform_click(self, key: str, event) -> None:
        track = self.tracks.get(key)
        canvas = self.waveform_canvases.get(key)
        if track is None or canvas is None or track.duration_seconds <= 0:
            return
        width = max(1, canvas.winfo_width())
        position = np.clip(event.x / width, 0.0, 1.0) * track.duration_seconds
        self.play_track(key, float(position))

    def play_track(self, key: str, start_seconds: float = 0.0) -> None:
        track = self.tracks.get(key)
        if track is None or len(track.samples) == 0:
            return
        start_seconds = float(np.clip(start_seconds, 0.0, max(0.0, track.duration_seconds - 0.001)))
        start_sample = min(len(track.samples) - 1, int(start_seconds * track.sample_rate))
        try:
            self.stop_playback(show_status=False)
            sd.play(track.samples[start_sample:], track.sample_rate, blocking=False)
        except Exception as error:
            messagebox.showerror("Playback failed", f"Could not play {track.label}:\n\n{error}")
            return
        self.playing_key = key
        self.playback_started_at = perf_counter()
        self.playback_start_seconds = start_seconds
        self.status_var.set(f"Playing {track.label} from {format_time(start_seconds)}. Click a waveform to seek.")
        self._refresh_playback_cursor()

    def _refresh_playback_cursor(self) -> None:
        key = self.playing_key
        if key is None:
            return
        track = self.tracks.get(key)
        if track is None or self.playback_started_at is None:
            self.stop_playback(show_status=False)
            return
        position = self.playback_start_seconds + (perf_counter() - self.playback_started_at)
        if position >= track.duration_seconds:
            self.stop_playback(show_status=False)
            self.status_var.set(f"Finished playing {track.label}.")
            return
        self.draw_waveform(key)
        self.playback_after_id = self.root.after(45, self._refresh_playback_cursor)

    def stop_playback(self, show_status: bool = False) -> None:
        was_playing = self.playing_key is not None
        previous_key = self.playing_key
        if self.playback_after_id is not None:
            try:
                self.root.after_cancel(self.playback_after_id)
            except tk.TclError:
                pass
            self.playback_after_id = None
        try:
            sd.stop()
        except Exception:
            pass
        self.playing_key = None
        self.playback_started_at = None
        self.playback_start_seconds = 0.0
        if previous_key is not None:
            self.draw_waveform(previous_key)
        if show_status and was_playing:
            self.status_var.set("Playback stopped.")

    def current_playback_seconds(self, key: str) -> float:
        if key != self.playing_key or self.playback_started_at is None:
            return 0.0
        track = self.tracks.get(key)
        if track is None:
            return 0.0
        return min(
            track.duration_seconds,
            self.playback_start_seconds + (perf_counter() - self.playback_started_at),
        )

    def _redraw_all_waveforms(self) -> None:
        for key in self.waveform_canvases:
            self.draw_waveform(key)

    def draw_waveform(self, key: str) -> None:
        canvas = self.waveform_canvases.get(key)
        if canvas is None:
            return
        background, grid, waveform, text = self._canvas_colors()
        canvas.configure(background=background)
        canvas.delete("all")
        width = canvas.winfo_width()
        height = canvas.winfo_height()
        if width < 20 or height < 20:
            return
        middle = height / 2
        canvas.create_line(0, middle, width, middle, fill=grid, width=1)
        track = self.tracks.get(key)
        if track is None or len(track.samples) == 0:
            canvas.create_text(
                width / 2,
                height / 2,
                text="No audio available",
                fill=text,
                font=("Arial", 10),
            )
            self.track_time_vars[key].set("00:00 / 00:00")
            self.play_buttons[key].configure(state="disabled")
            return

        self.play_buttons[key].configure(state="normal")
        points = min(max(220, width * 2), len(track.samples), 3600)
        indexes = np.linspace(0, len(track.samples) - 1, int(points), dtype=np.int64)
        values = track.samples[indexes]
        peak = float(np.max(np.abs(values))) if len(values) else 0.0
        if peak > 1e-7:
            values = values / peak
        x_positions = np.linspace(0, width, len(values))
        y_positions = middle - values * (height * 0.38)
        coordinates: list[float] = []
        for x_position, y_position in zip(x_positions, y_positions):
            coordinates.extend((float(x_position), float(y_position)))
        if len(coordinates) >= 4:
            canvas.create_line(*coordinates, fill=waveform, width=1, smooth=False)

        playback_seconds = self.current_playback_seconds(key)
        if key == self.playing_key:
            cursor_x = (playback_seconds / max(track.duration_seconds, 0.001)) * width
            canvas.create_line(cursor_x, 0, cursor_x, height, fill="#e05a47", width=2)
        self.track_time_vars[key].set(
            f"{format_time(playback_seconds)} / {format_time(track.duration_seconds)}"
        )
        canvas.create_text(
            7,
            height - 7,
            anchor="sw",
            text="Click to play or seek",
            fill=text,
            font=("Arial", 9),
        )

    def on_close(self) -> None:
        self.stop_playback(show_status=False)
        if self.recording:
            self.stop_recording()
        self.root.destroy()


def main() -> None:
    ctk.set_appearance_mode("Light")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    NASSpeakerSeparationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
