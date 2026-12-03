# Two-Speaker Speech Separation: Comparative Study

This project implements the final proposal as two connected parts:

1. `FastSpeakerSeparation.py` is the desktop demonstration. It retains the existing file/microphone input, waveform, seek/playback, light/dark theme, progress display, and saved two-speaker output workflow.
2. `comparison_benchmark.py` is the research pipeline. It evaluates the same held-out two-speaker mixtures with pretrained Conv-TasNet, SepFormer, and NASS; writes objective scores, inference time, output audio, and an empty listening-check form.

The benchmark is intentionally separate from the GUI. NASS needs an older official SpeechBrain/PyTorch stack, while the desktop app uses the current project environment. Separating environments prevents a model installation from breaking the app.

## Project files

| File | Purpose |
| --- | --- |
| `FastSpeakerSeparation.py` | Existing user-facing GUI and fast Conv-TasNet demo. |
| `NASSpeakerSeparation.py` | Standalone NASS desktop GUI; it delegates model inference to the isolated NASS environment. |
| `web_interface.py` | Local browser interface for uploading one mixture, selecting models, listening, and optional scoring. |
| `comparison_benchmark.py` | Held-out manifest creation, three-model evaluation, metrics, timing, CSV/JSON reports. |
| `nass_inference.py` | CPU inference adapter for the released NASS Libri2Mix checkpoint; saves two speech outputs plus noise. |
| `setup_nass.ps1` | Downloads the official NASS source/checkpoint and creates an isolated Python 3.10 environment. |
| `setup_sepformer.py` | Downloads the official 8-kHz SepFormer inference files and prepares the local model directory. |
| `TwoSpkrSegmentation.py` | Earlier experimental desktop GUI; retained for project history. |
| `MossFormer2SpeakerSeparation.py` | Earlier MossFormer2 desktop GUI; retained separately from the final three-model comparison. |
| `test_comparison_benchmark.py` | Deterministic checks for metric permutation handling and manifest validation. |
| `requirements.txt` | Dependencies for the GUI, Conv-TasNet, SepFormer, and benchmark. |
| `requirements-nass.txt` | Pinned non-PyTorch dependencies for NASS's isolated environment. |

## 1. Main environment and desktop demonstration

Use Python 3.12 on Windows for the main environment. Create the virtual environment after cloning or extracting the project:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\FastSpeakerSeparation.py
```

The first Conv-TasNet run downloads its official checkpoint into `model_cache`. The model files and virtual environments are not included in the repository.

### One-time SepFormer model setup

To use SepFormer in the web interface or benchmark, download its official pretrained Libri2Mix checkpoint after installing the main requirements:

```powershell
.\.venv\Scripts\python.exe .\setup_sepformer.py
```

The script downloads the inference files, including the approximately 113 MB mask network, from [SpeechBrain's model repository](https://huggingface.co/speechbrain/sepformer-libri2mix). It places them in the directory expected by the project and adds the small Windows compatibility file. Run it once on each new computer.

## Local web interface

For a simple demonstration and one-recording comparison, start the local web interface:

```powershell
.\.venv\Scripts\python.exe .\web_interface.py
```

Open `http://127.0.0.1:7860` in a browser. Choose the mixed recording and any of Conv-TasNet, SepFormer, and NASS. The page provides an in-browser player for the mixed input before separation. Upload both clean reference tracks when you want the page to calculate true PI-SI-SDRi; afterward it displays each selected model's PI-SI-SDRi together in a comparison strip, as well as in the individual model cards. Without references, it instead shows clearly labelled no-reference self-checks: gain-aligned mixture consistency, output similarity, and output energy difference. These diagnostics help inspect real recordings but are not a substitute for PI-SI-SDRi. The page also provides playback and downloadable WAV files. This is a true single-page workflow: it runs through the local API and shows results below the form without reloading or navigating away. The header provides persistent Dark and Windows-inspired Light themes. The page uses the same benchmark adapters, runs locally, and writes each job beneath `web_results`.

### Where SepFormer is implemented

The `SepFormerAdapter` class in `comparison_benchmark.py` loads the local 8-kHz checkpoint from `pretrained_models/SepformerSeparation-51d06fc1f2df5fc9d4df723b87c605df`. Both the command-line benchmark and `web_interface.py` reuse that same adapter, so SepFormer is not a separate test-only implementation.

### Separate NASS desktop GUI

After completing the NASS setup below, start the standalone desktop application with:

    .\.venv\Scripts\python.exe .\NASSpeakerSeparation.py

The GUI supports imported audio, laptop or external microphone recording, live and saved waveforms, click-to-seek playback, light/dark themes, output saving, and an extra estimated-noise output. It uses `.nass_venv` only for NASS inference, so it does not alter the web interface or the main application environment.

The earlier `TwoSpkrSegmentation.py` and `MossFormer2SpeakerSeparation.py` are retained for reference; they are not the three-model benchmark. The optional MossFormer2 application additionally requires the [ClearVoice runtime and model](https://github.com/modelscope/ClearerVoice-Studio/tree/main/clearvoice) in a compatible environment.

## 2. NASS setup

NASS is the noise-aware model described in the supporting Zhang et al. paper. Its released checkpoint was built with an older stack, so install Python 3.10 and use a separate environment:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_nass.ps1
```

The script downloads the official [NASS source](https://github.com/TzuchengChang/NASS) and [released Libri2Mix checkpoint](https://github.com/TzuchengChang/NASS/releases/tag/Pretrained_Model). The checkpoint archive is about 323 MB. NASS uses two estimated speech channels and a residual noise channel; the comparative metric uses the two speech channels only.

Quick one-file validation (replace the placeholder with the path to a WAV file on your computer):

```powershell
.\.nass_venv\Scripts\python.exe .\nass_inference.py `
  --input "D:\path\to\mixture.wav" `
  --output-dir .\nass_output
```

## 3. Evaluation data and manifest

Use held-out two-speaker data from the official [LibriMix project](https://github.com/JorisCos/LibriMix). The proposal uses Libri2Mix: two clean speech references (`s1`, `s2`) and either a clean mixture (`mix_clean`) or a noisy mixture (`mix_both`). Do not evaluate with clips used to tune the code.

The standard 8-kHz layout expected by the script is:

```text
<Libri2Mix>/wav8k/min/test/
  mix_clean/   s1/   s2/
  mix_both/    noise/
```

Create a deterministic 50-clean/50-noisy held-out manifest before any model run:

```powershell
.\.venv\Scripts\python.exe .\comparison_benchmark.py manifest `
  --librimix-root D:\datasets\Libri2Mix `
  --subset min --split test `
  --conditions clean noisy --limit-per-condition 50 --seed 2026 `
  --output .\evaluation_manifest.csv
```

The command also writes `evaluation_manifest_eda.json` with the exact count, duration, sample-rate, and channel summary. Keep both files with the report.

For a small smoke test only, if you have separately prepared the local example folders, they can make a ten-case manifest. The repository does not include these audio files:

```powershell
.\.venv\Scripts\python.exe .\comparison_benchmark.py manifest `
  --local-clean-root .\test_samples\mini_librimix `
  --local-noisy-root .\test_samples\dave_rir `
  --output .\pilot_manifest.csv
```

Those local clips are a pilot sanity check, not a substitute for the final Libri2Mix held-out set.

## 4. Run the fair three-model comparison

```powershell
.\.venv\Scripts\python.exe .\comparison_benchmark.py benchmark `
  --manifest .\evaluation_manifest.csv `
  --output-dir .\benchmark_results `
  --models convtasnet sepformer nass --device cpu
```

On the same machine, every selected model receives exactly the same CSV manifest. Preprocessing and file I/O are excluded from the reported timing; `inference_seconds` and `real_time_factor` reflect the model separation pass. On a CPU, SepFormer and NASS are expected to be substantially slower than Conv-TasNet.

Outputs include:

```text
benchmark_results/
  per_case_results.csv                 # every model and held-out mixture
  per_case_results.json
  summary_by_model_and_condition.csv   # clean/noisy reported separately
  group_results_summary.md             # paste-ready table of group-run results
  listening_check_template.csv         # intentionally blank ratings/notes
  experiment_metadata.json             # machine, model list, metric definition
  audio/<model>/<case_id>/              # separated WAVs for listening
  nass_console.log                     # NASS diagnostic log, when selected
```

The objective metric is **permutation-invariant SI-SDR improvement (PI-SI-SDRi)** in dB:

1. score both possible output-to-reference speaker assignments;
2. retain the better mean SI-SDR assignment;
3. subtract the mean mixture SI-SDR baseline.

This prevents arbitrary output-channel order from changing the score. The report must label these values as **group-run results**. Values reported by Zhang et al. (2024) or supporting papers must remain separately cited paper results, not merged into our CSV.

## 5. Validation checks

```powershell
.\.venv\Scripts\python.exe -m unittest .\test_comparison_benchmark.py
```

A successful smoke run should show non-silent WAVs for each model and create one clean/noisy row per selected model. For final reporting, do a brief human listening pass and fill in `listening_check_template.csv` rather than assigning ratings automatically.

## Research paper, dataset, and group

The primary paper is Luo and Mesgarani, “Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation” (2019), [DOI 10.1109/TASLP.2019.2915167](https://doi.org/10.1109/TASLP.2019.2915167). The public dataset is [LibriMix](https://github.com/JorisCos/LibriMix). The submission folder contains the report, slides, paper and dataset access guide, and the group's measured pilot summary.

Group members: Muhammad Faheem, Shamsa Tariq Raja, and Muhammad Waqas.

## Scope and limits

This implementation meets the proposal's offline two-speaker separation, clean/noisy evaluation, timing, output-saving, and desktop-demo scope. It does not claim real-time microphone streaming, speaker diarization, or exact reproduction of the NASS paper. Overlap, reverberation, microphone noise, and unknown speakers can still reduce separation quality; report those limitations alongside the clean/noisy results.
