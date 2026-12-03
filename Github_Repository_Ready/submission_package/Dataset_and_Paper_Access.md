# Dataset and Paper Access

## Primary research paper

Luo, Y. and Mesgarani, N. (2019). Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 27(8), 1256-1266.

- DOI: https://doi.org/10.1109/TASLP.2019.2915167
- IEEE page: https://ieeexplore.ieee.org/document/8707065

The project uses the paper as the primary research study because the fast baseline is TorchAudio's pretrained Conv-TasNet model.

## Supporting papers

- Cosentino et al. (2020), LibriMix: An Open-Source Dataset for Generalizable Speech Separation: https://arxiv.org/abs/2005.11262
- Subakan, Ravanelli, Cornell, Grondin, and Bronzi (2023), Exploring Self-Attention Mechanisms for Speech Separation: https://doi.org/10.1109/TASLP.2023.3282097
- Zhang et al. (2024), Noise-Aware Speech Separation with Contrastive Learning: https://doi.org/10.1109/ICASSP48485.2024.10448214
- NASS code and released checkpoint: https://github.com/TzuchengChang/NASS

## Dataset source

Use the official public LibriMix project:

- Repository and generation instructions: https://github.com/JorisCos/LibriMix
- TorchAudio Conv-TasNet model documentation: https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX.html

LibriMix is generated from public source material and supports two-speaker, 8 kHz, clean and noisy mixture layouts. Do not submit personally identifiable meeting recordings or restricted material as evaluation data.

## Generating Libri2Mix

The official repository documents the generator and its source data. On an environment with SoX and the required shell tools, use the repository's documented commands:

    git clone https://github.com/JorisCos/LibriMix
    cd LibriMix
    ./generate_librimix.sh <storage-directory>

The official default generates both Libri2Mix and Libri3Mix at multiple sample rates and can require hundreds of gigabytes. Review its README and configure the generator for the needed two-speaker, 8 kHz, min-mode test data before downloading. The generator uses a Unix-style shell and SoX; Windows users can follow the repository's Windows guidance or use a suitable Linux/WSL environment.

The project benchmark expects an 8 kHz two-speaker test layout similar to:

    <Libri2Mix>/wav8k/min/test/
      mix_clean/
      mix_both/
      s1/
      s2/
      noise/

Build a held-out manifest before benchmark execution:

    .\.venv\Scripts\python.exe .\comparison_benchmark.py manifest --librimix-root D:\datasets\Libri2Mix --subset min --split test --conditions clean noisy --limit-per-condition 50 --seed 2026 --output .\evaluation_manifest.csv

Then run all three models with the same manifest:

    .\.venv\Scripts\python.exe .\comparison_benchmark.py benchmark --manifest .\evaluation_manifest.csv --output-dir .\benchmark_results --models convtasnet sepformer nass --device cpu

The included ten-case local pilot provides implementation evidence only. It is not a replacement for a larger held-out official Libri2Mix evaluation.

