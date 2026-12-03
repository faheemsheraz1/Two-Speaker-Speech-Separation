"""Small deterministic checks for the shared evaluation metric and manifests.

Run with:
    .\\.venv\\Scripts\\python.exe -m unittest .\\test_comparison_benchmark.py
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from comparison_benchmark import (
    ManifestCase,
    permutation_invariant_si_sdr,
    read_manifest,
    score_two_speaker_estimates,
    write_manifest,
)


class ComparisonBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        generator = torch.Generator().manual_seed(42)
        self.source1 = torch.randn(8000, generator=generator)
        self.source2 = torch.randn(8000, generator=generator)
        self.mixture = self.source1 + self.source2

    def test_permutation_invariant_metric_accepts_swapped_outputs(self) -> None:
        score, assignment, individual = permutation_invariant_si_sdr(
            self.source2, self.source1, self.source1, self.source2
        )
        self.assertEqual(assignment, (2, 1))
        self.assertGreater(score, 80.0)
        self.assertTrue(all(value > 80.0 for value in individual))

    def test_separation_improves_over_mixture_when_estimates_are_references(self) -> None:
        result = score_two_speaker_estimates(
            self.mixture, self.source1, self.source2, self.source1, self.source2
        )
        self.assertEqual(result["sample_count"], 8000)
        self.assertGreater(result["pi_si_sdri_db"], 50.0)

    def test_manifest_round_trip_uses_required_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            source_paths = []
            for name in ("mixture.wav", "s1.wav", "s2.wav"):
                path = directory / name
                path.write_bytes(b"placeholder")
                source_paths.append(path)
            output = write_manifest(
                [
                    ManifestCase(
                        case_id="clean_example",
                        condition="clean",
                        mixture_path=str(source_paths[0]),
                        source1_path=str(source_paths[1]),
                        source2_path=str(source_paths[2]),
                    )
                ],
                directory / "manifest.csv",
            )
            with output.open(newline="", encoding="utf-8") as file:
                self.assertEqual(next(csv.DictReader(file))["condition"], "clean")
            restored = read_manifest(output)
            self.assertEqual(restored[0].case_id, "clean_example")


if __name__ == "__main__":
    unittest.main()
