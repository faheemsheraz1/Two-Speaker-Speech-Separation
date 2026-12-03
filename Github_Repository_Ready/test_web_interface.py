"""Fast checks for the local browser interface without loading audio models.

Run with:
    .\\.venv\\Scripts\\python.exe -m unittest .\\test_web_interface.py
"""

from __future__ import annotations

import unittest
from pathlib import Path

import torch

from web_interface import LocalSeparationService, app


class WebInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_home_page_is_served(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Compare separation quality", response.data)
        self.assertIn(b"Conv-TasNet", response.data)
        self.assertIn(b"SepFormer", response.data)
        self.assertIn(b"NASS", response.data)
        self.assertIn(b'data-api-url="/api/evaluate"', response.data)
        self.assertIn(b'id="results" hidden', response.data)
        self.assertIn(b'class="side-panel"', response.data)
        self.assertIn(b'id="explain-panel"', response.data)
        self.assertIn(b'data-theme-choice="light"', response.data)
        self.assertIn(b'data-theme-choice="dark"', response.data)
        self.assertIn(b'id="mixture-preview"', response.data)
        self.assertIn(b'id="mixture-audio"', response.data)

    def test_theme_choice_is_persisted_in_browser_storage(self) -> None:
        script = (Path(__file__).resolve().parent / "static" / "app.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("two-speaker-lab-theme", script)
        self.assertIn("localStorage.setItem", script)

    def test_browser_script_has_preview_and_score_comparison_components(self) -> None:
        script = (Path(__file__).resolve().parent / "static" / "app.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("URL.createObjectURL", script)
        self.assertIn("Individual PI-SI-SDRi by model", script)
        self.assertIn("pi_si_sdri_db", script)

    def test_no_reference_diagnostics_are_computed_from_estimated_tracks(self) -> None:
        speaker1 = torch.tensor([1.0, 0.0, -1.0, 0.0])
        speaker2 = torch.tensor([0.0, 1.0, 0.0, -1.0])
        diagnostics = LocalSeparationService._no_reference_diagnostics(
            speaker1 + speaker2, [speaker1, speaker2]
        )
        self.assertGreater(diagnostics["mixture_consistency_snr_db"], 80.0)
        self.assertAlmostEqual(diagnostics["output_similarity_abs"], 0.0, places=5)
        self.assertAlmostEqual(diagnostics["energy_difference_db"], 0.0, places=5)

    def test_health_endpoint_is_available(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")

    def test_missing_upload_shows_an_explanation(self) -> None:
        response = self.client.post("/", data={"models": "convtasnet"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Select a Mixture audio file", response.data)

    def test_single_page_api_returns_json_error_for_missing_upload(self) -> None:
        response = self.client.post("/api/evaluate", data={"models": "convtasnet"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Select a Mixture audio file", response.json["error"])

    def test_invalid_result_path_is_not_served(self) -> None:
        response = self.client.get("/results/not-a-job/anything.wav")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
