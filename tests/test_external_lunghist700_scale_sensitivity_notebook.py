from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "resnet18_external_lunghist700_scale_sensitivity_v2_colab.ipynb"


class ExternalScaleSensitivityNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.source = "\n".join(
            "".join(cell.get("source", [])) for cell in cls.notebook["cells"]
        )

    def test_notebook_is_locked_and_inference_only(self) -> None:
        self.assertIn("AUTHORIZE_SCALE_SENSITIVITY_AUDIT = False", self.source)
        self.assertIn("FROZEN_LUNGHIST700_SCALE_V2", self.source)
        self.assertNotIn("optimizer.step", self.source)
        self.assertNotIn("loss.backward", self.source)

    def test_every_code_cell_is_valid_python(self) -> None:
        for index, cell in enumerate(self.notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            with self.subTest(cell_index=index):
                compile("".join(cell.get("source", [])), f"cell_{index}", "exec")

    def test_hash_locked_inputs_and_separate_output(self) -> None:
        self.assertIn(
            "538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d",
            self.source,
        )
        self.assertIn(
            "cdb9c26051c0cf178aa63545186f14550f8943181d56703ac7e4212123f83745",
            self.source,
        )
        self.assertIn(
            "1854e54c82e1ce16be2b43787035f80bdc488e302bd29fba7063bb533dfb728c",
            self.source,
        )
        self.assertIn("resnet18_external_lunghist700_scale_sensitivity_v2", self.source)

    def test_preflight_precedes_authorized_full_run(self) -> None:
        self.assertLess(
            self.source.index("--preflight-only"),
            self.source.index("AUTHORIZE_SCALE_SENSITIVITY_AUDIT = False"),
        )
        self.assertIn("4 frozen variants; no inference started", self.source)

    def test_review_package_keeps_nested_manifest_artifacts(self) -> None:
        self.assertIn("predictions_all_variants.csv", self.source)
        self.assertIn("patient_cluster_bootstrap.csv", self.source)
        self.assertIn("seeded_variant_review_contact_sheet.jpg", self.source)
        self.assertIn("arcname=item['name']", self.source)


if __name__ == "__main__":
    unittest.main()
