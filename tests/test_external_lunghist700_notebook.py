from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "resnet18_external_lunghist700_clean_colab.ipynb"
LEGACY_NOTEBOOK = ROOT / "notebooks" / "resnet18_external_lunghist700_colab.ipynb"


class ExternalLungHist700NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.source = "\n".join(
            "".join(cell.get("source", [])) for cell in cls.notebook["cells"]
        )

    def test_notebook_is_locked_and_inference_only(self) -> None:
        self.assertIn("AUTHORIZE_EXTERNAL_AUDIT = False", self.source)
        self.assertIn("does_not_train_or_change_weights", self.source)
        self.assertNotIn("optimizer.step", self.source)
        self.assertNotIn("loss.backward", self.source)

    def test_clean_and_legacy_links_have_identical_notebook_content(self) -> None:
        legacy = json.loads(LEGACY_NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(self.notebook, legacy)

    def test_drive_auth_is_isolated_and_actionable(self) -> None:
        code_cells = [
            "".join(cell.get("source", []))
            for cell in self.notebook["cells"]
            if cell.get("cell_type") == "code"
        ]
        self.assertIn("drive.mount", code_cells[0])
        self.assertIn("DRIVE_AUTH_FAILED", code_cells[0])
        self.assertNotIn("git clone", code_cells[0])
        self.assertNotIn("urlretrieve", code_cells[0])
        self.assertNotIn("CHECKPOINT", code_cells[0])

    def test_every_code_cell_is_valid_python(self) -> None:
        for index, cell in enumerate(self.notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            cell_source = "".join(cell.get("source", []))
            with self.subTest(cell_index=index):
                compile(cell_source, f"notebook_cell_{index}", "exec")

    def test_notebook_uses_official_archive_and_frozen_checkpoint(self) -> None:
        self.assertIn("https://ndownloader.figshare.com/files/45206104", self.source)
        self.assertIn("82cb8790152631eba41da228522ad0ef", self.source)
        self.assertIn("538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d", self.source)

    def test_preflight_precedes_authorized_run(self) -> None:
        self.assertLess(self.source.index("--preflight-only"), self.source.index("AUTHORIZE_EXTERNAL_AUDIT = False"))
        self.assertIn("691 images / 45 patients", self.source)
        self.assertIn("The complete evaluator output is printed above", self.source)
        self.assertIn("unique_relative_path_count", self.source)

    def test_rar_extraction_uses_pinned_official_unrar_then_fallbacks(self) -> None:
        self.assertIn("https://www.rarlab.com/rar/rarlinux-x64-723.tar.gz", self.source)
        self.assertIn("759b4b6aa0d9f77131882162951193f3a0e54bf60e1d8dc4255aa308accab588", self.source)
        self.assertIn("official RARLAB unrar 7.23", self.source)
        self.assertLess(self.source.index("official RARLAB unrar 7.23"), self.source.index("'unar'"))
        self.assertIn("apt-get', 'install', '-y', '-qq', 'unar", self.source)
        self.assertIn("['unar', '-f', '-o'", self.source)
        self.assertIn("stdout=subprocess.PIPE", self.source)
        self.assertIn("Send the extractor output above to Codex", self.source)

    def test_each_extractor_attempt_cleans_partial_output(self) -> None:
        self.assertIn("Never mix files from two extractors", self.source)
        self.assertIn("shutil.rmtree(EXTRACTED)", self.source)

    def test_review_package_contains_all_required_evidence(self) -> None:
        for name in (
            "summary.json",
            "predictions.csv",
            "subgroup_metrics.csv",
            "native_26way_confusion_matrix.png",
            "restricted_lung_confusion_matrix.png",
            "seeded_review_contact_sheet.jpg",
            "hash_manifest.json",
        ):
            self.assertIn(name, self.source)


if __name__ == "__main__":
    unittest.main()
