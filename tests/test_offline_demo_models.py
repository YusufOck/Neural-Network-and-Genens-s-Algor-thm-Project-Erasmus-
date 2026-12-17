"""Model identity and metric isolation for the offline two-checkpoint demonstration."""
import hashlib
import importlib.util
import json
from pathlib import Path

import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('offline_demo_models',ROOT/'NNGA_Demo/demo.py')
demo=importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class OfflineModelTests(unittest.TestCase):
    def test_default_and_recorded_metrics_match_each_checkpoint(self):
        profiles=demo.load_json(demo.BASE/'config/model_profiles.json')
        self.assertEqual(profiles['default_model'],demo.DEFAULT_MODEL)
        self.assertEqual(demo.DEFAULT_MODEL,'robust')
        original=demo.recorded_metrics('original');robust=demo.recorded_metrics('robust')
        source=json.loads((ROOT/'research/model_results/resnet18_controlled_robustness_internal_v1/robust/variants/clean/metrics.json').read_text())
        self.assertAlmostEqual(original['leaf_metrics']['accuracy'],0.9964615384615385)
        self.assertEqual(robust['leaf_metrics'],{k:v for k,v in source['leaf'].items() if k!='per_class'})
        self.assertEqual(robust['checkpoint_sha256'],profiles['models']['robust']['checkpoint_sha256'])
        self.assertEqual(robust['class_names'],original['class_names'])
        self.assertIsNone(robust['loss'])  # Never borrow the original test loss.

    def test_wrong_checkpoint_cannot_be_loaded_as_another_model(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);weight=base/'original.pth'
            weight.write_bytes(b'original-checkpoint-placeholder')
            profile={'label':'Original','weights_file':weight.name,'checkpoint_sha256':demo.sha(weight)}
            with patch.object(demo,'BASE',base),patch.object(demo,'model_profile',return_value=profile):
                self.assertEqual(demo.verified_weight('original'),weight)
                profile['label']='Robust';profile['checkpoint_sha256']='0'*64
                with self.assertRaisesRegex(ValueError,'Wrong checkpoint SHA-256 for Robust'):
                    demo.verified_weight('robust')

    def test_missing_model_explains_download_without_falling_back(self):
        with tempfile.TemporaryDirectory() as folder:
            profile={'label':'Robust ResNet18','weights_file':'model/best_model_robust.pth',
                     'drive_path':'MyDrive/expected/robust/best_model.pth'}
            with patch.object(demo,'BASE',Path(folder)),patch.object(demo,'model_profile',return_value=profile):
                with self.assertRaises(FileNotFoundError) as error:demo.verified_weight('robust')
            self.assertIn('MyDrive/expected/robust/best_model.pth',str(error.exception))
            self.assertIn('best_model_robust.pth',str(error.exception))

    def test_modified_metric_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);path=base/'metrics.json';path.write_text('{"accuracy":1}')
            profile={'metrics_file':path.name,'metrics_sha256':'0'*64}
            with patch.object(demo,'BASE',base),patch.object(demo,'model_profile',return_value=profile):
                with self.assertRaisesRegex(ValueError,'Recorded metrics hash mismatch'):
                    demo.recorded_metrics('robust')


if __name__=='__main__':unittest.main()
