import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from sentrix_features import FeatureUnavailable

from log_semantics import LogSemantics, Projection
from minilm_snapshot import verify


class LogRuntimeTests(unittest.TestCase):
    def test_busy_encoder_returns_a_status_without_reading_loki(self):
        telemetry = Mock()
        semantics = LogSemantics(telemetry)
        with semantics.lock, self.assertRaisesRegex(FeatureUnavailable, 'LOG_SEMANTICS_LOADING'):
            semantics.analyse(1, 'sentrix', None, 30)
        telemetry.reader.assert_not_called()

    def test_missing_model_is_detected_before_each_baseline_query(self):
        telemetry = Mock()
        telemetry.config = {'1': {'namespace': 'sentrix', 'baselineStart': '2026-01-01T00:00:00Z',
                                  'baselineEnd': '2026-01-01T00:10:00Z'}}
        factory = Mock(side_effect=FeatureUnavailable('LOG_MODEL_NOT_AVAILABLE'))
        for _ in range(2):
            with self.assertRaisesRegex(FeatureUnavailable, 'LOG_MODEL_NOT_AVAILABLE'):
                LogSemantics(telemetry, encoder_factory=factory).baseline(1)
        telemetry.reader.assert_not_called()

    def test_corrupt_and_missing_snapshots_fail_closed(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            with self.assertRaises(FileNotFoundError):
                verify(folder)
            (folder / 'model.safetensors').write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'pinned revision'):
                verify(folder)

    def test_three_baseline_sentences_still_have_two_real_coordinates(self):
        with patch.dict('sys.modules', {'umap': Mock()}):
            vectors = np.eye(3)
            projection = Projection(vectors)
            self.assertEqual(projection.kind, 'pca')
            self.assertEqual(projection(vectors).shape, (3, 2))
