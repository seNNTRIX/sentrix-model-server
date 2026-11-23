import json
from pathlib import Path
import tempfile
import unittest

import lightgbm as lgb
import numpy as np
import pandas as pd

import calibrate

MODEL_DIR=Path(__file__).resolve().parents[2]/'sentrix-ml/experiments/20261028-re2ob-v2-freeze'


class CalibrateTests(unittest.TestCase):
    def test_threshold_is_95th_percentile_of_normal_window_scores(self):
        manifest=json.loads((MODEL_DIR/'frozen.json').read_text())
        cols=manifest['detection']['features']
        rng=np.random.default_rng(0)
        table=pd.DataFrame(rng.normal(size=(200,len(cols))),columns=cols)
        table['target']=[0]*150+[1]*50
        table['meta_case_id']=[f'c{i%10}' for i in range(200)]
        with tempfile.TemporaryDirectory() as folder:
            src=Path(folder)/'detection.parquet';out=Path(folder)/'calibration.json'
            table.to_parquet(src)
            calibrate.main(src,out,MODEL_DIR)
            result=json.loads(out.read_text())
        scores=lgb.Booster(model_file=str(MODEL_DIR/'models/detector_lgbm.txt')).predict(table.loc[table.target==0,cols],num_threads=1)
        self.assertAlmostEqual(result['threshold'],float(np.quantile(scores,0.95)))
        self.assertEqual(result['detector_sha256'],manifest['detection']['model_sha256'])
        self.assertEqual(result['source']['n_normal_windows'],150)


if __name__=='__main__':
    unittest.main()
