from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import shape

from lcz.features import sensor_features
from lcz.infer import predict


class FixedModel:
    def predict_proba(self, features):
        probabilities = np.full(17, 0.01)
        probabilities[7] = 0.84
        return np.tile(probabilities, (len(features), 1))


BUNDLE = {"models": {mode: FixedModel() for mode in ("radar", "optical", "fusion")},
          "policy": {mode: {"temperature": 1, "cutoff": 0.65} for mode in
                     ("radar", "optical", "fusion")}}


class PatchTests(unittest.TestCase):
    def test_both_sensors_and_missing_optical_route_differently(self):
        s1 = Path("samples/guangzhou-s1.tif")
        s2 = Path("samples/guangzhou-s2.tif")
        paired, _ = predict(BUNDLE, s1, s2)
        missing, layer = predict(BUNDLE, s1, None)
        self.assertEqual(paired["mode"], "fusion")
        self.assertEqual(missing["mode"], "radar")
        self.assertEqual(missing["sentinel_2"], "missing")
        self.assertEqual(missing["class_code"], "8")
        self.assertTrue(shape(layer["features"][0]["geometry"]).is_valid)

    def test_masked_optical_routes_to_radar_and_shifted_grid_fails(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "optical.tif"
            src = Path("samples/guangzhou-s2.tif")
            with rasterio.open(src) as data:
                profile = data.profile
                profile.update(interleave="band")
                contents = data.read()
            with rasterio.open(target, "w", **profile) as dst:
                dst.write(contents)
                dst.write_mask(np.zeros((32, 32), dtype=np.uint8))
            result, _ = predict(BUNDLE, Path("samples/guangzhou-s1.tif"), target)
            self.assertEqual(result["mode"], "radar")
            self.assertEqual(result["sentinel_2"], "incomplete_coverage")
            profile["transform"] = from_origin(0, 0, 10, 10)
            with rasterio.open(target, "w", **profile) as dst:
                dst.write(contents)
            with self.assertRaisesRegex(ValueError, "align"):
                predict(BUNDLE, Path("samples/guangzhou-s1.tif"), target)

    def test_feature_contract_rejects_wrong_bands(self):
        with self.assertRaises(ValueError):
            sensor_features(np.zeros((7, 32, 32)), "s1")

    def test_no_sensor_fails(self):
        with self.assertRaisesRegex(ValueError, "No fully observed"):
            predict(BUNDLE, None, None)


if __name__ == "__main__":
    unittest.main()
