# Urban Form Mapping with Sentinel-1 and Sentinel-2

![Paired satellite chips and city-held-out results](assets/urban-form-cover.webp)

A CPU classifier maps paired satellite patches to 17 Local Climate Zones.
It compares radar, optical, and sensor fusion under a whole-city holdout.
Each inference records the sensors used, its score, a confidence-based
review decision, and a WGS84 patch footprint.

## Independent-city benchmark

The experiment used 33,792 paired patches, with 24,576 train patches across 39 cities, 3,611 validation patches across 4 cities, 5,605 test patches across 6 cities.

| Mode | Accuracy | Macro-F1 | Coverage | Accuracy on retained patches |
| --- | ---: | ---: | ---: | ---: |
| Radar | 45.8% | 0.351 | 75.3% | 52.7% |
| Optical | 60.2% | 0.442 | 78.1% | 68.6% |
| Fusion | 62.8% | 0.492 | 81.0% | 69.4% |

Each mode uses the same sampled patches and split. The uncertainty policy
fits a temperature on four separate validation cities and sets its confidence
threshold to retain approximately 75% of validation patches. Test coverage
and retained-patch accuracy are measured at that locked threshold.

[Machine-readable metrics and class confusions](evidence/metrics.json) ·
[Per-patch test results](evidence/test_predictions.csv) ·
[Source range hashes](evidence/sources.json)

## Missing optical imagery

![Held-out city chips with fused and radar-only decisions](assets/sensor-fallback-replay.gif)

The fallback experiment withholds Sentinel-2 on every test patch and
routes the same Sentinel-1 imagery through the radar model. Accuracy fell by 16.9 percentage points from fusion to radar-only. The code also
uses the radar route when an otherwise valid optical raster has incomplete
coverage. Missing radar can be handled by the separate optical model.
Malformed bands, CRS and alignment raise errors. If no sensor has a fully
valid patch, the workflow returns an error. Scores below the selected
threshold retain top candidates and send the patch for review.

## Run a real patch

Use Python 3.12 with scikit-learn 1.8.0, the version used to produce the
trained model. The sample rasters are included. The local project includes
the weights under `evidence/`. For a GitHub clone, download `urban-form.joblib` from the
[model release](https://github.com/varunastronomy/bear-systems-satellite-portfolio/releases/tag/v0.1.0)
and place it in `evidence/`. Its SHA-256 is recorded in the benchmark metrics.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m lcz.infer --s1 samples/guangzhou-s1.tif --s2 samples/guangzhou-s2.tif --output runs/fused
python -m lcz.infer --s1 samples/guangzhou-s1.tif --output runs/radar-only
python -m unittest discover -s tests -v
```

Inputs are 32×32, co-registered So2Sat patches with eight Sentinel-1 bands
and ten Sentinel-2 integer reflectance bands scaled by 10,000. The outputs
are `prediction.json` and `patch.geojson`. Load joblib weights from a trusted
source.

## Reproduce training

```bash
python fetch.py data
python -m lcz.prepare data
python -m lcz.benchmark data/features.npz runs/benchmark
python make_samples.py
python make_visuals.py --evidence runs/benchmark
```

- **Data.** A pinned 1.395 GB subset of the So2Sat TACO archive. The fetch
  script uses 176 HTTP ranges and validates byte bounds and lengths before
  publishing each range. It records SHA-256 checksums for the range and catalog
  files. Training windows come from the publisher's training cities.
  Calibration and testing partition the publisher's independent-city halves
  by city. Each city belongs to exactly one split in this benchmark.
- **Features.** Optical reflectance, NDVI, NDWI, NDBI and EVI, plus radar
  intensity, complex-signal power, polarization ratio and a covariance-derived
  coherence feature. Each channel has robust summaries and patch texture.
- **Model.** Three independently fitted, class-weighted Extra Trees models
  use radar, optical, and concatenated features. Model selection and confidence
  thresholds use calibration cities. The held-out comparison reports macro-F1
  across the 17 labels, accuracy, confusion matrices, and per-class support.
- **Limits.** The evaluation uses benchmark patches and geography shifts
  between cities. Tail classes have low support in some cities. The missing
  optical test omits an entire sensor and does not simulate the effects of
  undetected cloud or spectral distortion. Real mapping requires compatible
  preprocessing and validation in the target city.

[Data and sample attribution](DATA_LICENSE.md)
