# Satellite analytics portfolio

Two Python projects developed for the [Bear Systems Geospatial Data Scientist role](https://bearsystems.in/careers/geospatial-data-scientist).

| Project | What you can run |
| --- | --- |
| [Urban Form Mapping with Sentinel-1 and Sentinel-2](02-urban-form-mapping/) | Classify a georeferenced patch with both sensors or use the radar fallback, with a whole-city holdout benchmark. |
| [Reproducible Satellite Inference Runner](03-satellite-inference-runner/) | Replay a batch, reuse verified outputs, and reprocess only changed inputs. |

## Run the included Sentinel batch

Use Python 3.12. Download [the trained model](https://github.com/varunastronomy/bear-systems-satellite-portfolio/releases/download/v0.1.0/urban-form.joblib)
to `02-urban-form-mapping/evidence/urban-form.joblib`. Its SHA-256 is recorded
in the [benchmark metrics](02-urban-form-mapping/evidence/metrics.json).

```bash
cd 03-satellite-inference-runner
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m runner.batch samples/urban-form-only.json --out runs/urban-batch
```

The repository includes sample GeoTIFFs, per-city and per-class metrics,
a measured mixed-workflow recovery report, and looping previews.
