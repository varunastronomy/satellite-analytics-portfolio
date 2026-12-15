# Reproducible Satellite Inference Runner

![Measured batch performance across four replay scenarios](assets/runner-cover.webp)

One versioned manifest runs Urban Form Mapping and Monthly Building Change
Monitor jobs. The runner reuses their GeoTIFF validation and model logic and
uses one artifact and receipt format for both workflows.

## Recovery proof

| Workload | Processed | Reused | Wall time | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Clean mixed batch | 4 | 0 | 27.32 s | 1298 MiB |
| After SIGTERM | 3 | 1 | 22.53 s | 1298 MiB |
| Unchanged rerun | 0 | 4 | 1.58 s | 21 MiB |
| One changed input | 1 | 3 | 7.42 s | 1292 MiB |

The clean batch completed 0.146 jobs per second on the laptop CPU.

The interrupted worker received SIGTERM after one completed cache record. The
next invocation reused the committed result and completed the remaining jobs.
Every artifact SHA-256 matched the clean run. Removing optical input from one
patch switched it to the radar model and reused the other three outputs.

[Full machine-readable proof](evidence/recovery.json)

![Looping replay of the recovery benchmark](assets/resume-replay.gif)

## Run the supplied batch

Keep all three project directories side by side. Use Python 3.12 and the two
sibling projects' supplied weights. The building example also needs Project
1's SpaceNet 7 snapshot and `runs/example-input.json`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m runner.batch samples/urban-form-only.json --out runs/urban-batch
python -m runner.batch samples/batch.json --out runs/sample-batch
python verify_recovery.py --out runs/recovery-proof
python -m unittest discover -s tests -v
```

The urban-only manifest uses the three bundled Sentinel jobs. The mixed
manifest adds Project 1’s local SpaceNet replay.

A job points to either a Sentinel-1/2 patch pair or a dated Building Change
Monitor input manifest with its baseline and new observations. File locations
are relative to the manifest that declares them. Outputs include a prediction
or alert GeoJSON, job receipts, and a batch report. A failed job returns a
diagnostic and a nonzero batch status while other jobs can complete.

## Release and cache behavior

- Each fingerprint includes input, code, weights, policy, and runtime hashes
  or versions. For a building replay, this includes the nested imagery and
  baseline inventory. Each cached artifact is verified before reuse.
- A single writer owns the batch output directory. A new result becomes
  visible through an atomic directory rename after successful export and
  input revalidation. An interruption can leave an unpublished staging
  directory. The next batch reads only committed cache entries.
- Corrupt cached results are quarantined, with a fresh run attempted for the
  same fingerprint. Unchanged jobs keep their existing results.
- Geometry checks are delegated to the workflow using that sensor. The patch
  classifier verifies CRS, sensor bands, pixel alignment and valid masks.
  Building replay verifies the time series grid, chronology and usable coverage.
- Wall-time throughput is measured by completed job, so one monthly replay
  counts as one job. Peak RSS is Linux process memory including Python,
  numerical libraries, loaded ML models and in-memory rasters.

The verified batch runs on a single Linux host. Reuse across machines depends
on matching runtime versions. The upstream building model remains a research
prototype with limited recall. The recovery benchmark tests runner behavior
independently of its scientific accuracy.

This project exercises the repeatable, auditable satellite inference workflow
in the [Bear Systems Geospatial Data Scientist
posting](https://bearsystems.in/careers/geospatial-data-scientist).
