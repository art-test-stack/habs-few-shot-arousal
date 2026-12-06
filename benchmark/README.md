# Fixed arousal benchmark

The four Day 1 panels come from the approved HABS mirror. For optional staging, set `HABS_SOURCE_BUCKET` to the organizer-supplied identifier and `HF_TOKEN` to a read token. A judge with mounted inputs can go straight to the evaluator command below. Staging downloads 99 BDFs totaling about 23.5 GB, verifies them against the pinned source manifest, and makes a shared labels file available in each panel directory. Run from the repository root with Python 3.12 and the packages in `requirements.txt`.

```bash
python -m benchmark.stage --out "$HABS_DATA"
OPENBLAS_NUM_THREADS=1 python -m benchmark --data "$HABS_DATA" --out "$RESULTS"
```

The evaluator rebuilds 20 joint participant-and-clip holdouts. It scores the same 341 later queries from 77 held participants at every budget from 0 through 12. Concordance uses 793 eligible pairs of distinct clips with different ratings. MAE averages within participants before averaging across them.

## Archived checkpoint replay

The physiological ridge fits directly from the verified recordings. Put any available private artifacts in the following paths under `$HABS_DATA/replay` to score additional configurations.

| Path relative to `replay` | Input |
| --- | --- |
| `portable/<panel>/fold_<n>/best-arousal.json` | portable multimodal forecasts |
| `montage/<panel>/fold_<n>/eegpt-montage-arousal.json` | 18- and 54-lead EEGPT forecasts |
| `clip.npz` | frozen CLIP stimulus text for the three low-sensor configurations |
| `ecg-features/manifest.json` and the recording files named by the manifest | ECG for the one-lead comparison |
| `reve.npz` | Original frozen six-lead REVE features for the six-lead EEG comparison |

Providing a checkpoint directory requires all 20 folds for that configuration. Archived replay checks the original file hashes and verifies the held roster and clip mask before scoring. The one-lead and six-lead heads fit on the original nested donor partitions.

## Regenerated inputs

Use the local LAION CLIP snapshot at revision `1a25a446712ba5ee05982a381eed697ef9b435cf`. The loader checks the safetensors, model config, and tokenizer file hashes. Install PyTorch and Transformers in the regeneration environment.

```bash
python -m model.regenerate reve --data-dir "$HABS_DATA" --work-dir "$MODEL_WORK" --assets-dir "$MODEL_ASSETS"
OPENBLAS_NUM_THREADS=1 python -m benchmark.prepare \
  --data "$HABS_DATA" --clip-model "$CLIP_MODEL_DIR" --out "$RESULTS" \
  --reve "$MODEL_WORK/replay/reve.npz"
```

The command calculates the current ECG from the verified BDF windows and runs the frozen text model on official clip metadata. Omit `--reve` for the metadata and one-lead ECG arms. Generate the six-lead REVE features with the model regeneration command. `--cache-dir` writes the regenerated CLIP and current ECG arrays to a private directory. The regenerated portable and montage checkpoints can be supplied to either evaluator command using `--generated-replay-dir "$MODEL_WORK/replay"`. That directory must contain the local report digest and matching per-fold checkpoint digests.

## Aggregate output

`calibration.json` includes the seven-configuration table and identifies each curve as scored, regenerated, or reported only. A reported-only curve comes from the bundled aggregate references. The evaluator checks the scored curves against the published metrics and uses four-decimal tolerance for regenerated floating-point outputs. Paired intervals use 10,000 resampled held participants. The reliability audit distinguishes participant MAE strictly below one point from prediction error at most one point. Its chronological half check uses people with at least four later queries.

[Input manifest](benchmark.json) · [Main aggregate](reference-results.json) · [Low-sensor aggregate](reference-modality.json) · [Multimodal variance](calibration-variance.json)
