# How many early ratings calibrate arousal for a new player?

The full multimodal model scored 1.539 participant-weighted MAE with no ratings, 1.277 with eight and 1.268 with twelve on the nine-point HABS arousal scale. All budgets use the same 341 later trials from 77 held dataset IDs. These are the archived experiment results.

[Paper](submission/REPORT.pdf) · [Eight-slide deck](submission/JURY_DECK.pdf) · [Ten-minute speaker notes](submission/JURY_SCRIPT.md)

## Run locally

From the repository root, use Python 3.12 in a virtual environment. Install the evaluator and the official local runner once.

```sh
python -m pip install -r requirements.txt 'habs-hack @ git+https://github.com/HABS-BRAIN/habs-hack@6adb1d9a4709c9887143686b8e79f259ec794527'
```

**Smoke command** (CPU, seconds)

```sh
habs run --data ./smoke --out ./out/smoke
```

Expect `smoke.json` with two synthetic queries and 13 MAEs starting at 3.0, 2.5 and 2.0. This exercises the official entry point, chronological support selection, calibration and scoring.

**Seven-configuration Day 1 reproduction command** (CPU, including new model fits)

For Linux x86-64, install the PyTorch 2.10.0 CPU wheel first, then `python -m pip install -r model/requirements.txt`. [CPU setup](model/README.md#commands) For the recording downloads, set `HABS_SOURCE_BUCKET` to the organizer-supplied bucket identifier and `HF_TOKEN` to a read token. Choose a private work directory outside this checkout with space for the 23.5 GB fixed panel and additional donor recordings, window arrays, weights and checkpoints.

```sh
OPENBLAS_NUM_THREADS=1 python reproduce.py --work /path/to/private-work --out ./out/full
```

The driver stages the inputs, generates forecasts and scores all seven configurations at budgets 0–12 into `out/full/calibration.json`. It includes waveform training. We tested the CPU evaluation and frozen-feature paths separately. The complete training run remains unverified. Each participant contributes one mean absolute error per budget.

Table 2 reports a separate verified replay of the full model with 54-lead EEGPT and the physiological ridge. It carries each of the 13 Day 1 rating budgets forward to 1,247 Day 2 trials from 31 held IDs and 65 Day 3 trials from three held IDs. The command above regenerates Day 1. The bundled replay aggregates supply Table 2 and the cross-day slide figure. [Cross-day results](benchmark/cross-day-full-results.json)

## Inputs

Pass the local or organizer-mounted dataset root to `habs run --data`. The judge reads `labels_train.csv` and recordings under `PREPROCESSED/P<id>/P<id>_day-1_task-emotion-video_multimodal.bdf`. The four-panel layout also works, with the same files under `earlier_calibration/`, `replay/`, `replay_remainder/` and `unallocated/`. The judge verifies the ratings and 99 Day 1 recording hashes for `HABSteam/multimodal-eeg-emotion` revision `3fea05994e17494a4da6b1d50ad7b7e8d4cdb096`. Local evaluation needs no Hugging Face credentials. [SHA-256 manifest](benchmark/benchmark.json)

To stage the four panels from a configured read-only source, set `HABS_SOURCE_BUCKET` and `HF_TOKEN` and run `python -m benchmark.stage --out /path/to/official-habs`.

For a training-free run, use `habs run --data /path/to/official-habs --out ./out/replay`. Raw inputs alone reproduce the physiological ridge. The output marks curves copied from archived aggregates as `reported_only`. For checkpoint replay, place the multimodal and EEGPT results trees under `replay/portable/` and `replay/montage/` inside the input directory. For the matched metadata, ECG and six-lead EEG fits, supply `replay/clip.npz`, `replay/ecg-features/` and `replay/reve.npz`. These private derived files are separate from the raw mirror. [Model regeneration](model/README.md) · [Verification record](VERIFICATION.md)

## Rebuild the paper and slides

Rebuild both PDFs with `cd submission && latexmk -xelatex REPORT.tex JURY_DECK.tex`. The figure source reads the archived aggregate curves under `benchmark/`. Run `python figures/make_figures.py --font-dir /path/to/cmu-ttf` from `submission/` with Matplotlib and the CMU Sans Serif TrueType fonts to regenerate the artwork.
