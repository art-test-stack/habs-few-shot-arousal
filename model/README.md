# Regenerating the arousal forecasts

The model takes the first 0–12 eligible arousal ratings from an unseen participant and predicts ratings on later, unseen clips. Each budget scores the same 341 queries. The four named panels, their 99 Day 1 BDFs, label file, trial digest and 20 joint holdouts are pinned in [`benchmark/benchmark.json`](../benchmark/benchmark.json). The portable replay, comparison models and all required donor-stage source are included here.

## Model stages

| Stage | What it produces |
| --- | --- |
| `inputs` | Verifies all four recording panels and labels against the pinned file digests. Writes recording provenance, label provenance and the fixed fold roster into private work. |
| `reve`, `timestral` | Uses the same 9.5-second EEG window, six leads and 200 Hz per-trial normalization. Frozen encoders pool early, middle and late tokens to produce 1,536 and 1,152 features, respectively. Archives include four panel checkpoints and trial-order digests. |
| `donors`, `extra-reve`, `extra-timestral` | Verifies and streams 152 additional Day 1 recordings from the approved mirror. Checks their file sizes and digests against the official revision. Encodes the resulting donor windows with the original frozen checkpoints. |
| `waveforms`, `onset`, `end` | Constructs the original 128 Hz, 9.5-second archive. Stages the first and last four seconds separately. |
| `semantic` | Rebuilds the semantic and ordinal predictor from official stimulus metadata, frozen CLIP theme vectors and legal donors. All 20 completed folds feed the portable stage. |
| `portable` | Fits a waveform residual on the onset and terminal windows. Adjusts the semantic median for elapsed time, endpoints and rating format. Adds a support-centered REVE–Timestral correction. Three inner donor folds select the penalty and choose between variance and restricted PLS projections. The latter was selected in seven historical outer folds. [Portable model](replay_best_arousal.py) |
| `cold`, `matched`, `encoder` | Rebuilds cold support forecasts, held-donor offset forecasts and nested EEG selection respectively. The 60 nested blocks provide donor residuals for EEGPT. |
| `sparse`, `montage` | Applies frozen EEGPT to eight patches from the first four seconds. The 54-lead arm preserves the original 18-lead reference and reads the remaining 36 leads from native BDFs. Includes random-weight and shuffled-electrode controls. [18 leads](eegpt_arousal.py) · [54 leads](eegpt_montage_arousal.py) |

## Commands

The repository-level reproduction command stages the inputs and runs these stages in order. To run individual stages, use Python 3.12 and the packages in [`model/requirements.txt`](requirements.txt). The historical portable CPU run used PyTorch 2.10.0+cpu and scikit-learn 1.8.0. On Linux, install the CPU wheel first.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r model/requirements.txt
```

Set `DATA`, `WORK`, and `ASSETS` to absolute paths. `DATA` holds the verified mirror panels produced by `python -m benchmark.stage --out "$DATA"`. `WORK` is a private directory outside the data mount and repository. It contains checkpoints, forecasts, intermediate windows and donor receipts. `ASSETS` holds local snapshots of the following public checkpoints. The model weights, executable REVE modules and tokenizers are checked before use.

```sh
hf download laion/CLIP-ViT-B-32-laion2B-s34B-b79K config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json --revision 1a25a446712ba5ee05982a381eed697ef9b435cf --local-dir "$ASSETS/clip"
hf download brain-bzh/reve-base config.json model.safetensors configuration_reve.py modeling_reve.py --revision 33841986f6cc1438d9dcdbca5a2137d60f6007d9 --local-dir "$ASSETS/reve"
hf download brain-bzh/reve-positions config.json model.safetensors configuration_bank.py position_bank.py --revision befa5b57a455b77cf302daf610c2e9ed8140bace --local-dir "$ASSETS/positions"
hf download mistralai/Timestral-28M config.json model.safetensors --revision 49b26409ac87b5935539a5d8ffe7f397b720db47 --local-dir "$ASSETS/timestral"
hf download braindecode/eegpt-pretrained model.safetensors --revision 219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e --local-dir "$ASSETS/eegpt"
```

Run the following loop for the portable model and both EEGPT montages. The `donors` stage accesses the pinned HABS repository for metadata and retrieves recording bytes from the read-only source selected by `HABS_SOURCE_BUCKET`, using `HF_TOKEN` for authentication. Use `--resume` after interruption. A single `portable --smoke` invocation rebuilds replay fold 1 after the full semantic run. `--print-command` shows the exact underlying stage command.

```sh
for stage in inputs reve timestral donors extra-reve extra-timestral waveforms onset end semantic portable cold matched encoder sparse montage; do
  python model/regenerate.py "$stage" --data-dir "$DATA" --work-dir "$WORK" --assets-dir "$ASSETS" --resume || exit 1
done
python -m benchmark --data "$DATA" --generated-replay-dir "$WORK/replay" --out "$OUT"
```

The `results.sha256` beside a completed private run identifies the locally generated report. Its fold entries identify the individual forecast files. The scorer reconstructs the fixed query roster and checks the published curves. To verify an original archive byte for byte, use the archived-replay scorer described in the repository README. Rebuilt provenance JSON, library versions and floating-point kernels can change checkpoint digests.
