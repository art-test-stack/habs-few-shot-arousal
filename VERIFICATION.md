# Verification

We checked the seven configurations against the [fixed benchmark manifest](benchmark/benchmark.json), [main results](benchmark/reference-results.json) and [sensor comparisons](benchmark/reference-modality.json).

## Raw recordings and holdouts

We streamed the 99 Day 1 BDFs and verified their SHA-256 values and the labels against the pinned mirror manifest. The recording reader rebuilt 3,155 eligible trials from 92 dataset IDs and 239 clips. The ordered trial digest was `6a8d7bb443025e33a72d22ea65ec37f8601dc8c53e272f095e90e2d5c10b436c`.

The evaluator rebuilt all 20 joint holdouts, covering 77 scored IDs, 341 later queries from 146 clips, and 793 ranking pairs. The fold checks compared the held rows and donor exclusions with the fixed split manifest. Independently selecting the first twelve legal support rows reproduced the query order. Changing each hidden rating suffix and the query targets left the physiological ridge's prefix forecasts unchanged at every budget.

## Table 1

At eight visible ratings, every row agrees with the archived result to three decimals for MAE and two decimals for concordance percent.

| Configuration | MAE | Concordance | Verification |
| --- | ---: | ---: | --- |
| Ridge on physiological summaries | 2.090 | 51.13% | Regenerated from the verified recordings |
| Clip metadata | 1.410 | 72.02% | Regenerated with pinned CLIP |
| Clip metadata + one-lead ECG | 1.406 | 72.61% | Regenerated with current-clip ECG measurements |
| Clip metadata + six-lead EEG | 1.410 | 71.58% | Regenerated with frozen six-lead REVE |
| Full multimodal model | 1.277 | 74.93% | Reported only |
| Full model + 18-lead EEGPT | 1.286 | 73.11% | Reported only |
| Full model + 54-lead EEGPT | 1.273 | 73.44% | Reported only |

All seven archived curves cover every budget from 0 to 12. We refit the physiological ridge on the regenerated roster, measured one-lead ECG at the verified clip onsets, and ran frozen CLIP and REVE inference on CPU. The four regenerated curves match the archive at three decimals for MAE and two decimals for concordance percent at every budget. The largest absolute MAE difference is `3.32e-8` points. The largest absolute concordance difference is `2.23e-16` on the 0–1 scale.

The full multimodal and two EEGPT curves were compared with the archived aggregates at every budget. The full-model and montage forecast checkpoints were unavailable, so these three configurations remain reported only. The verification used frozen encoders and CPU fits for the ridge and low-sensor arms.

Packaged feature extraction on one verified Day 1 BDF produced REVE and Timestral arrays with 25 trials and 1,536 and 1,152 features per trial, respectively. The REVE array matched the streamed array bit for bit. On two real clips, the 18- and 54-lead EEGPT paths used identical referenced inputs on their shared leads and both returned finite 96-dimensional projections. Final multimodal and EEGPT forecast regeneration remains unverified.

## Uncertainty and individual reliability

An independent analysis agreed with the bundled multimodal MAEs to six decimals at all 13 budgets. At two ratings it reported 72.45% concordance, while the bundled result rounds to 72.44%. Concordance agreed at two decimal places at every other budget.

The archived simultaneous contrast first excludes zero at two ratings (−0.160 points, 95% interval [−0.293, −0.026]). At eight ratings it is −0.262 points [−0.395, −0.128]. The paired participant bootstrap holds the benchmark and forecasts fixed. It measures variation over the sampled held IDs. The pointwise comparisons among nonzero budgets are exploratory, and these intervals do not account for model selection across experiments or transfer to a new cohort. We checked the archived contrasts without recomputing the full-model bootstrap.

The individual reliability analysis reports 19, 25, 27, and 24 of 77 IDs with individual MAE below one at 0, 6, 8, and 12 ratings, respectively. With six ratings, 4 of the 47 IDs with at least four later queries were below one in both chronological halves. The regenerated roster reproduces the latter denominator of 47 IDs and 285 queries. The short held sequences limit what the half-window counts say about reliability for a new ID.

## Runner and report

The local HABS runner at revision `6adb1d9a4709c9887143686b8e79f259ec794527` ran `habs run --data ./smoke --out ./out/smoke` with Python 3.12. The synthetic episode yielded two queries and MAEs of 3.0 at zero ratings, 2.5 at one, and 2.0 at each subsequent budget. The same entry point read one verified real BDF, then rejected the incomplete input with the expected missing-98-recordings error and kept no outputs.

The full-size raw input check streamed recordings through the production reader, then ran the fold evaluator on the rebuilt roster. The full collection exceeded available disk space.

The report rebuilt with `latexmk -xelatex REPORT.tex` using the supplied figures. The final TeX log had no unresolved references or citations. All five pages were inspected visually and rendered identically to the supplied PDF.
