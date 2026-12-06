# How many ratings does a new player need?

Ten-minute recording script. Aim for about 125 words per minute, with brief pauses at the bracketed cues. Advance at each timecode. The references are for the jury.

## 0:00–0:58 · 1. How many ratings does a new player need?

Imagine playing a game with an EEG headset for the first time. After a difficult round, the game could offer a break if your arousal stayed high. After a quiet stretch, it could bring the pace back up. You would still play with your usual controls. Arousal would be an extra input for pacing.

For that to work, we need an estimate of how activated this particular player feels. Calibration takes time, and every sensor adds setup. We asked how many early self-ratings improve the estimate, how much hardware we need, and whether someone can come back another day and reuse their calibration. We tested those questions in the HABS viewing study.

## 0:58–2:10 · 2. HABS recordings and benchmark subset

HABS is a lab study in which participants watched short videos selected to evoke emotions. The dataset manuscript describes three hundred and eighty-three people and two hundred and fifty-two clips. HABS recorded scalp EEG alongside heart activity, skin conductance, breathing, and eye tracking. After each clip, participants rated how pleasant it was and how activated they felt, on a scale from one to nine.

We used the preprocessed emotion-video recordings. We excluded the unprocessed Curated files and the resting-state and artefact sessions from the reported fits and evaluations. When I say calibration, I mean the player's early ratings after watching videos.

We started the Day 1 benchmark with ninety-nine recordings. We required valid clip markers, a complete signal window, an arousal rating, and usable EEG, ECG, and skin conductance. That gave us three thousand one hundred and fifty-five eligible trials from ninety-two IDs before the evaluation splits.

## 2:10–3:28 · 3. Day 1 tests new IDs and new clips

A model can learn to recognize a clip if the same video appears during training and testing. Gerster and colleagues showed this on the FACED dataset. Our question is what transfers to a new person and new content, so each of twenty folds excludes both the test participant IDs and the test clips from model fitting.

[Point from the calibration sequence to the later test trials.]

For each test ID, we reveal the first zero to twelve ratings in chronological order. Those ratings come from other clips. At every rating count we score the same three hundred and forty-one later trials, from seventy-seven IDs and one hundred and forty-six different clips. HABS allows one person to have more than one ID, so our split is defined by recorded ID. All scored trials follow the twelfth eligible calibration clip.

Our accuracy target was less than one point of mean absolute error. If a player says eight and the model predicts six, the error is two points. We average within each ID first so everyone has equal weight.

## 3:28–4:44 · 4. Four ways to estimate arousal

The simplest setup uses clip tags, theme text, and the player's early ratings. We then compare two additions to that same starting model. One uses heart rate and heartbeat variability from a single ECG lead. The other uses a frozen REVE representation from six EEG leads.

The full model begins with the expected range of ratings for the clip and updates it with the player’s feedback. A waveform branch uses eighteen EEG leads, heart activity, skin conductance, and breathing. It compares the start and end of the same video trial. A final correction uses frozen REVE and Timestral features. We also tested EEGPT corrections using eighteen or fifty-four electrodes on top of that pipeline.

The full pipeline differs from the smaller setups in both its inputs and its model. A gap between their curves reflects those differences together. The two small sensor additions share the metadata model, which makes their effects easier to compare.

## 4:44–6:06 · 5. Arousal error across rating budgets

[Trace the green curve from left to right, then point to the lower panel.]

The green line shows the full multimodal model. With no ratings, its average error is about one point five four. Two ratings bring it down to one point three eight. With twelve, it reaches about one point two seven. The biggest early drop is between one and two ratings. Later the line falls more slowly, and the error sometimes rises when we reveal another rating. That is why we show every budget.

The three smaller setups are close together. At twelve ratings, they are all around one point four. Adding either sensor to the shared metadata model changed the average error by less than two hundredths of a point at every budget. The paper includes the ridge control and the EEGPT variants on the same held trials.

The dashed line is our one-point target. All the group averages stay above it. The lower panel shows how much individual errors vary. Even as the average comes down, the spread across people stays substantial.

## 6:06–7:25 · 6. Group gains and individual reliability

[Point to the zero line and the shaded band.]

This figure compares every budget with zero ratings. Below zero means lower error. For two ratings, the whole confidence interval falls below zero. This is the first group improvement we can detect after accounting for all twelve comparisons. At twelve ratings, the group is about a quarter point better than it was at zero.

Across budgets, between nineteen and twenty-eight of the seventy-seven held IDs averaged under one point of error. The group curve tells us when we can measure an average improvement. An individual stopping rule needs evidence about that player.

We also tested whether a wider EEG headset would help. The fifty-four-lead EEGPT correction lowered the point estimate slightly compared with eighteen leads every time ratings were available. Each paired confidence interval included zero. Choosing which leads a practical headset should keep calls for a dedicated study.

## 7:25–8:36 · 7. Does Day 1 calibration carry over?

[Point to the Day 2 line, then to the Day 3 sample size.]

Now suppose the same player returns. We kept each player's held-out fold model and used only their Day 1 self-ratings to personalize the forecasts. On the return day, we took new clip-window signals. We used the later ratings only to measure error. Some return-day clips were familiar, so the day-to-day curves reflect differences in clips and in who came back.

On Day 2, the full model with fifty-four-lead EEGPT scored between one point six two and one point seven zero across the budgets on thirty-one held IDs. It beat the simpler ridge at every rating count. The confidence intervals for the added effect of Day 1 ratings all included zero. Day 3 had only three returning IDs, so treat that curve as descriptive.

## 8:36–10:00 · 8. A short calibration is still an open goal

We found that early ratings helped the group on Day 1, with pooled error above our one-point target at every budget. Day 2 supports using the stronger model. Whether the old ratings add value that day remains open.

For returning players, I would compare carrying over Day 1 calibration, adding a short resting baseline before play, and asking for a few fresh ratings. We would keep the model and the scored clips fixed and measure the time cost alongside prediction error.

I would select practical electrode layouts using only the training folds, as motivated by Zheng and Lu's reduced-channel work. In a playtest we would compare fixed rating budgets with a rule that asks for another rating when the model is uncertain. We would score from the first round after calibration and track unwanted pacing changes.

We used Codex to run and verify many combinations. The repository recorded four hundred and ninety pull requests across experiments, tooling, and the submission.

[Pause before the closing sentence.]

The next test is whether a simpler headset and a short calibration can help an individual player soon enough to matter.

## References for the jury

- HABS NeuroAI Team (2026). *A large EEG dataset with ECG, skin conductance, respiration, gaze and pupillometry for emotion decoding*. Dataset technical report, Human Augmented Brain Systems. [Manuscript](https://github.com/HABS-BRAIN/habs-hackathon-template/blob/c1fef43c2073c90a3eb84d23d8d12936b13e293e/docs/Dataset_Paper.pdf)
- Human Augmented Brain Systems (2026). *Multimodal EEG, physiology and eye-tracking during emotional video viewing*. Hugging Face dataset, revision `3fea059`. [Release](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion/tree/3fea05994e17494a4da6b1d50ad7b7e8d4cdb096)
- Gerster et al. (2026). *Stimulus identity rather than emotion drives EEG classification on the FACED dataset*. bioRxiv. [Paper](https://doi.org/10.64898/2026.06.12.731889)
- Cherti et al. (2023). *Reproducible scaling laws for contrastive language-image learning*. CVPR. [Paper](https://doi.org/10.1109/CVPR52729.2023.00276)
- El Ouahidi et al. (2025). *REVE: A foundation model for EEG — adapting to any setup with large-scale pretraining on 25,000 subjects*. NeurIPS 38. [Paper](https://doi.org/10.52202/085713-0760)
- Petralia et al. (2026). *Timestral*. arXiv:2610.37585. [Paper](https://arxiv.org/abs/2610.37585)
- Wang et al. (2024). *EEGPT: Pretrained transformer for universal and reliable representation of EEG signals*. NeurIPS 37. [Paper](https://doi.org/10.52202/079017-1239)
- Zheng and Lu (2015). *Investigating critical frequency bands and channels for EEG-based emotion recognition with deep neural networks*. IEEE Transactions on Autonomous Mental Development 7(3), 162–175. [Paper](https://doi.org/10.1109/TAMD.2015.2431497)
- Bhosale et al. (2022). *Calibration free meta learning based approach for subject independent EEG emotion recognition*. Biomedical Signal Processing and Control 72, 103289. [Paper](https://doi.org/10.1016/j.bspc.2021.103289)
- Kong et al. (2026). *Video–time priors for EEG–fNIRS emotion regression on familiar videos*. arXiv:2610.03618v2. [Paper](https://arxiv.org/abs/2610.03618v2)
- Parnandi and Gutierrez-Osuna (2015). *A comparative study of game mechanics and control laws for an adaptive physiological game*. Journal on Multimodal User Interfaces 9, 31–42. [Paper](https://doi.org/10.1007/s12193-014-0159-y)

[Study paper](REPORT.pdf) · [Study code and verification](https://github.com/art-test-stack/habs-few-shot-arousal)
