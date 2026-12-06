"""Test a small waveform model for arousal deviations beyond stimulus context."""

import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss
from finetune_arousal import emit
from frozen_sensor_arousal import trial_digest
from raw_habs_windows import CHANNELS, load_panel
from benchmark.recordings import checksum as file_hash
ALIGNED = "raw_waveform_residual"
EPOCHS = 8
BATCH = 96
CORRECTION = .5
LEARNING_RATE = .002


class WaveformRegressor(nn.Sequential):
    def __init__(self, *, input_components=1):
        channels = len(CHANNELS)
        super().__init__(nn.Conv1d(channels * input_components, channels * 2, kernel_size=17, stride=8, padding=8,
                                   groups=channels),
                         nn.GELU(), nn.Conv1d(channels * 2, 24, kernel_size=1), nn.GELU(),
                         nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(96, 1), nn.Flatten(start_dim=0))


class ChangeRegressor(WaveformRegressor):
    def forward(self, values):
        early, late = values.chunk(2, dim=-1)
        return super().forward(late) - super().forward(early)


def normalized_inputs(signals, valid, fit, held, reference_samples=None, normalization=None):
    if normalization is None:
        quantiles = []
        for channel in range(signals.shape[1]):
            observed = signals[fit[valid[fit, channel]], channel, :reference_samples:8]
            if not observed.size:
                raise ValueError(f"The training fold has no usable channel {CHANNELS[channel]}.")
            quantiles.append(np.quantile(observed, (.25, .5, .75)))
        lower, center, upper = np.asarray(quantiles, dtype=np.float32).T
        spread = np.maximum(upper - lower, np.float32(1e-3))
    else:
        center, spread = (value.numpy() for value in normalization)
        if (center.shape != (signals.shape[1],) or spread.shape != center.shape
                or not np.isfinite(center).all() or not np.isfinite(spread).all() or (spread <= 0).any()):
            raise ValueError("The initialization lacks finite training normalization for the input channels.")
    output = []
    for rows in (fit, held):
        x = (signals[rows] - center[None, :, None]) / spread[None, :, None]
        np.clip(x, -8., 8., out=x)
        x[~valid[rows]] = 0.
        output.append(torch.from_numpy(x))
    return *output, torch.from_numpy(center.copy()), torch.from_numpy(spread)


def training_residuals(rows, ratings):
    clip = ratings.groupby("clip")["arousal"].agg(["sum", "size"]).reindex(rows["clip"])
    keys = pd.MultiIndex.from_frame(rows[["participant", "clip"]])
    own = ratings.groupby(["participant", "clip"])["arousal"].agg(["sum", "size"]).reindex(keys).fillna(0.)
    count = clip["size"].to_numpy() - own["size"].to_numpy()
    if (count <= 0).any() or not np.isfinite(count).all():
        raise ValueError("Each waveform target needs a peer rating from its training clip.")
    peers = (clip["sum"].to_numpy() - own["sum"].to_numpy()) / count
    return rows["arousal"].to_numpy() - peers


def shuffled_residuals(values, rows, seed):
    rng = np.random.default_rng(seed)
    result = values.copy()
    changed = 0
    for ix in rows.groupby("clip", sort=False).indices.values():
        if len(ix) > 1:
            ordered = rng.permutation(ix)
            result[ordered] = values[np.roll(ordered, 1)]
            changed += len(ix)
    return result, changed


def train_model(train, ratings, seed, panel, fold, arm):
    torch.manual_seed(seed)
    model = ChangeRegressor()
    optim = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    y = torch.from_numpy(np.asarray(ratings, dtype=np.float32))
    history = []
    for epoch in range(1, EPOCHS + 1):
        loss_sum = 0.
        for rows in torch.randperm(len(train)).split(BATCH):
            optim.zero_grad(set_to_none=True)
            loss = smooth_l1_loss(model(train[rows]), y[rows])
            loss.backward()
            optim.step()
            loss_sum += loss.item() * len(rows)
        loss = loss_sum / len(train)
        if not np.isfinite(loss):
            raise ValueError("Non-finite waveform loss.")
        history.append(loss)
        emit("raw_waveform_epoch", panel=panel, fold=fold, arm=arm, epoch=epoch, training_loss=loss)
    return model.state_dict(), history


def model_predictions(state, values, model_type=WaveformRegressor, point_readout=None):
    model = model_type().eval()
    model.load_state_dict(state)
    with torch.inference_mode():
        predictions = torch.cat([model(batch) for batch in values.split(BATCH)])
        if point_readout is not None:
            predictions = point_readout(predictions)
        return predictions.numpy()


def verified_panel(root, manifest, panel):
    name = panel["panel"].iloc[0]
    spec = manifest["panels"][name]
    saved = root / f"{name}.npz"
    if file_hash(saved) != spec["sha256"] or spec["identity"]["trial_sha256"] != trial_digest(panel):
        raise ValueError(f"The verified raw archive changed for {name}.")
    return load_panel(saved, spec["identity"])


def matched_onset_archive(onset_path, late):
    onset = json.loads(onset_path.read_text())
    early, final = onset["configuration"], late["configuration"]
    shared = ("dataset", "bucket", "revision", "window_seconds", "sample_rate", "channels",
              "labels_sha256", "recordings_provenance_sha256")
    if (any(early[key] != final[key] for key in shared) or early["window_seconds"] != 4
            or early["window_alignment"] != "clip_onset" or final["window_alignment"] != "clip_end"
            or final["onset_manifest_sha256"] != file_hash(onset_path)):
        raise ValueError("The waveform change model needs the verified matched four-second windows.")
    return onset
