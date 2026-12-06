"""Matched EEG–EDA covariance and peripheral features for lag selection."""

import numpy as np
from scipy.signal import welch
from arousal_baseline import BANDS
from benchmark.recordings import conductance as uV_to_uS
WINDOW_SECONDS = 2
EEG_ANCHORS = 5
MAX_EDA_LAG_SECONDS = 3
EDA_CONTROL_ORDER = (2, 4, 1, 0, 3)


def _windows(signal, rate, count):
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or not np.isfinite(rate) or rate < 1:
        return None

    width = round(WINDOW_SECONDS * rate)
    starts = [round(second * rate) for second in range(count)]
    if starts[-1] + width > signal.size:
        return None

    windows = np.stack([signal[start:start + width] for start in starts])
    if not np.isfinite(windows).all():
        return None
    return windows


def _relative_band_power(windows, rate):
    frequencies, power = welch(windows, fs=rate, nperseg=windows.shape[1])
    band_power = np.column_stack([
        power[:, (frequencies >= low) & (frequencies < high)].sum(axis=1)
        for low, high in BANDS
    ])
    if not np.isfinite(band_power).all():
        return None

    total = band_power.sum(axis=1, keepdims=True)
    usable_power = (total > 0) & (np.ptp(windows, axis=1, keepdims=True) > 0)
    return np.divide(band_power, total, out=np.zeros_like(band_power), where=usable_power)


def lag_bank_features(signals, rates, eeg_channels):
    """Return peripheral dynamics, 0–3 s covariances, then three shuffled controls.

    Two-second EEG windows begin at seconds 0–4 and EDA windows at seconds
    0–7. Peripheral dynamics are the four centered calibrated EDA means for
    the nonoverlapping windows beginning at seconds 0, 2, 4 and 6. Each
    covariance vector is ordered by EEG channel, then theta, alpha and beta.
    Each delayed control permutes the same five EDA values as its true lag.
    Return None when required samples are missing or invalid.
    """
    eeg_power = []
    for name in eeg_channels:
        rate = rates.get(name, np.nan)
        if rate < 2 * BANDS[-1][1]:
            return None
        windows = _windows(signals.get(name), rate, EEG_ANCHORS)
        if windows is None:
            return None
        band_power = _relative_band_power(windows, rate)
        if band_power is None:
            return None
        eeg_power.append(band_power)

    eda_windows = _windows(
        signals.get("GSR"), rates.get("GSR", np.nan), EEG_ANCHORS + MAX_EDA_LAG_SECONDS
    )
    if not eeg_power or eda_windows is None:
        return None

    eeg = np.concatenate(eeg_power, axis=1)
    eeg -= eeg.mean(axis=0)
    eda = uV_to_uS(eda_windows).mean(axis=1)
    peripheral = eda[::WINDOW_SECONDS]
    peripheral_dynamics = peripheral - peripheral.mean()

    lagged_eda = np.stack([
        eda[lag:lag + EEG_ANCHORS] for lag in range(MAX_EDA_LAG_SECONDS + 1)
    ])
    control_eda = lagged_eda[1:, EDA_CONTROL_ORDER]
    candidates = np.concatenate((lagged_eda, control_eda), axis=0)
    candidates -= candidates.mean(axis=1, keepdims=True)
    covariance = candidates @ eeg / EEG_ANCHORS
    return peripheral_dynamics, *covariance
