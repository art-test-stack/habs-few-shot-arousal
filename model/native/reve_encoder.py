"""Extract frozen REVE Base features from the HABS arousal trial windows."""

from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly


class ReveEncoder:
    """Encode EEG arrays in the channel order given at construction."""

    sample_rate = 200
    patch_size = 200
    patch_overlap = 20
    embedding_width = 512

    def __init__(self, model_dir, positions_dir, channel_names):
        import torch
        from transformers import AutoModel

        self.channel_names = tuple(channel_names)
        if not self.channel_names or len(set(self.channel_names)) != len(self.channel_names):
            raise ValueError("Provide a nonempty sequence of unique EEG channel names.")

        model_dir = Path(model_dir).resolve(strict=True)
        positions_dir = Path(positions_dir).resolve(strict=True)
        if not model_dir.is_dir() or not positions_dir.is_dir():
            raise ValueError("Provide local REVE Base and position-bank snapshot directories.")

        # The caller provides the reviewed snapshots, including their Transformers Python modules.
        self._torch = torch
        bank = AutoModel.from_pretrained(
            str(positions_dir), local_files_only=True, trust_remote_code=True, use_safetensors=True
        ).to("cpu").eval()
        known_channels = set(bank.get_all_positions())
        unknown_channels = [name for name in self.channel_names if name not in known_channels]
        if unknown_channels:
            raise ValueError(f"REVE has no positions for these channels: {unknown_channels}")
        with torch.inference_mode():
            self._positions = bank(list(self.channel_names))
        if self._positions.shape != (len(self.channel_names), 3) or not torch.isfinite(self._positions).all():
            raise ValueError("Expected one finite xyz position per EEG channel, in input order.")

        self._model = AutoModel.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=True, use_safetensors=True
        ).to("cpu").eval()
        self._model.requires_grad_(False)
        if (self._model.patch_size, self._model.overlap_size, self._model.embed_dim) != (
            self.patch_size, self.patch_overlap, self.embedding_width
        ):
            raise ValueError("Expected REVE Base with 200-sample patches, 20-sample overlap and 512 features.")

    def encode_trial(self, signals, rates):
        """Return one extra summary using the trial arrays already read by the baseline."""
        return (self.encode_normalized(self.prepare_trial(signals, rates)),)

    def prepare_trial(self, signals, rates):
        """Resample and normalize the ordered EEG in the shared trial window."""
        native_rate = rates[self.channel_names[0]]
        if any(rates[name] != native_rate for name in self.channel_names[1:]):
            raise ValueError("All EEG channels in a trial must share one native sample rate.")
        signal = np.stack([signals[name] for name in self.channel_names])
        return self._normalize(signal, native_rate)

    def encode(self, signal, native_rate):
        """Return concatenated early, middle and late means from a single CPU forward pass."""
        return self.encode_normalized(self._normalize(signal, native_rate))

    def _normalize(self, signal, native_rate):
        signal = np.asarray(signal, dtype=np.float64)
        if signal.ndim != 2 or signal.shape[0] != len(self.channel_names) or not signal.size:
            raise ValueError("Expected a nonempty EEG matrix with shape (channels, samples).")
        if not np.isfinite(signal).all() or not np.isfinite(native_rate) or native_rate <= 0:
            raise ValueError("EEG and its positive sample rate must be finite.")
        if np.any(signal.max(axis=-1) == signal.min(axis=-1)):
            raise ValueError("Expected nonconstant EEG in each channel before REVE normalization.")

        if native_rate != self.sample_rate:
            ratio = Fraction(self.sample_rate / float(native_rate)).limit_denominator(1000)
            if not ratio.numerator:
                raise ValueError("The native sample rate exceeds the resampler's supported range.")
            signal = resample_poly(signal, ratio.numerator, ratio.denominator, axis=-1)

        mean = signal.mean(axis=-1, keepdims=True)
        spread = signal.std(axis=-1, keepdims=True)
        if not np.isfinite(mean).all() or not np.isfinite(spread).all() or (spread <= 0).any():
            raise ValueError("REVE normalization needs a finite mean and positive standard deviation per channel.")
        return np.clip((signal - mean) / spread, -15, 15)

    def encode_normalized(self, normalized):
        """Encode the 200 Hz EEG returned by trial normalization."""
        patch_step = self.patch_size - self.patch_overlap
        patch_count = 1 + (normalized.shape[1] - self.patch_size) // patch_step
        if patch_count < 3:
            raise ValueError("Expected enough EEG samples for at least three REVE patches.")

        torch = self._torch
        inputs = torch.from_numpy(normalized.astype(np.float32)).unsqueeze(0)
        with torch.inference_mode():
            tokens = self._model(inputs, self._positions.unsqueeze(0))
            if tokens.shape != (1, len(self.channel_names), patch_count, self.embedding_width):
                raise ValueError(f"Unexpected REVE token shape: {tuple(tokens.shape)}")
            patch_groups = torch.tensor_split(tokens, 3, dim=2)
            pooled_groups = [group.mean(dim=(1, 2)) for group in patch_groups]
            embedding = torch.cat(pooled_groups, dim=-1).flatten().to(torch.float64).cpu().numpy()
        if not np.isfinite(embedding).all():
            raise ValueError("REVE produced non-finite features.")
        return embedding
