"""Extract frozen Timestral-28M features from normalized HABS EEG trial windows."""

from pathlib import Path
import numpy as np


class TimestralEncoder:
    """Encode the six channels of one 9.5-second, 200 Hz EEG trial together."""

    context_samples = 1900
    patch_size = 32
    embedding_width = 384

    def __init__(self, model_dir, channel_names, *, device="cpu"):
        from timestral import TimestralForecaster

        self.channel_names = tuple(channel_names)
        if len(self.channel_names) != 6 or len(set(self.channel_names)) != 6:
            raise ValueError("Provide the six unique EEG channel names in input order.")

        model_dir = Path(model_dir).resolve(strict=True)
        if not model_dir.is_dir():
            raise ValueError("Provide a local Timestral-28M checkpoint directory.")
        self._forecaster = TimestralForecaster.from_pretrained(
            model_dir, device=device, per_shot_horizon_patches=1, local_files_only=True,
        )
        if (self._forecaster.patch_size, self._forecaster.config.d_model) != (
            self.patch_size, self.embedding_width
        ) or self._forecaster.max_context < self.context_samples:
            raise ValueError("Expected Timestral-28M with 32-sample patches and 384 features.")
        self._forecaster.model.requires_grad_(False)

    def encode(self, normalized):
        """Return a float64 vector of early, middle and late context means."""
        return self.encode_batch(np.asarray(normalized)[None])[0].astype(np.float64)

    def encode_batch(self, normalized):
        """Return one pooled Timestral vector per 9.5-second EEG trial."""
        normalized = np.asarray(normalized, dtype=np.float32)
        if (normalized.ndim != 3 or not len(normalized)
                or normalized.shape[1:] != (len(self.channel_names), self.context_samples)
                or not np.isfinite(normalized).all()):
            raise ValueError("Expected a batch of normalized EEG trials with six channels and 1,900 samples.")

        outputs = []

        def collect_tokens(_module, _inputs, output):
            outputs.append(output)

        hook = self._forecaster.model.transformer.register_forward_hook(collect_tokens)
        try:
            self._forecaster.forecast(
                normalized, prediction_length=self.patch_size, symmetric_averaging=False,
            )
        finally:
            hook.remove()

        # Forecast left-pads the context to a patch boundary and appends a query token.
        context_patches = (self.context_samples + self.patch_size - 1) // self.patch_size
        expected_shape = (len(normalized) * len(self.channel_names), context_patches + 1, self.embedding_width)
        if len(outputs) != 1 or outputs[0].shape != expected_shape:
            shapes = [tuple(tokens.shape) for tokens in outputs]
            raise ValueError(f"Expected one Timestral backbone output of shape {expected_shape}, got {shapes}.")

        context = outputs[0][:, :context_patches]
        groups = context.reshape(len(normalized), len(self.channel_names), 3,
                                 context_patches // 3, self.embedding_width)
        embedding = groups.mean(dim=(1, 3)).flatten(start_dim=1).float().cpu().numpy()
        if not np.isfinite(embedding).all():
            raise ValueError("Timestral produced non-finite features.")
        return embedding
