"""Verify that REVE and Timestral checkpoints share approved HABS EEG inputs."""

from arousal_baseline import EEG
from reve_encoder import ReveEncoder
ENCODERS = ("reve", "timestral")


class TrialNormalizer(ReveEncoder):
    """Run the archived EEG preprocessing without loading model weights."""

    def __init__(self):
        self.channel_names = tuple(EEG)
