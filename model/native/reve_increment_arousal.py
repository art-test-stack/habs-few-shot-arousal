"""Test whether frozen EEG embeddings add arousal signal beyond ECG and EDA."""

from hashlib import file_digest
MODEL_FILES = ("config.json", "configuration_reve.py", "modeling_reve.py", "model.safetensors")
POSITION_FILES = ("config.json", "configuration_bank.py", "position_bank.py", "model.safetensors")


def snapshot_hashes(directory, files):
    hashes = {}
    for name in files:
        with (directory / name).open("rb") as handle:
            hashes[name] = file_digest(handle, "sha256").hexdigest()
    return hashes


def check_joint_holdout(train, test):
    for key in ("participant", "clip"):
        if not set(train[key]).isdisjoint(test[key]):
            raise ValueError(f"Training and test trials overlap by {key}.")
