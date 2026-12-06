"""Write training events and atomic checkpoints for the HABS model stages."""

import json
from pathlib import Path
import tempfile


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def write_atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        pending = Path(handle.name)
    try:
        write(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, value):
    write_atomic(path, lambda temp: temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n"))


def save_or_verify(path, value, resume):
    if path.exists():
        if not resume or json.loads(path.read_text()) != value:
            raise ValueError(f"{path} must replay exactly.")
    else:
        write_json(path, value)
