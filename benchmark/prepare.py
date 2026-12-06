"""Rebuild low-sensor inputs from pinned HABS recordings and frozen public models."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata

import numpy as np

from .assets import CLIP_MODEL
from .metadata import clip_tags, theme_similarity
from .protocol import BENCHMARK, assemble_rows, digest, labels_path, verified_recordings
from .recordings import checksum, current_ecg, load_labels, read_recording
from .replay import archive_reader, attach_references, evaluate, write_report
from .scoring import LOW_SENSORS, METADATA
from .sensors import load_reve, metadata_inputs

PROMPT = "A video scene about {}."


def clip_embeddings(table, model_dir, *, batch=8, threads=4):
    """Rebuild the clip text embeddings with the pinned LAION CLIP snapshot."""
    catalog = clip_tags(table)
    if {name: checksum(model_dir / name) for name in CLIP_MODEL} != CLIP_MODEL:
        raise ValueError("Use the pinned LAION CLIP snapshot and tokenizer.")
    if batch < 1 or threads < 1:
        raise ValueError("Batch and CPU thread counts must be positive.")
    import torch
    import transformers

    def clean_name(clip):
        stem = unicodedata.normalize("NFC", Path(clip).stem)
        stem = re.sub(r"(?:[_ -]+\d+)+$", "", stem)
        return re.sub(r"[_-]+", " ", stem).strip()

    theme = [PROMPT.format(value) for value in catalog["video_theme"]]
    title = [f"{prompt} Name: {clean_name(clip)}." for clip, prompt in zip(catalog.index, theme, strict=True)]
    prompts = theme, title
    distinct = sorted(set(theme) | set(title))
    torch.set_num_threads(threads)
    encoder = transformers.CLIPModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval()
    tokenizer = transformers.CLIPTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(distinct), batch):
            tokenized = tokenizer(distinct[start:start + batch], padding=True, return_tensors="pt")
            projected = encoder.text_projection(encoder.text_model(**tokenized).pooler_output)
            embeddings.extend(torch.nn.functional.normalize(projected.float(), dim=1).cpu().double().numpy())
    by_prompt = dict(zip(distinct, embeddings, strict=True))
    values = {name: np.stack([by_prompt[prompt] for prompt in row])
              for name, row in zip(("theme", "title"), prompts, strict=True)}
    for matrix in values.values():
        if (matrix.shape != (len(catalog), 512) or not np.isfinite(matrix).all()
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-6, rtol=0.)):
            raise ValueError("Each clip requires a finite, normalized CLIP embedding.")
    identity = {"version": 1, "encoder": "clip", "labels_sha256": BENCHMARK["labels_sha256"],
                "model_files": CLIP_MODEL, "clipstral_revision": None, "device": "cpu", "dtype": "float32",
                "prompts_sha256": sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
                "batch": batch, "threads": threads, "torch": str(torch.__version__),
                "transformers": transformers.__version__}
    return {"identity": json.dumps(identity, sort_keys=True), "clips": np.array(catalog.index, dtype=str),
            "prompts": np.asarray(prompts, dtype=str), **values}


def regenerate_ecg(data_dir):
    table = labels_path(data_dir)
    if checksum(table) != BENCHMARK["labels_sha256"]:
        raise ValueError("Expected labels_train.csv from the pinned HABS mirror.")
    labels = load_labels(table)
    measurements = {}
    trials = []
    for panel, participant, path in verified_recordings(data_dir, labels):
        block = list(read_recording(path, labels.get_group(participant)))
        trials.extend((panel, *trial) for trial in block)
        if block:
            measurements[panel, participant] = current_ecg(path, [trial[3] for trial in block])
    rows = assemble_rows(trials)
    ecg = np.empty((len(rows), 2))
    for key, block in rows.groupby(["panel", "participant"], sort=False):
        ecg[block.index] = measurements[key]
    return rows, ecg


def evaluate_regenerated(rows, data_dir, similarity, ecg, reve, generated_source=None):
    if digest(rows) != BENCHMARK["trial_sha256"]:
        raise ValueError("Regenerated inputs must match the verified HABS roster.")
    if ecg is not None and (ecg.shape != (len(rows), 2) or not np.isfinite(ecg).all()):
        raise ValueError("Expected finite current ECG measurements for each eligible trial.")
    inputs = metadata_inputs(labels_path(data_dir), similarity), ecg, reve
    load_archives, regenerated = archive_reader(data_dir / "replay", generated_source)
    regenerated.add(METADATA)
    regenerated.update(name for name, values in zip(LOW_SENSORS, (ecg, reve), strict=True) if values is not None)
    report = evaluate(rows, load_archives, inputs)
    attach_references(report, regenerated=regenerated)
    return report


def write_features(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            np.savez(pending, **arrays)
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clip-model", type=Path, required=True)
    parser.add_argument("--reve", type=Path, help="Six-lead feature output from python -m model.regenerate reve")
    parser.add_argument("--cache-dir", type=Path, help="Store private regenerated CLIP and ECG arrays here")
    parser.add_argument("--generated-replay-dir", type=Path, help="Local regeneration output for portable and montage")
    args = parser.parse_args()
    text = clip_embeddings(labels_path(args.data), args.clip_model)
    similarity = theme_similarity(text["clips"], text["theme"])
    rows, ecg = regenerate_ecg(args.data)
    reve = load_reve(args.reve, rows, regenerated=True) if args.reve else None
    report = evaluate_regenerated(rows, args.data, similarity, ecg, reve, args.generated_replay_dir)
    if args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        write_features(args.cache_dir / "clip.npz", **text)
        write_features(args.cache_dir / "current-ecg.npz", trials=digest(rows), features=ecg)
    write_report(args.out / "calibration.json", report)


if __name__ == "__main__":
    main()
