"""Verify and score the fixed HABS benchmark, then write aggregate results."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import protocol
from .protocol import BEST, BUDGETS, MONTAGES, digest, episodes, fixed_folds
from .recordings import checked_json
from .scoring import LOW_SENSORS, METADATA, RIDGE, bootstrap_samples, cold_ridge, paired_summary
from .scoring import reliability, ridge_forecasts, score, summarize_scores
from .sensors import fold_forecasts, load_inputs

TABLE_ARMS = (RIDGE, METADATA, *LOW_SENSORS, BEST, *MONTAGES)
ARCHIVES = {
    "portable": ("best-arousal.json", (BEST,), "best_sha256"),
    "montage": ("eegpt-montage-arousal.json", MONTAGES, "montage_sha256"),
}


def archive_reader(source, generated_source=None):
    folders = {name: source / name for name in ARCHIVES if (source / name).exists()}
    generated_hashes = {}
    generated_arms = set()
    if generated_source is not None:
        expected_folds = {(row["panel"], row["fold"]) for row in protocol.BENCHMARK["folds"]}
        for folder in ARCHIVES:
            directory = generated_source / folder
            if not directory.exists():
                continue
            report_hash = (directory / "results.sha256").read_text().strip()
            report = checked_json(directory / "results.json", report_hash)
            audit = report["fold_audit"]
            hashes = {(row["panel"], row["fold"]): row["checkpoint_sha256"] for row in audit}
            if len(audit) != len(expected_folds) or hashes.keys() != expected_folds:
                raise ValueError(f"{directory} must contain one generated receipt per fixed fold.")
            folders[folder] = directory
            generated_hashes[folder] = hashes
            generated_arms.update(ARCHIVES[folder][1])
        if not generated_arms:
            raise ValueError(f"No regenerated portable or montage checkpoints found in {generated_source}.")

    def load(receipt, train):
        key = receipt["panel"], receipt["fold"]
        relative = Path(key[0]) / f"fold_{key[1]}"
        forecasts, baseline = {}, None
        for folder, directory in folders.items():
            filename, names, hash_key = ARCHIVES[folder]
            if folder in generated_hashes:
                expected = generated_hashes[folder][key]
            else:
                expected = receipt[hash_key]
            state = checked_json(directory / relative / filename, expected)
            identity = state["identity"]
            if any(identity[k] != receipt[k] for k in ("panel", "fold", "held_sha256", "holdout_mask_sha256")):
                raise ValueError(f"{relative} checkpoint does not match the fixed holdout.")
            if folder != "portable" and identity["fit_sha256"] != digest(train):
                raise ValueError(f"{relative} checkpoint does not match the fixed donor rows.")
            stored = state["forecasts"]
            reference = stored[BEST] if folder == "portable" else stored["verified_baseline"]
            if baseline is not None and reference != baseline:
                raise ValueError(f"{relative} checkpoints disagree on the verified multimodal baseline.")
            baseline = reference
            forecasts.update({name: stored[name] for name in names})
        return forecasts

    return load, generated_arms


def evaluate(rows, load_archives, low_sensor_inputs=None):
    scores, errors = {}, {}
    participants = set()
    folds = queries = pairs = donor_cases = donor_queries = 0
    for receipt, train, held in fixed_folds(rows):
        archive = load_archives(receipt, train)
        if low_sensor_inputs is not None:
            forecasts, counts = fold_forecasts(low_sensor_inputs, train, held, receipt["fold"])
            archive.update(forecasts)
            donor_cases += counts[0]
            donor_queries += counts[1]
        archive = {name: np.asarray(values, dtype=float) for name, values in archive.items()}
        geometry = len(BUDGETS), receipt["queries"]
        if any(a.shape != geometry or not np.isfinite(a).all() for a in archive.values()):
            raise ValueError("Each archive must score all later queries at every budget.")
        cold = cold_ridge(train, held)
        cursor = n_people = n_pairs = 0
        for support, query in episodes(held):
            participant = query["participant"].iloc[0]
            if participant in participants:
                raise ValueError("A held participant appears in multiple scored folds.")
            participants.add(participant)
            stop = cursor + len(query)
            predictions = {RIDGE: ridge_forecasts(cold, support, query),
                           **{name: values[:, cursor:stop] for name, values in archive.items()}}
            order = np.argsort(query["onset"].to_numpy(), kind="stable")
            for name, values in predictions.items():
                scores.setdefault(name, []).append([score(query, points) for points in values])
                error = np.abs(values - query.arousal.to_numpy())
                errors.setdefault(name, []).append(error[:, order])
            n_pairs += scores[RIDGE][-1][0][2]
            cursor, n_people = stop, n_people + 1
        if (n_people, cursor, n_pairs) != (receipt["people"], receipt["queries"], receipt["ranking_pairs"]):
            raise ValueError("Later-query coverage has changed.")
        queries, pairs, folds = queries + cursor, pairs + n_pairs, folds + 1
        print(f"{receipt['panel']} fold {receipt['fold']} complete, {n_people} participants, {cursor} queries", flush=True)
    if (folds, len(participants), queries, pairs) != (20, 77, 341, 793):
        raise ValueError("The fixed evaluation coverage has changed.")
    if low_sensor_inputs is not None and any(values is not None for values in low_sensor_inputs[1:]):
        if (donor_cases, donor_queries) != (1388, 5987):
            raise ValueError("The matched low-sensor donor roster has changed.")
    if any(len(block) != len(participants) for block in scores.values()):
        raise ValueError("Each scored configuration must cover the same held participants.")
    samples = bootstrap_samples(len(participants))
    losses = {name: np.asarray(block)[:, :, 0].T for name, block in scores.items()}
    return {"participants": len(participants), "queries": queries, "ranking_pairs": pairs, "folds": folds,
            "models": summarize_scores(scores), "paired_mae": paired_summary(losses, samples),
            "individual_reliability": {name: reliability(block, samples) for name, block in errors.items()}}


def attach_references(report, *, regenerated=()):
    main = json.loads(Path(__file__).with_name("reference-results.json").read_text())
    sensors = json.loads(Path(__file__).with_name("reference-modality.json").read_text())
    models = report["models"]
    references = main["models"] | sensors["models"]
    for name in models.keys() & references.keys():
        metrics = [[row["mae"], row["concordance"]] for row in models[name]]
        expected = [[row["mae"], row["concordance"]] for row in references[name]]
        tolerance = 0.00005 if name in regenerated else 1e-8
        if not np.allclose(metrics, expected, rtol=0, atol=tolerance):
            raise ValueError(f"Replayed scores for {name} differ from the published results.")
    status = {name: "scored" for name in models} | dict.fromkeys(regenerated, "regenerated")
    report["table"] = {
        name: {"status": status.get(name, "reported_only"),
               "curve": models.get(name, references[name])}
        for name in TABLE_ARMS
    }


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
            pending.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def run(data_dir, out_dir, *, generated_source=None):
    """Rebuild the benchmark from the pinned recordings and any supplied private replay inputs."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    source = data_dir / "replay"
    load_archives, regenerated = archive_reader(source, generated_source)
    rows = protocol.load_rows(data_dir)
    inputs = load_inputs(source, data_dir, rows)
    report = evaluate(rows, load_archives, inputs)
    attach_references(report, regenerated=regenerated)
    write_report(out_dir / "calibration.json", report)
    return report
