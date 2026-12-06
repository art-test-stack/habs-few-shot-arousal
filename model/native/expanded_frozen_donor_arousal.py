"""Compare the same physiological readout with original and expanded HABS donors."""

import json
import numpy as np
import pandas as pd
from encode_expanded_frozen_donors import ENCODER_SETTINGS, read_encoded
from frozen_sensor_arousal import trial_digest
from stage_expanded_frozen_donors import EXPECTED_DONORS, read_donor
from benchmark.recordings import checksum as file_hash


def read_receipts(root, records, pilot):
    if pilot:
        entries = [json.loads((root / f"{record['participant']}.json").read_text()) for record in records]
        return entries, [file_hash(root / f"{record['participant']}.json") for record in records]
    path = root / "manifest.json"
    archive = json.loads(path.read_text())
    return archive["recordings"], file_hash(path)


def load_expansion(args, source, original):
    stage_path = args.donors / "source-manifest.json"
    stage = json.loads(stage_path.read_text())
    if stage["configuration"]["original_recording_audit_sha256"] != source["recordings_sha256"]:
        raise ValueError("The expansion must exclude the original recording cohort.")
    records = stage["recordings"][:args.smoke_donors]
    if not args.smoke_donors and len(records) != EXPECTED_DONORS:
        raise ValueError("The full benchmark needs every planned donor receipt.")
    rows = (("raw", args.donors), ("reve", args.extra_reve), ("timestral", args.extra_timestral))
    receipts, hashes = {}, {}
    for arm, root in rows:
        receipts[arm], hashes[arm] = read_receipts(root, records, args.smoke_donors)
    trial_rows, peripheral = [], []
    features = {encoder: [] for encoder in ENCODER_SETTINGS}
    for record, raw, reve, timestral in zip(records, receipts["raw"], receipts["reve"], receipts["timestral"], strict=True):
        person = record["participant"]
        if raw["identity"]["recording"] != record:
            raise ValueError("The extra normalized windows must use the planned original mirror recording.")
        expected = {key: raw["identity"][key] for key in ("recording", "rows", "trials", "normalized_eeg_sha256")}
        trials, _, measured = read_donor(args.donors / f"{person}.npz", raw)
        if len(trials):
            trial_rows.append(trials)
            peripheral.append(np.column_stack(measured[1:]))
        for encoder, encoded in (("reve", reve), ("timestral", timestral)):
            checks = {**expected, "source_donor_sha256": raw["sha256"],
                      "source_manifest_sha256": file_hash(stage_path), "encoder": encoder,
                      "original_encoder_sha256": source["encoders"][encoder]["archive_sha256"]}
            if any(encoded["identity"][key] != value for key, value in checks.items()):
                raise ValueError("Both archives must use the original encoder and exact donor window fingerprint.")
            root = getattr(args, f"extra_{encoder}")
            features[encoder].append(read_encoded(root / f"{person}.npz", encoded, ENCODER_SETTINGS[encoder][1]))
    donors = pd.concat(trial_rows, ignore_index=True)
    if donors["participant"].isin(original["participant"]).any():
        raise ValueError("Additional donors must be disjoint from all four original participant panels.")
    source_identity = {"source_manifest_sha256": file_hash(stage_path), "receipts": hashes,
                       "donor_trials_sha256": trial_digest(donors), "people": donors["participant"].nunique(),
                       "trials": len(donors), "recordings": len(records)}
    return donors, np.concatenate(peripheral), {name: np.concatenate(parts) for name, parts in features.items()}, source_identity
