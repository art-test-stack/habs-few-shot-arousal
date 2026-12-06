"""Load eligible trials and rebuild the fixed participant-and-clip holdouts."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .recordings import FILE, checksum, load_labels, read_recording

BENCHMARK = json.loads(Path(__file__).with_name("benchmark.json").read_text())
COLUMNS = ["panel", "participant", "clip", "arousal", "onset"]
BUDGETS = range(13)
SEED = 1126
OUTER_FOLDS = 5
TEST_FRACTION = .2
BEST = "donor_selected_encoder"
MONTAGES = ("eegpt_18_leads", "eegpt_54_leads")


def digest(rows):
    return sha256(pd.util.hash_pandas_object(rows[COLUMNS], index=False).to_numpy()).hexdigest()


def labels_path(data_dir):
    root_file = data_dir / "labels_train.csv"
    return root_file if root_file.is_file() else data_dir / next(iter(BENCHMARK["recording_sha256"])) / root_file.name


def verified_recordings(data_dir, labels):
    panels = BENCHMARK["recording_sha256"]
    wanted = {fingerprint: panel for panel, values in panels.items() for fingerprint in values}
    seen = set()
    for path in sorted(data_dir.glob("**/P*/*_day-1_task-emotion-video_multimodal.bdf")):
        match = FILE.fullmatch(path.name)
        if not match or match[1] != path.parent.name or match[1] not in labels.groups:
            continue
        fingerprint = checksum(path)
        if fingerprint not in wanted or fingerprint in seen:
            continue
        seen.add(fingerprint)
        yield wanted[fingerprint], match[1], path
        print(f"recordings {len(seen)}/{len(wanted)}", flush=True)
    if seen != set(wanted):
        raise ValueError(f"Missing {len(wanted) - len(seen)} verified Day 1 BDFs. See README.")


def load_rows(data_dir):
    table = labels_path(data_dir)
    if checksum(table) != BENCHMARK["labels_sha256"]:
        raise ValueError("Expected labels_train.csv from the pinned HABS mirror.")
    labels = load_labels(table)
    return assemble_rows((panel, *trial)
                         for panel, participant, path in verified_recordings(data_dir, labels)
                         for trial in read_recording(path, labels.get_group(participant)))


def assemble_rows(trials):
    rows = pd.DataFrame(trials, columns=[*COLUMNS, "features"])
    panels = BENCHMARK["recording_sha256"]
    rows = pd.concat([rows.loc[rows.panel.eq(panel)].sort_values("participant", kind="stable") for panel in panels],
                     ignore_index=True)
    if digest(rows) != BENCHMARK["trial_sha256"]:
        raise ValueError("Eligible trials differ from the archived roster.")
    return rows


def fixed_folds(rows):
    for receipt in BENCHMARK["folds"]:
        panel, fold = receipt["panel"], receipt["fold"]
        block = rows.loc[rows.panel.eq(panel)]
        group = participant_groups(block, SEED)[fold - 1]
        who, clips = joint_masks(block, group, np.random.default_rng(SEED + fold))
        held = block.loc[who].assign(held_clip=clips[who])
        mask_hash = sha256(held["held_clip"].to_numpy()).hexdigest()
        if digest(held) != receipt["held_sha256"] or mask_hash != receipt["holdout_mask_sha256"]:
            raise ValueError("Participant or clip holdout has changed.")
        train = rows.loc[~rows["participant"].isin(group) & ~rows["clip"].isin(block.loc[clips, "clip"])]
        yield receipt, train, held


def participant_groups(rows, seed, folds=OUTER_FOLDS):
    people = sorted(rows["participant"].unique())
    return np.array_split(np.random.default_rng(seed).permutation(people), min(folds, len(people)))


def joint_masks(rows, participants, rng):
    who = rows["participant"].isin(participants).to_numpy()
    clips = rows["clip"]
    common = sorted(set(clips[who]) & set(clips[~who]))
    excluded = rng.choice(common, size=max(1, round(TEST_FRACTION * len(common))), replace=False) if common else ()
    return who, clips.isin(excluded).to_numpy()


def nested_splits(train, fold):
    seed = SEED + fold + 4000
    groups = participant_groups(train, seed, 3)
    for i, group in enumerate(groups, 1):
        who, clips = joint_masks(train, group, np.random.default_rng(seed + i))
        held = train.loc[who].assign(held_clip=clips[who])
        fit = train.loc[~who & ~clips]
        yield fit, held


def later_queries(rows):
    cutoff = BUDGETS[-1]
    support = rows.loc[~rows["held_clip"]].nsmallest(cutoff, "onset")
    candidates = rows.loc[rows["held_clip"]]
    if len(support) < cutoff:
        return support, candidates.iloc[:0]
    return support, candidates.loc[candidates["onset"] > support["onset"].iloc[-1]]


def episodes(held):
    for _, person in held.groupby("participant", sort=False):
        support, query = later_queries(person)
        if not query.empty:
            yield support, query
