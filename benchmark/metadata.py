"""Population-format prior for the clip metadata and low-sensor comparisons."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, softmax

from .protocol import BENCHMARK
from .recordings import LABEL_COLUMNS, checksum

TAGS = ["default_emotion_label", "video_theme"]
GRID = np.linspace(1., 9., 33)
CENTERS = (GRID[:-1] + GRID[1:] - 10.) / 8.
BASIS = np.column_stack((CENTERS, 2 * CENTERS**2 - 1))
MIN_PEERS = 5
EXCESS_THRESHOLD = 3.
PRIOR_PEOPLE = 8.
CLIP_SHA256 = "c0a1b3c0aeec2230d3cdbf9cf831ee71470943242cf01bfba374db8f813d8739"


def load_similarity(path):
    if checksum(path) != CLIP_SHA256:
        raise ValueError("CLIP embeddings differ from the verified theme archive.")
    with np.load(path, allow_pickle=False) as archive:
        identity = json.loads(archive["identity"].item())
        clips, themes = archive["clips"], archive["theme"]
    if identity["encoder"] != "clip" or identity["labels_sha256"] != BENCHMARK["labels_sha256"]:
        raise ValueError("Text features must represent the pinned official HABS themes.")
    return theme_similarity(clips, themes)


def theme_similarity(clips, themes):
    unit = themes / np.linalg.norm(themes, axis=1, keepdims=True)
    if len(set(clips)) != len(clips) or not np.isfinite(unit).all():
        raise ValueError("Expected one finite embedding per official clip.")
    return pd.DataFrame(unit @ unit.T, index=clips, columns=clips)


def clip_tags(path):
    if checksum(path) != BENCHMARK["labels_sha256"]:
        raise ValueError("Use the pinned official HABS ratings and clip metadata.")
    labels = pd.read_csv(path, usecols=["video", *TAGS], dtype="string", na_values=["TESTSUBJECT"])
    for column in labels:
        labels[column] = labels[column].str.strip().str.casefold().replace("", pd.NA)
    clips = labels.dropna(subset=["video"]).groupby("video")[TAGS]
    return clips.first().mask(clips.nunique().gt(1)).fillna("<missing>")


def tag_distributions(train, held, tags):
    rating = train["arousal"].to_numpy()
    cdf = ndtr((GRID - rating[:, None]) / .55)
    weight = 1. / train.groupby("participant")["arousal"].transform("size").to_numpy()
    weight *= len(weight) / weight.sum()
    pooled = np.average(cdf, weights=weight, axis=0)
    train_tags, held_tags = (tags.reindex(part["clip"]).fillna("<missing>") for part in (train, held))
    emotions, themes = {}, {}
    for emotion, indices in train_tags.groupby(TAGS[0]).indices.items():
        w = weight[indices]
        emotions[emotion] = (w @ cdf[indices] + 12 * pooled) / (w.sum() + 12)
    for (emotion, theme), indices in train_tags.groupby(TAGS).indices.items():
        w = weight[indices]
        themes[emotion, theme] = (w @ cdf[indices] + 10 * emotions[emotion]) / (w.sum() + 10)
    return np.stack([themes.get((emotion, theme), emotions.get(emotion, pooled))
                     for emotion, theme in held_tags.itertuples(index=False, name=None)])


def eligible_donors(official, held):
    people = held["participant"].unique()
    clips = held.loc[held["held_clip"], "clip"].unique()
    return official.loc[~official["participant"].isin(people) & ~official["clip"].isin(clips)]


def bin_mass(cdf):
    edges = np.column_stack((np.zeros(len(cdf)), cdf[:, 1:-1], np.ones(len(cdf))))
    return np.diff(edges, axis=1)


def median(mass):
    edges = np.column_stack((np.zeros(len(mass)), np.cumsum(mass, axis=1)))
    return np.array([np.interp(.5, line, GRID) for line in edges])


def fit_tilt(support, ratings):
    targets = np.searchsorted(GRID[1:-1], ratings, side="left")
    target_sum = BASIS[targets].sum(axis=0)
    log_mass = np.log(.95 * support + .05 / len(BASIS))

    def loss(beta):
        log_density = log_mass + BASIS @ beta
        denom = logsumexp(log_density, axis=1, keepdims=True)
        posterior = np.exp(log_density - denom)
        return (denom.sum() - target_sum @ beta + 2. * beta @ beta,
                posterior.sum(axis=0) @ BASIS - target_sum + 4. * beta)

    optimum = minimize(loss, np.zeros(2), jac=True, method="BFGS", options={"gtol": 1e-7})
    if not np.isfinite(optimum.x).all() or np.max(np.abs(optimum.jac)) > 1e-6:
        raise RuntimeError("The ordinal calibration failed to converge.")
    return optimum.x


def later_labels(table):
    labels = pd.read_csv(table, usecols=LABEL_COLUMNS, dtype=str, na_values=["TESTSUBJECT"])
    labels["day"] = labels["day"].str.extract(r"(?i)^\s*(?:day[-_ ]*)?([23])(?:\.0+)?\s*$", expand=False)
    labels["participant_id"] = labels["participant_id"].str.strip()
    labels["video"] = labels["video"].str.strip().str.casefold().replace("", pd.NA)
    markers = ["start_marker", "end_marker"]
    for column in (*markers, "rating_arousal"):
        labels[column] = pd.to_numeric(labels[column], errors="coerce")
    labels = labels.dropna(subset=LABEL_COLUMNS)
    labels = labels.loc[labels["rating_arousal"].between(1, 9) & labels[markers].mod(1).eq(0).all(axis=1)]
    if labels.duplicated(["participant_id", "day", "start_marker"]).any():
        raise ValueError("Duplicate donor session marker.")
    return labels.rename(columns={"participant_id": "participant", "video": "clip", "rating_arousal": "arousal"})


def bound_labels(donors):
    """Partly shrink extreme residuals estimated using other donors and other clips."""
    keys = ["day", "clip", "participant"]
    cells = donors.groupby(keys, as_index=False).arousal.median()
    clip = cells.groupby(["day", "clip"]).arousal
    peers = clip.transform("size") - 1
    expectation = (clip.transform("sum") - cells.arousal) / peers.clip(lower=1)
    has_peers = peers.ge(MIN_PEERS)
    cells["residual"] = (cells.arousal - expectation).clip(-2., 2.).where(has_peers, 0.)
    cells["count"] = has_peers.astype(int)
    person = cells.groupby(["day", "participant"])[["residual", "count"]].transform("sum")
    offset = (person.residual - cells.residual) / (8 + person["count"] - cells["count"])
    cells["center"] = (expectation + offset).where(has_peers)
    matched = donors.merge(cells[[*keys, "center"]], on=keys, how="left", validate="many_to_one")
    raw = matched.arousal.to_numpy()
    residual = raw - matched.center.to_numpy()
    excess = np.nan_to_num(residual - residual.clip(-EXCESS_THRESHOLD, EXCESS_THRESHOLD))
    return donors.assign(arousal=(raw - .5 * excess).clip(1., 9.))


def exact_support_mass(donors, held, tag_mass):
    """Keep tag distributions on held clips and shrink known clips toward their tags."""
    groups = donors.groupby("clip")
    output = tag_mass.copy()
    eligible = held.loc[~held.held_clip]
    for clip, support in eligible.groupby("clip"):
        if clip not in groups.groups:
            continue
        peers = groups.get_group(clip)
        weight = 1. / peers.groupby("participant")["arousal"].transform("size").to_numpy()
        distribution = ndtr((GRID - peers.arousal.to_numpy()[:, None]) / .55)
        count = peers.participant.nunique()
        donor_mass = bin_mass(np.average(distribution, axis=0, weights=weight)[None, :])[0]
        indices = held.index.get_indexer(support.index)
        output[indices] = (PRIOR_PEOPLE * tag_mass[indices] + count * donor_mass) / (PRIOR_PEOPLE + count)
    return output


def theme_curves(train, tags):
    cdf = pd.DataFrame(ndtr((GRID - train.arousal.to_numpy()[:, None]) / .55))
    cdf["clip"] = train["clip"].to_numpy()
    cdf["participant"] = train.participant.to_numpy()
    peer = cdf.groupby(["clip", "participant"]).mean().groupby("clip").mean()
    table = peer.join(tags).fillna({tag: "<missing>" for tag in TAGS})
    table["representative"] = table.index
    themes = table.groupby(TAGS)
    return themes[list(range(len(GRID)))].mean(), themes.representative.first()


def semantic_prior(train, held, tags, similarity):
    baseline = tag_distributions(train, held, tags)
    result = baseline.copy()
    curves, representatives = theme_curves(train, tags)
    held_clips = tags.reindex(held["clip"]).fillna("<missing>")
    available_categories = curves.index.get_level_values(TAGS[0])
    available_themes = curves.index.get_level_values(TAGS[1])
    for (emotion, theme), positions in held_clips.groupby(TAGS).indices.items():
        use = (available_categories == emotion) & (available_themes != theme) & (available_themes != "<missing>")
        if emotion == "<missing>" or theme == "<missing>" or not np.any(use):
            continue
        neighbors = curves.loc[use].to_numpy()
        representative = held_clips.index[positions[0]]
        candidates = representatives.loc[use].tolist()
        likelihood = softmax(similarity.loc[representative, candidates].to_numpy() / .10)
        result[positions] = .75 * baseline[positions] + .25 * (likelihood @ neighbors)
    return result


def rating_class(y):
    fractional = ~np.isclose(y, np.rint(y), atol=1e-8, rtol=0.)
    endpoint = (y == 1.) | (y == 9.)
    return np.where(fractional, 2, np.where(endpoint, 0, 1))


def donor_formats(primary):
    labels = primary.assign(kind=rating_class(primary.arousal.to_numpy()))
    people = labels.groupby("participant").kind.agg(["size", "max"])
    formats = people.loc[people["size"].ge(8), "max"].eq(2)
    prior = np.array([formats.eq(frac).sum() + 1. for frac in (False, True)])
    return formats, prior / prior.sum()


def matched_curves(donors, formats, held, tags, fallback):
    keyed = donors.assign(fractional=donors.participant.map(formats))
    keyed = keyed.dropna(subset=["fractional"])
    keys = ["day", "clip"]
    counts = keyed.groupby([*keys, "fractional"]).participant.nunique().unstack().reindex(columns=[False, True], fill_value=0)
    permitted = counts.ge(3).all(axis=1)
    selected = keyed.join(permitted.rename("matched"), on=keys)
    kept = selected.loc[selected.matched]
    distributions = [tag_distributions(group, held, tags) if len(group) else fallback
                     for group in (kept.loc[kept.fractional.eq(False)], kept.loc[kept.fractional.eq(True)])]
    return np.stack(distributions)


def metadata_context(held, blocked, labels, later, tags, similarity):
    primary = eligible_donors(labels, blocked)
    auxiliary = eligible_donors(later, blocked)
    auxiliary = auxiliary.loc[auxiliary.participant.isin(primary.participant)]
    formats, prior = donor_formats(primary)
    day1, later_days = bound_labels(primary), bound_labels(auxiliary)
    d1, d23 = (semantic_prior(table, held, tags, similarity) for table in (day1, later_days))
    pooled = .75 * d1 + .25 * d23
    first = matched_curves(day1, formats, held, tags, d1)
    after = matched_curves(later_days, formats, held, tags, d23)
    conditionals = .75 * pooled + .25 * (.75 * first + .25 * after)
    masses = np.stack([exact_support_mass(day1, held, bin_mass(curve)) for curve in conditionals])
    mass = (prior @ masses.reshape(2, -1)).reshape(masses.shape[1:])
    categories = tags.reindex(held["clip"])[TAGS[0]].fillna("<missing>").to_numpy()
    return mass, median(mass), categories


def metadata_forecast(context, held, support, query, ratings):
    mass, cold, categories = context
    sources, targets = (held.index.get_indexer(part) for part in (support, query))
    if (sources < 0).any() or (targets < 0).any() or len(sources) != len(ratings):
        raise ValueError("Metadata forecasts require aligned query and prefix rows.")
    match = (categories[targets, None] == categories[sources]) & (categories[targets, None] != "<missing>")
    residuals = ratings - cold[sources]
    result = []
    for n in range(len(ratings) + 1):
        tilt = fit_tilt(mass[sources[:n]], ratings[:n])
        updated = mass[targets] * np.exp(BASIS @ tilt)
        point = median(updated / updated.sum(axis=1, keepdims=True))
        if n:
            seen = match[:, :n]
            centered = residuals[:n] - residuals[:n].mean()
            point += .5 * (seen @ centered) / (seen.sum(axis=1) + 2.)
        result.append(point.clip(1., 9.))
    return np.stack(result)
