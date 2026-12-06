"""Restore the historical CLIP theme and ordinal calibration calculations."""

import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from benchmark.protocol import SEED as OUTER_SEED
from finetune_arousal import write_atomic
from median_fusion_arousal import (
    BOOSTING_L2, BOOSTING_RATE, BOOSTING_STEPS, MIN_LEAF_SAMPLES, ORDINAL_THRESHOLDS, ordinal_median,
)
from shared_cardiorespiratory_arousal import SHARED_LEAVES, threshold_inputs
from benchmark.recordings import checksum as file_hash
from tag_sensor_arousal import TAGS, fit_tags
CLIP_FILES = {
    "model.safetensors": "74813fbcdc750f235c9784c367ca1394d2a5c25eb0aac92761752ac239db7cff",
    "config.json": "1284cbff35169abb23a1c5525a8b0f543c7bd191d4b9aed63880c1571bc4191c",
    "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    "tokenizer_config.json": "e19f34ef773563fb695f96cfcae1e4c7b112ab6ad532f6962061df5242d924f0",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
}
PROMPT = "A video scene about {}."
MISSING = "<missing>"
AXIS = np.r_[1., ORDINAL_THRESHOLDS, 9.]
WIDTHS = np.diff(AXIS)
SCALED = ((AXIS[:-1] + AXIS[1:]) / 2 - 5.) / 4
FEATURES = np.column_stack((SCALED, 2 * SCALED ** 2 - 1))
TILT_PENALTY = 4.
CONTAMINATION = .05
MIN_FEATURE_VARIANCE = 1e-4


def theme_vectors(model, path, catalog, labels_hash):
    import torch
    import transformers

    if {name: file_hash(model / name) for name in CLIP_FILES} != CLIP_FILES:
        raise ValueError("Use the original pinned LAION CLIP model and tokenizer.")
    themes = np.asarray(sorted(set(catalog[TAGS[1]]) - {MISSING}), dtype=str)
    identity = {"version": 1, "labels_sha256": labels_hash, "prompt": PROMPT,
                "model_sha256": CLIP_FILES["model.safetensors"], "model_config_sha256": CLIP_FILES["config.json"],
                "tokenizer_sha256": {name: CLIP_FILES[name] for name in CLIP_FILES if "token" in name},
                "torch_version": str(torch.__version__), "transformers_version": transformers.__version__}
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if json.loads(saved["identity"].item()) != identity or not np.array_equal(saved["themes"], themes):
                raise ValueError("The cached embeddings must match the verified model and official theme names.")
            vectors = saved["embeddings"]
    else:
        tokenizer = transformers.CLIPTokenizerFast.from_pretrained(model, local_files_only=True)
        encoder = transformers.CLIPModel.from_pretrained(model, local_files_only=True, use_safetensors=True).eval()
        inputs = tokenizer([PROMPT.format(theme) for theme in themes], padding=True, return_tensors="pt")
        with torch.inference_mode():
            projected = encoder.text_projection(encoder.text_model(**inputs).pooler_output)
            vectors = torch.nn.functional.normalize(projected, dim=1).cpu().numpy()

        def save(pending):
            with pending.open("wb") as handle:
                np.savez(handle, identity=json.dumps(identity, sort_keys=True), themes=themes, embeddings=vectors)

        write_atomic(path, save)
    if vectors.ndim != 2 or len(vectors) != len(themes) or not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-6):
        raise ValueError("Each official theme needs one finite, unit-length embedding.")
    return dict(zip(themes, vectors.astype(float), strict=True)), file_hash(path)


def ordinal_cdf(train, ratings, test):
    labels = (ratings[:, None] <= ORDINAL_THRESHOLDS).ravel()
    if labels.all() or not labels.any():
        return np.full((len(test), len(ORDINAL_THRESHOLDS)), labels[0])
    model = HistGradientBoostingClassifier(
        loss="log_loss", max_leaf_nodes=SHARED_LEAVES, max_iter=BOOSTING_STEPS,
        learning_rate=BOOSTING_RATE, min_samples_leaf=MIN_LEAF_SAMPLES, l2_regularization=BOOSTING_L2,
        monotonic_cst=[0] * train.shape[1] + [1], early_stopping=False, random_state=OUTER_SEED,
    )
    model.fit(threshold_inputs(train), labels)
    return model.predict_proba(threshold_inputs(test))[:, 1].reshape(len(test), -1)


def semantic_distributions(fit, held, catalog, embeddings):
    train, test = fit_tags(catalog, fit["clip"], held["clip"])
    plain = ordinal_cdf(train, fit["arousal"].to_numpy(), test)
    result = plain.copy()
    tags = catalog.reindex(held["clip"]).fillna(MISSING)
    indicators = fit["arousal"].to_numpy()[:, None] <= ORDINAL_THRESHOLDS
    targets = pd.DataFrame(indicators, columns=ORDINAL_THRESHOLDS, index=fit.index)
    targets = targets.join(fit["clip"]).join(catalog, on="clip")
    known = targets.loc[targets[list(TAGS)].ne(MISSING).all(axis=1) & targets[list(TAGS)].notna().all(axis=1)]
    clips = known.groupby([*TAGS, "clip"], sort=True)[list(ORDINAL_THRESHOLDS)].mean()
    themes = clips.groupby(level=[0, 1], sort=True).mean()
    for (emotion, theme), positions in tags.groupby(list(TAGS), sort=True).indices.items():
        if MISSING in (emotion, theme) or emotion not in themes.index.get_level_values(0):
            continue
        candidates = themes.xs(emotion).drop(index=theme, errors="ignore")
        if len(candidates) < 2:
            continue
        vectors = np.stack([embeddings[value] for value in candidates.index])
        weight = softmax((vectors @ embeddings[theme]) / .1)
        result[positions] = .5 * result[positions] + .5 * (weight @ candidates.to_numpy())
    return plain, result, tags[TAGS[0]].to_numpy()


def semantic_cdf(fit, held, catalog, embeddings):
    _, result, tags = semantic_distributions(fit, held, catalog, embeddings)
    return result, tags


def probability_mass(cdf):
    if (cdf.ndim != 2 or cdf.shape[1] != len(AXIS) - 2 or not np.isfinite(cdf).all()
            or (cdf < 0).any() or (cdf > 1).any() or (np.diff(cdf, axis=1) < -1e-12).any()):
        raise ValueError("Expected a valid ordinal distribution for every held window.")
    mass = np.diff(np.column_stack((np.zeros(len(cdf)), cdf, np.ones(len(cdf)))), axis=1).clip(0.)
    return mass / mass.sum(axis=1, keepdims=True)


def fit_global(log_base, indices):
    observed = FEATURES[indices].sum(axis=0)

    def objective(coefficients):
        shifted = log_base + FEATURES @ coefficients
        normalizer = logsumexp(shifted, axis=1, keepdims=True)
        distribution = np.exp(shifted - normalizer)
        loss = normalizer.sum() - observed @ coefficients + TILT_PENALTY / 2 * (coefficients @ coefficients)
        gradient = distribution.sum(axis=0) @ FEATURES - observed + TILT_PENALTY * coefficients
        return loss, gradient

    solution = minimize(objective, np.zeros(2), jac=True, method="BFGS", options={"gtol": 1e-7})
    if not np.isfinite(solution.x).all() or np.linalg.norm(solution.jac, ord=np.inf) > 1e-6:
        raise RuntimeError("The global ordinal calibration failed to converge.")
    return solution.x


def fit_local(log_base, design, indices, penalty):
    observed = design[np.arange(len(indices)), indices].sum(axis=0)

    def objective(coefficients):
        shifted = log_base + design @ coefficients
        normalizer = logsumexp(shifted, axis=1, keepdims=True)
        mass = np.exp(shifted - normalizer)
        loss = normalizer.sum() - observed @ coefficients + .5 * (penalty * coefficients) @ coefficients
        gradient = np.einsum("ij,ijk->k", mass, design) - observed + penalty * coefficients
        return loss, gradient

    result = minimize(objective, np.zeros(design.shape[-1]), jac=True, method="BFGS", options={"gtol": 1e-7})
    if not np.isfinite(result.x).all() or np.linalg.norm(result.jac, ord=np.inf) > 1e-6:
        raise RuntimeError("The category-specific ordinal calibration failed to converge.")
    return result.x


def with_log_weights(query, log_weights):
    mass = query * np.exp(log_weights)
    cdf = np.cumsum(mass / mass.sum(axis=1, keepdims=True), axis=1)
    return ordinal_median(cdf[:, :-1])


def calibration_parts(mass, tags, cold, support, query, ratings, variance):
    if not len(support):
        return cold[query], np.zeros(len(query)), np.zeros(len(query))
    if len(support) != len(ratings) or not np.isfinite(ratings).all() or not ((ratings >= 1) & (ratings <= 9)).all():
        raise ValueError("The rating prefix must be finite and within the arousal scale.")
    observed = mass[support]
    indices = np.searchsorted(AXIS[1:-1], ratings, side="left")
    smooth = (1 - CONTAMINATION) * observed + CONTAMINATION * WIDTHS / (AXIS[-1] - AXIS[0])
    log_base = np.log(smooth)
    global_terms = FEATURES @ fit_global(log_base, indices)
    global_median = with_log_weights(mass[query], global_terms)
    global_delta = global_median - cold[query]
    support_tags = tags[support]
    categories = np.unique(support_tags[support_tags != MISSING])
    if not len(categories) or variance["stable_variance"] <= 0:
        return global_median, global_delta, np.zeros(len(query))
    matches = support_tags[:, None] == categories
    design = matches[:, None, :] * SCALED[None, :, None]
    query_design = (tags[query, None] == categories)[:, None, :] * SCALED[None, :, None]
    scaled_variance = smooth @ (SCALED ** 2) - (smooth @ SCALED) ** 2
    within = matches.T @ scaled_variance / matches.sum(axis=0)
    penalty = np.maximum(within, MIN_FEATURE_VARIANCE) * variance["noise_variance"] / variance["stable_variance"]
    local_terms = query_design @ fit_local(log_base + global_terms, design, indices, penalty)
    full = with_log_weights(mass[query], global_terms + local_terms)
    return full, global_delta, full - global_median
