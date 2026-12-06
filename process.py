"""HABS entry point for the fixed arousal calibration benchmark."""

import json
from pathlib import Path


def smoke(data_dir, out_dir):
    """Run the production episode, calibration and scoring code on invented ratings."""
    import numpy as np
    import pandas as pd
    from benchmark.protocol import episodes
    from benchmark.scoring import ridge_forecasts, score

    fixture = json.loads((data_dir / "episode.json").read_text())
    ratings = fixture["support"] + fixture["query"]
    held = pd.DataFrame({
        "participant": "synthetic", "clip": range(len(ratings)), "onset": range(len(ratings)),
        "arousal": ratings, "held_clip": [False] * 12 + [True] * 2,
    })
    (support, query), = episodes(held)
    cold = pd.Series(fixture["cold_prediction"], index=held.index)
    curve = [score(query, prediction)[0] for prediction in ridge_forecasts(cold, support, query)]
    np.testing.assert_allclose(curve, [3, 2.5] + [2] * 11)
    result = {"mode": "synthetic_smoke", "queries": len(query), "mae_by_budget": curve}
    (out_dir / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")


def process(data_dir: Path, out_dir: Path) -> None:
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if data_dir == Path(__file__).resolve().with_name("smoke"):
        smoke(data_dir, out_dir)
    else:
        from benchmark import run
        run(data_dir, out_dir)
