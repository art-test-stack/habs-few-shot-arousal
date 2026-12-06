"""Test predefined HABS stimulus tags with the sensor-only arousal readout."""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder
TAGS = ("default_emotion_label", "video_theme")


def load_catalog(path):
    rows = pd.read_csv(path, usecols=["video", *TAGS], dtype="string", na_values=["TESTSUBJECT"])
    for name in ("video", *TAGS):
        rows[name] = rows[name].str.strip().str.casefold().replace("", pd.NA)
    known = rows.dropna(subset=["video"]).groupby("video", sort=True)
    fields = known[list(TAGS)]
    ambiguous = fields.nunique().gt(1)
    return fields.first().mask(ambiguous).fillna("<missing>")


def fit_tags(catalog, train_clips, held_clips):
    train = catalog.reindex(train_clips, fill_value="<missing>")
    test = catalog.reindex(held_clips, fill_value="<missing>")
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train)
    return encoder.transform(train), encoder.transform(test)
