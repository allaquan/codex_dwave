"""Small helpers for safe, pickle-free result files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def read_json_field(archive, name):
    return json.loads(str(np.asarray(archive[name]).item()))


def load_result(path):
    """Load an NPZ and decode its JSON metadata into a plain dictionary."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        result = {name: archive[name].copy() for name in archive.files
                  if not name.endswith("_json")}
        for name in archive.files:
            if name.endswith("_json"):
                result[name[:-5]] = read_json_field(archive, name)
    result["source_path"] = str(path.resolve())
    return result
