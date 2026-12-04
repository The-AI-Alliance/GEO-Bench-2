# Copyright (c) 2025 GeoBenchV2. All rights reserved.
# Licensed under the Apache License 2.0.

"""Read the legacy metadata shipped with GEO-Bench v1.0 and Kuro Siwo."""

import ast
import gzip
import hashlib
import io
import pickle
import pickletools
from itertools import islice
from pathlib import Path

# Orion-AI-Lab/KuroSiwo@4347ed1, pickle/KuroV2_grid_dict_test_0_100.gz
_KURO_GRID_SHA256 = "dfc6e9a752d05aaa0a38c3fd6c18ce12e090f95635e5e4709025cb8512f020ad"


def classification_label(attribute: str) -> int:
    """Read the leading integer label in a v1.0 ForestNet or So2Sat HDF5 attribute."""
    # The producer writes {"label": int, ...band objects...} with protocol 4.
    # Inspect only that fixed prefix; never unpickle the remaining metadata.
    prefix = [
        (op.name, arg)
        for op, arg, _ in islice(pickletools.genops(ast.literal_eval(attribute)), 8)
    ]
    match prefix:
        case [
            ("PROTO", 4),
            ("FRAME", _),
            ("EMPTY_DICT", _),
            ("MEMOIZE", _),
            ("MARK", _),
            ("SHORT_BINUNICODE", "label"),
            ("MEMOIZE", _),
            ("BININT1", label),
        ]:
            return label
        case _:
            raise ValueError("Expected a leading GEO-Bench v1.0 classification label")


def extract_grid_data(path: str) -> list[dict]:
    """Extract rows from the exact published Kuro Siwo test grid."""
    compressed = Path(path).read_bytes()
    if hashlib.sha256(compressed).hexdigest() != _KURO_GRID_SHA256:
        raise ValueError(f"{path}: SHA-256 does not match the published Kuro Siwo grid")
    # Only the verified bytes reach pickle; do not reopen the input path.
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        grid = pickle.load(stream)  # noqa: S301
    return [
        {
            "hex": key,
            "event_id": entry["info"]["actid"],
            "aoi": "{:02d}".format(entry["info"]["aoiid"]),
            "grid_id": entry["info"]["grid_id"],
        }
        for key, entry in grid.items()
    ]
