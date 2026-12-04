# Copyright (c) 2025 GeoBenchV2. All rights reserved.
# Licensed under the Apache License 2.0.

import gzip
import pickle
from datetime import date

import pytest

from geobench_v2.generate_benchmark.source_metadata import (
    classification_label,
    extract_grid_data,
)


def test_classification_label_ignores_band_objects():
    metadata = {"label": 4, "01 - VH.Real": {"date": date(2017, 1, 1)}}
    assert classification_label(str(pickle.dumps(metadata, protocol=4))) == 4


@pytest.mark.parametrize("metadata", [{"band": {"label": 2}}, {"label": [2]}])
def test_rejects_non_scalar_or_nested_label(metadata):
    with pytest.raises(ValueError, match="classification label"):
        classification_label(str(pickle.dumps(metadata, protocol=4)))


def test_rejects_unrecognized_grid(tmp_path):
    path = tmp_path / "KuroV2_grid_dict_test_0_100.gz"
    path.write_bytes(gzip.compress(pickle.dumps({})))
    with pytest.raises(ValueError, match="SHA-256"):
        extract_grid_data(str(path))
