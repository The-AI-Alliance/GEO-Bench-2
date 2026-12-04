# Copyright (c) 2025 GeoBenchV2. All rights reserved.
# Licensed under the Apache License 2.0.

"""BenV2 Tests."""

import os
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch
from pytest import MonkeyPatch
from torchgeo.datasets import DatasetNotFoundError

from geobench_v2.datamodules import GeoBenchBENV2DataModule
from geobench_v2.datasets import GeoBenchBENV2


@pytest.fixture(
    params=[
        {"s2": ["B02", "B03", "B04", 0.0], "s1": ["VV", "VH", -1.0]},
        {"s2": ["B04", "B03", "B02"]},
    ]
)
def band_order(request):
    """Parameterized band configuration with different configurations."""
    return request.param


@pytest.fixture
def datamodule(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    band_order: dict[str, Sequence[str | float]],
):
    """Initialize BENV2 datamodule with test configuration."""
    monkeypatch.setattr(GeoBenchBENV2, "paths", ["benv2.tortilla"])
    monkeypatch.setattr(
        GeoBenchBENV2, "url", os.path.join("tests", "data", "benv2", "{}")
    )
    monkeypatch.setattr(
        GeoBenchBENV2,
        "sha256str",
        ["0ec9bf297bdb945db714923ed3220b156e9f3cae482046f732086efda1f09ec6"],
    )
    dm = GeoBenchBENV2DataModule(
        img_size=74,
        batch_size=4,
        eval_batch_size=2,
        num_workers=0,
        pin_memory=False,
        band_order=band_order,
        root=tmp_path,
        metadata=["lon", "lat"],
        download=True,
    )
    dm.setup("fit")
    dm.setup("test")

    return dm


class TestBENV2DataModule:
    """Test cases for BENV2 datamodule functionality."""

    def test_s1_band_order(self, datamodule):
        """Test that S1 band names select the right file channels.

        The S1 files are stored as VH, VV.
        """
        ds = datamodule.train_dataset
        planes = torch.arange(2.0).reshape(2, 1, 1).expand(2, 8, 8)
        out = ds.rearrange_bands({"s1": planes}, {"s1": ["VV", "VH"]})
        (image,) = out.values()
        assert image[:, 0, 0].tolist() == [1.0, 0.0]

    def test_loaders(self, datamodule):
        """Test if dataloaders are created successfully."""
        assert len(datamodule.train_dataloader()) > 0
        assert len(datamodule.val_dataloader()) > 0
        assert len(datamodule.test_dataloader()) > 0

    def test_load_batch_and_check_dims(self, datamodule):
        """Test loading a batch."""
        train_batch = next(iter(datamodule.train_dataloader()))
        assert isinstance(train_batch, dict)

        expected_dims = {
            f"image_{modality}": (
                datamodule.batch_size,
                len(band_names),
                datamodule.img_size,
                datamodule.img_size,
            )
            for modality, band_names in datamodule.band_order.items()
        }
        expected_dims["label"] = (datamodule.batch_size, datamodule.num_classes)

        for key, expected_shape in expected_dims.items():
            assert train_batch[key].shape == expected_shape, (
                f"Wrong shape for {key}: got {train_batch[key].shape}, expected {expected_shape}"
            )

        assert "lon" in train_batch
        assert "lat" in train_batch
        assert train_batch["lon"].shape == (datamodule.batch_size,)
        assert train_batch["lat"].shape == (datamodule.batch_size,)

    def test_batch_visualization(self, datamodule):
        """Test batch visualization."""
        fig, batch = datamodule.visualize_batch("train")
        assert isinstance(fig, plt.Figure)
        assert isinstance(batch, dict)

        fig.savefig(os.path.join("tests", "data", "benv2", "test_batch.png"))
        plt.close(fig)

    def test_geospatial_distribution(self, datamodule):
        """Test geospatil distribution plot."""
        fig = datamodule.visualize_geospatial_distribution()
        assert isinstance(fig, plt.Figure)
        fig.savefig(os.path.join("tests", "data", "benv2", "test_geospatial.png"))
        plt.close(fig)

    def test_not_downloaded(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetNotFoundError, match="Dataset not found"):
            GeoBenchBENV2(tmp_path, split="train")
