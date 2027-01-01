from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from shiplab import images, matching, quality, store

PRODUCT = "GRD/2026/12/31/IW/DV/S1D_IW_GRDH_1SDV_20261231T155602_20261231T155627_006151_00BED8_E9A1"


def test_product_names():
    start, end = images.span(PRODUCT)
    assert (end - start).total_seconds() == 25
    assert images.key(PRODUCT) == "20261231T155602"
    assert images.overhead(PRODUCT)
    assert not images.overhead(PRODUCT.replace("T1556", "T1156"))


def test_wide_images_use_other_bands():
    wide = PRODUCT.replace("/IW/DV/", "/EW/DH/")
    assert images.bands(PRODUCT) == ("iw-vh", "iw-vv")
    assert images.bands(wide) == ("ew-hv", "ew-hh")


def test_which_images_are_left(monkeypatch):
    monkeypatch.setattr(images, "listing", lambda day: [PRODUCT])
    monkeypatch.setattr(images, "share", lambda product: 50.0)
    day, name = "2026-12-31", images.key(PRODUCT)
    assert images.find(day) == []  # no ships were heard yet
    track = pl.DataFrame({"mmsi": [1], "time": [datetime(2026, 12, 31, 15, 50, tzinfo=UTC)], "date": [day]})
    store.replace("silver/tracks", track, "date", day)
    assert images.find(day) == [PRODUCT]
    store.replace("silver/dots", pl.DataFrame({"dot": [0], "image": [name]}), "image", name)
    assert images.find(day) == [PRODUCT]  # it stopped before the matching
    store.replace("gold/matches", pl.DataFrame({"mmsi": [1], "image": [name]}), "image", name)
    assert images.find(day) == []


def test_labels():
    dots = pl.DataFrame({"x": [0.0, 5000.0, 9000.0], "y": [0.0, 0.0, 0.0]})
    ships = [{"m": 7, "dot": [0.0, 0.0]}, {"m": 8, "dot": None}]
    out = matching.label(dots, ships, fixed=np.array([[5100.0, 0.0]]))
    assert out["label"].to_list() == ["ship", "not ship", "unknown"]
    assert out["mmsi"].to_list() == [7, None, None]


@pytest.mark.parametrize(("seen", "passes"), [(20, True), (17, False)])
def test_a_misplaced_image_fails(seen, passes):
    matches = pl.DataFrame(
        dict(
            x=[500000.0] * 20,  # 27 degrees east
            y=[6650000.0] * 20,
            length=[150] * 20,
            minutes_from_image=[0.5] * 20,
            seen=[i < seen for i in range(20)],
        )
    )
    heard = pl.DataFrame({"area": [27.0], "label": ["steady"]})
    if passes:
        assert "20 of 20" in quality.check_match(matches, heard)
    else:
        with pytest.raises(SystemExit, match="misplaced"):
            quality.check_match(matches, heard)
