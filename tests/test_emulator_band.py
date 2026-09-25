"""`util.parse_band` / `band_mask`: the region emulator error is reported in.

The band used to be one interval on one named input, and a name that was not an
input silently reported the FULL box as if it were the band -- which is how the
shapefit v4 searches ran with no band statistics at all (shapefit has no Om
column). These pin that a missing input raises, and that a multi-range band is
the intersection.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import util

NAMES = ["N_tracers", "omega_cdm", "h"]
X = np.array([[1.0, 0.12, 0.67],    # in both ranges
              [1.0, 0.12, 0.90],    # omega_cdm in, h out
              [1.0, 0.50, 0.67],    # omega_cdm out, h in
              [1.0, 0.20, 0.80]])   # both on the (exclusive) upper edge


def test_parse_band_forms():
    assert util.parse_band(["Om:0.25,0.45"]) == [("Om", 0.25, 0.45)]
    assert util.parse_band("h:0.6,0.8") == [("h", 0.6, 0.8)]
    for off in (None, [], ["none"], "NONE"):
        assert util.parse_band(off) == []
    with pytest.raises(ValueError, match="PARAM:LO,HI"):
        util.parse_band(["omega_cdm0.1,0.2"])


def test_band_mask_is_the_intersection_of_every_range():
    band = util.parse_band(util.DEFAULT_BANDS["shapefit"])
    np.testing.assert_array_equal(util.band_mask(X, NAMES, band),
                                  [True, False, False, False])
    assert util.band_mask(X, NAMES, []) is None


def test_band_on_an_input_that_is_not_there_raises():
    with pytest.raises(ValueError, match=r"\['Om'\] are not inputs here"):
        util.band_mask(X, NAMES, util.parse_band(util.DEFAULT_BANDS["bao"]))


def test_shapefit_default_band_is_in_its_own_inputs():
    """Judged in the full-shape basis, not a derived Om."""
    names = {b[0] for b in util.parse_band(util.DEFAULT_BANDS["shapefit"])}
    assert names == {"omega_cdm", "h"}
