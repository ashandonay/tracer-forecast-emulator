"""util.check_checkpoint_coords: a checkpoint of a coordinate quantity (bao
Fourier, shapefit covar) must name its coordinates.

The quantity names were swapped: bao `fourier` and shapefit `covar` once meant
theta's coordinates and now mean DESI's fiducial ones. A checkpoint written before the
rename and never migrated still says `quantity: fourier` and would be scored in
the wrong coordinates without anything raising, so eval refuses a Fourier
checkpoint whose recorded `coords` is missing or disagrees.
"""
import pytest

from tracer_forecast_emulator import util


def test_quantity_names():
    # Stated, not derived: these are directory names on disk and in bedcosmo's
    # emulators.yaml.
    assert util.FOURIER_QUANTITY == {"theta": "fourier_thetacoords", "fiducial": "fourier"}
    assert util.fourier_coords("fourier") == "fiducial"
    assert util.fourier_coords("fourier_thetacoords") == "theta"
    assert util.fourier_coords("config") is None
    assert util.fourier_coords("fourier_fidcoords") is None


@pytest.mark.parametrize("analysis,quantity,coords", [
    ("bao", "fourier", "fiducial"), ("bao", "fourier_thetacoords", "theta"),
    ("shapefit", "covar", "fiducial"), ("shapefit", "covar_thetacoords", "theta")])
def test_matching_coords_pass(analysis, quantity, coords):
    util.check_checkpoint_coords({"analysis": analysis, "coords": coords}, quantity)


@pytest.mark.parametrize("ckpt", [{"analysis": "bao"},
                                  {"analysis": "bao", "coords": None},
                                  {"analysis": "bao", "coords": "theta"}])
def test_unmigrated_or_wrong_coords_refused(ckpt):
    with pytest.raises(ValueError, match="quantity rename"):
        util.check_checkpoint_coords(ckpt, "fourier")


@pytest.mark.parametrize("ckpt", [{"analysis": "shapefit"},
                                  {"analysis": "shapefit", "coords": None},
                                  {"analysis": "shapefit", "coords": "theta"}])
def test_unmigrated_or_wrong_shapefit_coords_refused(ckpt):
    with pytest.raises(ValueError, match="quantity rename"):
        util.check_checkpoint_coords(ckpt, "covar")


def test_analysis_argument_wins_over_the_checkpoint():
    # eval knows the analysis; an old checkpoint without the key must not be
    # read as bao (whose 'covar' needs no coordinates).
    with pytest.raises(ValueError, match="quantity rename"):
        util.check_checkpoint_coords({}, "covar", "shapefit")


@pytest.mark.parametrize("ckpt,quantity", [({"analysis": "bao"}, "config"),
                                           ({"analysis": "bao"}, "covar"),
                                           ({"analysis": "shapefit"}, "mean")])
def test_other_quantities_need_no_coords(ckpt, quantity):
    util.check_checkpoint_coords(ckpt, quantity)
