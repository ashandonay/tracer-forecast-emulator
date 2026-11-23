"""util.check_checkpoint_coords: a bao Fourier checkpoint must name its coordinates.

The Fourier quantity names were swapped: `fourier` once meant theta's
coordinates and now means DESI's fiducial ones. A checkpoint written before the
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


@pytest.mark.parametrize("quantity,coords", [("fourier", "fiducial"),
                                             ("fourier_thetacoords", "theta")])
def test_matching_coords_pass(quantity, coords):
    util.check_checkpoint_coords({"analysis": "bao", "coords": coords}, quantity)


@pytest.mark.parametrize("ckpt", [{"analysis": "bao"},
                                  {"analysis": "bao", "coords": None},
                                  {"analysis": "bao", "coords": "theta"}])
def test_unmigrated_or_wrong_coords_refused(ckpt):
    with pytest.raises(ValueError, match="quantity rename"):
        util.check_checkpoint_coords(ckpt, "fourier")


@pytest.mark.parametrize("ckpt,quantity", [({"analysis": "bao"}, "config"),
                                           ({"analysis": "bao"}, "covar"),
                                           ({"analysis": "shapefit"}, "covar")])
def test_other_quantities_need_no_coords(ckpt, quantity):
    util.check_checkpoint_coords(ckpt, quantity)
