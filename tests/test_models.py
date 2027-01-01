import numpy as np
import pandas as pd
import pytest

import pygrc
from pygrc import models


def galaxy(bulge=0.0):
    r = np.linspace(0.5, 20, 25)
    x = r / 3
    data = pd.DataFrame(
        {
            "Rad": r,
            "Vgas": np.linspace(-5, 40, r.size),
            "Vdisk": 150 * np.sqrt(x**2 / (1 + x**3)),
            "Vbul": bulge / np.sqrt(r),
            "errV": 3.0,
        }
    )
    data["Vobs"] = models.nfw(data)(r, 0.5, 0.7, 150.0, 8.0)
    return data


def test_negative_gas_reduces_baryonic_velocity():
    data = pd.DataFrame({"Vgas": [-10.0], "Vdisk": [20.0], "Vbul": [0.0]})
    assert models.v_baryon_squared(data, 1.0)[0] == 300.0


def test_mond_limits():
    r = 10.0
    assert models.mond_velocity(r, 1e8, interpolation="rar") == pytest.approx(1e4)
    v2_bar = 1.0
    deep = (v2_bar * models.A0 * r * models.KPC_IN_M / 1e6) ** 0.25
    for interpolation in ("simple", "standard", "rar"):
        velocity = models.mond_velocity(r, v2_bar, interpolation=interpolation)
        assert velocity == pytest.approx(deep, rel=0.01)
    assert models.mond_velocity(r, 0.0) == 0


def test_nfw_equals_v200_at_r200():
    v200 = 150.0
    assert models.nfw_halo(v200 / (10 * 0.073), v200, 10) == pytest.approx(v200)


@pytest.mark.parametrize("halo", [models.iso_halo, models.burkert_halo])
def test_cored_halo_is_solid_body_at_centre(halo):
    r, rho0 = 1e-3, 5e7
    expected = np.sqrt(4 / 3 * np.pi * models.G * rho0) * r
    assert halo(r, rho0, 5.0) == pytest.approx(expected, rel=1e-3)


def test_fit_galaxy_recovers_halo():
    m, function = pygrc.fit_galaxy(galaxy(), "nfw", priors=False)
    assert m.valid
    assert m.fixed["ml_bulge"]
    assert m.fval < 1e-2


def test_fit_galaxy_with_bulge_frees_ml_bulge():
    m, _ = pygrc.fit_galaxy(galaxy(bulge=80.0), "nfw")
    assert not m.fixed["ml_bulge"]


def test_unknown_model():
    with pytest.raises(ValueError):
        pygrc.fit_galaxy(galaxy(), "mog")
