import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import pygrc


def line(x, a, b):
    return a * x + b


X = np.linspace(1, 10, 10)
Y = 2 * X + 1


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    plt.close("all")


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "Rad": X,
            "Vobs": Y,
            "errV": 1.0,
            "Vgas": -X,
            "Vdisk": X,
            "Vbul": 0.0,
            "SBdisk": X,
            "SBbul": 0.0,
        }
    )


def test_fit_with_confidence_band():
    fitter = pygrc.Fit(X, Y, 1, 1)
    m = fitter.fit_lsq(line, [(0, 5), (0, 5)], 0.1)
    assert len(fitter.fit(m, line).axes[0].collections) == 3


def test_list_input_and_array_of_fixed_flags():
    fitter = pygrc.Fit(list(X), list(Y), 1, 1)
    m = fitter.fit_lsq(line, [(0, 5), (0, 5)], 0.1, np.array([False, True]))
    assert m.fixed["b"]


def test_failed_fit_is_returned_not_raised():
    def broken(x, a, b):
        return np.full(x.shape, np.nan)

    assert not pygrc.Fit(X, Y, 1, 1).fit_lsq(broken, [(0, 5), (0, 5)], 1).valid


def test_rotation(data):
    assert pygrc.Plot().rotation(data) is not None


def test_negative_values_stay_on_the_axes(data):
    data["Vgas"] = np.linspace(-5, 5, len(data))
    pygrc.Plot().plot(data, "Rad", "Vgas")
    assert plt.gca().get_ylim()[0] <= -5


def test_extra_columns(data):
    data["q"] = X
    assert pygrc.Plot().plot(data, "Rad", "q") is not None
    assert pygrc.Plot().corr_map(data.assign(name="a")) is not None


def test_reader_methods_work_on_an_instance(data):
    assert pygrc.Reader().len(data) == len(data)


def test_read_one_row_rotmod(tmp_path):
    path = tmp_path / "X_rotmod.dat"
    path.write_text("# Distance = 9.9 Mpc\n# Rad\n1 2 3 4 5 6 7 8\n")
    data = pygrc.Reader.read(path)
    assert data.shape == (1, 8)
    assert data.attrs["distance_mpc"] == 9.9
