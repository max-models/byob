"""The analytic magnetron potential of Costin and Minea (2023)."""

import numpy as np
import pytest

from byob import MagnetronPotential
from byob.magnetron import axial_field, axial_potential, child_langmuir_thickness

ARGON = 39.948 * 1.66053906660e-27
CURRENT = 0.025
DENSITY = 48.6  # A/m^2, the racetrack ion current density that gives Z_CS = 0.6 mm


def paper_case(**changes):
    """The PIC case of the paper on a uniformly eroded circular target with j_i = DENSITY."""
    radius = np.sqrt(CURRENT / (DENSITY * np.pi))
    values = dict(
        discharge_voltage=323.0,
        discharge_current=CURRENT,
        plasma_potential=9.0,
        edge=11.5e-3,
        intercept=190.0,
        radii=np.array([0.0, radius]),
        erosion=np.array([1.0, 1.0]),
        ion_mass=ARGON,
    )
    values.update(changes)
    return MagnetronPotential(**values)


def gaussian_case(exponent=2, **changes):
    """A Gaussian racetrack, as in the paper's Fig. 3."""
    radii = np.linspace(0.0, 0.025, 201)
    erosion = np.exp(-(((radii - 0.012) / 0.003) ** 2)) + 1e-3
    return paper_case(radii=radii, erosion=erosion, exponent=exponent, **changes)


def test_paper_case():
    case = paper_case()
    np.testing.assert_allclose(case.ion_current_density(0.0), DENSITY, rtol=1e-12)
    thickness = case.sheath_thickness(0.0)
    assert thickness == pytest.approx(0.6e-3, rel=0.01)
    drop = case.ionization_drop(thickness)
    assert drop == pytest.approx(170.7, abs=0.5)
    assert 323.0 + 9.0 - drop == pytest.approx(161.3, abs=0.5)


def test_fixed_point():
    case = gaussian_case()
    r = np.linspace(0.0, 0.024, 97)
    thickness = case.sheath_thickness(r)
    voltage = 323.0 + 9.0 - case.ionization_drop(thickness)
    expected = child_langmuir_thickness(voltage, case.ion_current_density(r), ARGON)
    inside = thickness < case.edge
    assert inside.sum() > 50
    np.testing.assert_allclose(thickness[inside], expected[inside], rtol=1e-10)


@pytest.mark.parametrize("exponent", [1, 2])
def test_continuity(exponent):
    case = gaussian_case(exponent)
    r = np.linspace(0.0, 0.02, 41)
    edge = case.sheath_thickness(r)
    # where the sheath is capped at Z_IR the n = 1 field jumps to 0, as in the paper
    inside = edge < case.edge
    assert inside.sum() > 10
    r, edge = r[inside], edge[inside]
    below, above = edge * (1 - 1e-12), edge
    for quantity in (case.potential, case.axial_field):
        np.testing.assert_allclose(quantity(r, below), quantity(r, above), rtol=1e-9)
    np.testing.assert_allclose(case.potential(r, 0.0), -323.0, rtol=1e-12)
    top = case.edge * (1 - 1e-12)
    np.testing.assert_allclose(case.potential(r, top), 9.0, atol=1e-6)
    if exponent == 2:  # the linear IR field reaches 0 at Z_IR, continuous with the bulk
        np.testing.assert_allclose(case.axial_field(r, top), 0.0, atol=1e-6)


def test_field_is_minus_gradient():
    case = gaussian_case()
    z = np.linspace(1e-5, 0.0114, 4001)
    potential = case.potential(0.012, z)
    field = case.axial_field(0.012, z)
    numerical = -np.gradient(potential, z)
    edge = case.sheath_thickness(0.012)
    smooth = np.abs(z - edge) > 2 * (z[1] - z[0])
    np.testing.assert_allclose(
        numerical[smooth][1:-1], field[smooth][1:-1], rtol=1e-3, atol=10
    )


def test_above_ionization_region():
    case = gaussian_case(exponent=1)
    z = np.array([case.edge, 0.02, 1.0])
    np.testing.assert_array_equal(case.potential(0.0, z), 9.0)
    np.testing.assert_array_equal(case.axial_field(0.0, z), 0.0)


@pytest.mark.parametrize("secondary_yield", [0.0, 0.1])
def test_circular_normalisation(secondary_yield):
    case = gaussian_case(secondary_yield=secondary_yield)
    r = np.linspace(0.0, 0.025, 200001)
    total = np.trapezoid(case.ion_current_density(r) * 2 * np.pi * r, r)
    assert total == pytest.approx(CURRENT / (1 + secondary_yield), rel=1e-9)


def test_rectangular_normalisation():
    radii = np.array([0.0, 0.01, 0.02])
    case = paper_case(
        radii=radii,
        erosion=np.array([0.0, 1.0, 0.5]),
        target="rectangular",
        target_length=0.09,
    )
    x = np.linspace(0.0, 0.02, 200001)
    weight = 2 * (0.09 - 0.04 + 4 * x)
    total = np.trapezoid(case.ion_current_density(x) * weight, x)
    assert total == pytest.approx(CURRENT, rel=1e-9)
    # the same weight covers the whole L x w target
    assert np.trapezoid(weight, x) == pytest.approx(0.09 * 0.04, rel=1e-12)


def test_simpson_is_exact():
    case = paper_case(radii=np.array([0.0, 0.01]), erosion=np.array([0.0, 1.0]))
    # chi = r / 0.01, so int chi 2 pi r dr = 2 pi 0.01^2 / 3
    k = case.ion_current_density(0.01)
    assert k * 2 * np.pi * 0.01**2 / 3 == pytest.approx(CURRENT, rel=1e-13)


def test_symmetric():
    case = gaussian_case()
    r = np.linspace(0.0, 0.02, 11)
    np.testing.assert_array_equal(case.sheath_thickness(-r), case.sheath_thickness(r))
    np.testing.assert_array_equal(case.potential(-r, 1e-3), case.potential(r, 1e-3))


def test_no_erosion_caps_sheath():
    radii = np.array([0.0, 0.01, 0.02])
    case = paper_case(radii=radii, erosion=np.array([0.0, 1.0, 0.0]))
    r = np.array([0.0, 0.03])
    np.testing.assert_array_equal(case.ion_current_density(r), 0.0)
    np.testing.assert_array_equal(case.sheath_thickness(r), case.edge)
    np.testing.assert_array_equal(case.ionization_drop(case.sheath_thickness(r)), 0.0)
    z = np.array([0.0, 0.5 * case.edge, case.edge])
    potential = case.potential(0.0, z)
    assert potential[0] == pytest.approx(-323.0)
    assert -323.0 < potential[1] < 9.0
    assert potential[2] == pytest.approx(9.0)


def test_nan_positions():
    case = gaussian_case()
    potential = case.potential(np.array([np.nan, 0.012]), np.array([1e-3, np.nan]))
    assert np.isnan(potential).all()
    assert np.isnan(case.sheath_thickness(np.nan))


def test_negative_height():
    with pytest.raises(ValueError, match="z must not be negative"):
        gaussian_case().potential(0.0, -1e-6)


def test_broadcast_and_float32():
    case = gaussian_case()
    r = np.linspace(0.0, 0.02, 5, dtype=np.float32)
    z = np.linspace(0.0, 0.01, 3, dtype=np.float32)[:, None]
    potential = case.potential(r, z)
    assert potential.shape == (3, 5)
    assert potential.dtype == np.float64
    assert np.ndim(case.potential(0.0, 0.0)) == 0


def test_axial_functions_broadcast():
    z = np.linspace(0.0, 0.012, 7)
    args = (5e-4, 323.0, 9.0, 190.0, 11.5e-3)
    assert axial_potential(z, *args).shape == z.shape
    assert axial_field(z, *args, exponent=1).shape == z.shape


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"discharge_voltage": 0.0}, "discharge_voltage"),
        ({"discharge_current": -1.0}, "discharge_current"),
        ({"edge": 0.0}, "edge"),
        ({"intercept": -1.0}, "intercept must not be negative"),
        ({"intercept": 400.0}, "intercept must be below"),
        ({"secondary_yield": -0.1}, "secondary_yield"),
        ({"ion_mass": 0.0}, "ion_mass"),
        ({"exponent": 3}, "exponent"),
        ({"target": "oval"}, "target"),
        ({"radii": np.array([0.0])}, "same shape"),
        ({"radii": np.array([0.001, 0.01])}, "radii must start at 0"),
        ({"radii": np.array([0.0, 0.0])}, "radii must start at 0"),
        ({"erosion": np.array([1.0, -1.0])}, "erosion"),
        ({"erosion": np.array([0.0, 0.0])}, "erosion"),
        ({"target": "rectangular"}, "rectangular"),
        ({"target": "rectangular", "target_length": 0.001}, "rectangular"),
    ],
)
def test_invalid_inputs(changes, message):
    with pytest.raises(ValueError, match=message):
        paper_case(**changes)
