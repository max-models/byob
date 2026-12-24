import math

import numpy as np
import pytest
from plasmacoll.constants import ELECTRON_MASS, PROTON_MASS

from byob import Background, Probe, UniformGrid, Wall, fill_probes, sheath_drop
from byob.sheath import PlasmaState


class HalfSpace:
    """Solid for x < x0; the signed distance is exact."""

    def __init__(self, x0):
        self.x0 = x0

    def signed_distance(self, points):
        return np.asarray(points)[0] - self.x0


GRID = UniformGrid((0.0, 0.0), (0.1, 0.05), (41, 21))


def uniform_probes(n=1e17, te=2.0, ti=0.5):
    centre = (0.05, 0.025)
    return [
        Probe("density", centre, n),
        Probe("electron_temperature", centre, te),
        Probe("ion_temperature", centre, ti),
    ]


def test_harmonic_fill_hits_probes_without_overshoot():
    probes = [Probe("density", (0.0, 0.0), 1e16), Probe("density", (0.1, 0.05), 1e18)]
    values = fill_probes(GRID, probes, method="harmonic")
    assert values[0, 0] == pytest.approx(1e16)
    assert values[-1, -1] == pytest.approx(1e18)
    assert values.min() >= 1e16 * (1 - 1e-12)
    assert values.max() <= 1e18 * (1 + 1e-12)


def test_biharmonic_passes_through_probes_smoothly():
    probes = [
        Probe("density", (0.02, 0.02), 1e16),
        Probe("density", (0.08, 0.03), 1e18),
        Probe("density", (0.05, 0.04), 1e17),
    ]
    values = fill_probes(GRID, probes)
    for p in probes:
        assert values[GRID.nearest_node(p.position)] == pytest.approx(p.value)
    # no cusp: the neighbours of a probe node straddle it, unlike the harmonic fill
    i, j = GRID.nearest_node(probes[2].position)
    log = np.log(values)
    assert min(log[i - 1, j], log[i + 1, j]) < log[i, j]
    assert log[i, j] < max(log[i - 1, j], log[i + 1, j])


def test_fill_probes_unreached_region_is_nan():
    solid = np.zeros(GRID.num_gridpoints, dtype=bool)
    solid[20, :] = True  # a wall splitting the domain
    values = fill_probes(GRID, [Probe("density", (0.01, 0.01), 1e17)], solid=solid)
    assert np.all(np.isnan(values[21:]))
    assert np.allclose(values[:20], 1e17)


def test_floating_sheath_drop_hydrogen():
    bulk = PlasmaState(
        np.array([1e17]), np.array([2.0]), np.array([0.0]), np.array([0.0])
    )
    drop = sheath_drop(Wall(HalfSpace(0.0)), bulk, PROTON_MASS)
    expected = 0.5 * 2.0 * math.log(PROTON_MASS / (2 * math.pi * ELECTRON_MASS))
    assert drop[0] == pytest.approx(expected)  # about 2.8 Te


def test_floating_wall_potential_and_field():
    te = 2.0
    wall = Wall(HalfSpace(0.01))
    bg = Background.build(GRID, uniform_probes(te=te, ti=0.5), [wall])
    bulk = bg.evaluate([[0.08, 0.025]])
    assert bulk["potential"][0] == pytest.approx(0.0, abs=1e-6)
    at_wall = bg.evaluate([[0.01, 0.025]])
    drop = (
        0.5
        * te
        * math.log(PROTON_MASS / (2 * math.pi * ELECTRON_MASS * (1 + 0.5 / te)))
    )
    assert at_wall["potential"][0] == pytest.approx(-0.5 * te - drop)
    assert at_wall["ion_density"][0] > at_wall["electron_density"][0]

    # field points into the wall (-x) near it and is consistent with -dphi/dx
    x = 0.01 + 1e-6
    e = bg.electric_field([[x, 0.025]])[0]
    h = 1e-9
    phi = bg.evaluate([[x - h, 0.025], [x + h, 0.025]])["potential"]
    assert e[0] < 0
    assert e[0] == pytest.approx(-(phi[1] - phi[0]) / (2 * h), rel=1e-3)
    assert e[1] == pytest.approx(0.0, abs=1e-6)


def test_biased_wall_above_plasma_has_no_sheath():
    wall = Wall(HalfSpace(0.01), kind="biased", bias=100.0)
    bg = Background.build(GRID, uniform_probes(), [wall])
    at_wall = bg.evaluate([[0.01, 0.025]])
    assert at_wall["potential"][0] == pytest.approx(-1.0)  # presheath only


def test_profile_is_plasmacoll_profile():
    from plasmacoll.background import Profile

    bg = Background.build(GRID, uniform_probes(), [Wall(HalfSpace(0.01))])
    profile = bg.profile("electron_density")
    assert isinstance(profile, Profile)
    assert profile.max_factor == pytest.approx(1.0)
    assert np.all(profile(np.array([[0.05, 0.02], [0.0101, 0.02]])) <= 1.0)


def test_fill_probes_rejects_bad_probes():
    with pytest.raises(ValueError, match="at least one probe"):
        fill_probes(GRID, [])
    with pytest.raises(ValueError, match="positive"):
        fill_probes(GRID, [Probe("density", (0.05, 0.025), 0.0)])
    solid = np.zeros(GRID.num_gridpoints, dtype=bool)
    solid[:5] = True
    with pytest.raises(ValueError, match="inside a wall"):
        fill_probes(GRID, [Probe("density", (0.0, 0.0), 1e17)], solid=solid)
    with pytest.raises(ValueError, match="no 'ion_temperature' probe"):
        Background.build(GRID, uniform_probes()[:2])


def test_wall_rejects_unknown_kind():
    for kind in ("Floating", "grounded", None):
        with pytest.raises(ValueError, match="'floating' or 'biased'"):
            Wall(HalfSpace(0.01), kind=kind)


OUTSIDE = [(5.0, 2.5), (-0.001, 0.025), (0.05, 0.051), (math.nan, 0.025)]


@pytest.mark.parametrize("position", OUTSIDE)
def test_fill_probes_rejects_a_probe_outside_the_grid(position):
    with pytest.raises(ValueError, match="outside the grid") as error:
        fill_probes(GRID, [Probe("density", position, 1e17)])
    assert str(position) in str(error.value)


@pytest.mark.parametrize("position", OUTSIDE)
@pytest.mark.parametrize("quantity", ["density", "potential"])
def test_build_rejects_a_probe_outside_the_grid(quantity, position):
    probes = [*uniform_probes(), Probe(quantity, position, 1.0)]
    with pytest.raises(ValueError, match=f"{quantity}.*outside the grid"):
        Background.build(GRID, probes)


def test_probe_on_a_bound_is_accepted_despite_rounding():
    rounding = 1e-9 * GRID.spacing
    lower = tuple(np.array(GRID.lower_bound) - rounding)
    upper = tuple(np.array(GRID.upper_bound) + rounding)
    probes = [Probe("density", lower, 1e16), Probe("density", upper, 1e18)]
    values = fill_probes(GRID, probes)
    assert values[0, 0] == pytest.approx(1e16)
    assert values[-1, -1] == pytest.approx(1e18)
    just_outside = (GRID.upper_bound[0] + 1e-3 * GRID.spacing[0], 0.025)
    with pytest.raises(ValueError, match="outside the grid"):
        fill_probes(GRID, [Probe("density", just_outside, 1e17)])


@pytest.mark.parametrize("position", [(0.05,), (0.05, 0.025, 0.0)])
def test_probe_needs_one_component_per_dimension(position):
    with pytest.raises(ValueError, match="needs 2 components"):
        fill_probes(GRID, [Probe("density", position, 1e17)])
    with pytest.raises(ValueError, match="needs 2 components"):
        Background.build(GRID, [*uniform_probes(), Probe("potential", position, 1.0)])


def test_build_rejects_an_unknown_quantity():
    probe = Probe("plasma_potential", (0.05, 0.025), 30.0)
    with pytest.raises(ValueError, match="'plasma_potential'.*'potential'"):
        Background.build(GRID, [*uniform_probes(), probe])
    assert np.allclose(fill_probes(GRID, [probe]), 30.0)  # takes any name


class Slab:
    """Solid for x0 < x < x1, splitting the domain."""

    def __init__(self, x0, x1):
        self.x0, self.x1 = x0, x1

    def signed_distance(self, points):
        x = np.asarray(points)[0]
        return np.maximum(self.x0 - x, x - self.x1)


def test_build_rejects_a_potential_probe_without_density():
    wall = Wall(Slab(0.06, 0.07))
    for x in (0.065, 0.09):  # in the wall, in the region without a density probe
        probes = [*uniform_probes(), Probe("potential", (x, 0.025), 30.0)]
        with pytest.raises(ValueError, match="inside a wall or in a region without"):
            Background.build(GRID, probes, [wall])
    probes = [*uniform_probes(), Probe("potential", (0.02, 0.025), 30.0)]
    potential = Background.build(GRID, probes, [wall]).bulk["potential"]
    assert potential[8, 10] == pytest.approx(30.0)


def test_uniform_grid_from_grid():
    class Grid:
        lower_bound, upper_bound, num_gridpoints = (0, 0), (0.1, 0.05), (41, 21)

    grid = UniformGrid.from_grid(Grid())
    assert grid == GRID
    assert grid.ndim == 2


def test_sample_masks_the_wall_and_sets_units():
    background = Background.build(
        GRID, uniform_probes(), [Wall(HalfSpace(0.02), "floating")]
    )
    line = background.sample(y=0.025, resolution=16)
    assert line["potential"].dims == ("x",)
    assert line["electric_field"].dims == ("component", "x")
    assert line["potential"].attrs["units"] == "V"
    inside = line["x"].values < 0.02
    assert np.all(np.isnan(line["potential"].values[inside]))
    assert np.all(np.isfinite(line["potential"].values[~inside]))
    plane = Background.build(GRID, uniform_probes()).sample(resolution=8)
    assert plane["density"].shape == (8, 8)
    assert plane["electric_field"].sizes["component"] == 2
