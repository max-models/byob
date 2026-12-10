"""The plasma potential in front of a DC magnetron target, in closed form.

Costin and Minea (2023) describe the steady-state potential of a magnetron discharge in two
regions above the target: the cathode sheath (CS), parabolic in the distance ``z`` to the
target, and the ionization region (IR), a power law in ``z`` that reaches the plasma potential
at the height ``Z_IR``. The two join with a continuous potential and axial field at the sheath
edge ``Z_CS(r)``, whose thickness follows from the Child-Langmuir law with the local ion
current density, taken proportional to the target's erosion profile. Above ``Z_IR`` the
potential is flat.

Positions are in m, potentials in V (the cathode at ``-U_d``), currents in A and fields in
V/m, with ``E_z = -dV/dz``. The radial coordinate is ``r`` on a circular target and ``x``, the
distance to the long centre line, on a rectangular one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from methodcard import Rule, method
from plasmacoll.constants import ELEMENTARY_CHARGE

from byob.sheath import VACUUM_PERMITTIVITY

__all__ = [
    "MagnetronPotential",
    "axial_field",
    "axial_potential",
    "child_langmuir_thickness",
]


def _child_langmuir_rules() -> dict:
    """The SymPy rule of `child_langmuir_thickness` (for the tests)."""
    import sympy

    u, j, mi = sympy.symbols("voltage current_density ion_mass", positive=True)
    eps0, e = sympy.Float(VACUUM_PERMITTIVITY), sympy.Float(ELEMENTARY_CHARGE)
    rule = sympy.sqrt(
        sympy.Rational(4, 9)
        * eps0
        * sympy.sqrt(2 * e / mi)
        * u ** sympy.Rational(3, 2)
        / j
    )
    ranges = {
        "voltage": (10.0, 1000.0),
        "current_density": (1.0, 1.0e4),
        "ion_mass": (1.6e-27, 3.5e-25),
    }
    return {"thickness": Rule(rule, ranges=ranges)}


@method(
    equations={
        "thickness": r"Z_{CS} = \sqrt{\frac49 \varepsilon_0 \left(\frac{2e}{m_i}\right)^{1/2} \frac{U_{CS}^{3/2}}{j_i}}",
    },
    assumptions=(
        r"a collisionless planar sheath of singly charged, cold, unmagnetised ions; the space charge of the ions only",
        r"$j_i = 0$ gives an infinite thickness",
    ),
    references=(
        "[C. Costin and T. M. Minea, Sci. Rep. 13, 15883 (2023)](https://doi.org/10.1038/s41598-023-42949-7), Eq. (7)",
        "[C. D. Child, Phys. Rev. (Series I) 32, 492 (1911)](https://doi.org/10.1103/PhysRevSeriesI.32.492)",
    ),
    symbolic=_child_langmuir_rules,
)
def child_langmuir_thickness(voltage, current_density, ion_mass):
    """Return the thickness (m) of a sheath of ``voltage`` (V) carrying ``current_density`` (A/m^2)."""
    u = np.asarray(voltage, dtype=float)
    j = np.asarray(current_density, dtype=float)
    factor = 4.0 / 9.0 * VACUUM_PERMITTIVITY * np.sqrt(2 * ELEMENTARY_CHARGE / ion_mass)
    with np.errstate(divide="ignore"):
        return np.sqrt(factor * u**1.5 / j)


def _axial_rules(field: bool) -> dict:
    """The SymPy rules of `axial_potential` or `axial_field`: the sheath and the IR."""
    import sympy

    z, zcs, ud, u0, zir, n = sympy.symbols(
        "z thickness discharge_voltage intercept edge exponent", positive=True
    )
    vp = sympy.Symbol("plasma_potential", real=True)
    v_ir = vp - u0 * ((zir - z) / zir) ** n
    e_ir = -sympy.diff(v_ir, z)
    v_edge, e_edge = v_ir.subs(z, zcs), e_ir.subs(z, zcs)
    s = (zcs - z) / zcs
    a = -(ud + v_edge + e_edge * zcs)
    v_cs = a * s**2 + e_edge * zcs * s + v_edge
    e_cs = 2 * a / zcs * s + e_edge
    common = {
        "thickness": (4.0e-4, 6.0e-4),
        "discharge_voltage": (100.0, 1000.0),
        "plasma_potential": (-10.0, 20.0),
        "intercept": (0.0, 90.0),
        "edge": (0.011, 0.02),
        "exponent": (1.0, 2.0),
    }
    target = axial_field if field else axial_potential

    def ionization(z, intercept, edge, exponent, plasma_potential=0.0):
        # the IR does not depend on the sheath: any thickness below z, any U_d
        return target(
            z, 1.0e-4, 300.0, plasma_potential, intercept, edge, exponent=exponent
        )

    # z below the sheath edge for the sheath rule, between the edge and Z_IR for the IR one
    return {
        "sheath": Rule(
            e_cs if field else v_cs, ranges={"z": (1.0e-5, 4.0e-4), **common}
        ),
        "ionization": Rule(
            e_ir if field else v_ir, ionization, {"z": (6.0e-4, 0.0105), **common}
        ),
    }


def _axial_potential_rules() -> dict:
    """The SymPy rules of `axial_potential` (for the tests)."""
    return _axial_rules(field=False)


def _axial_field_rules() -> dict:
    """The SymPy rules of `axial_field` (for the tests)."""
    return _axial_rules(field=True)


def _ionization(z, plasma_potential, intercept, edge, exponent):
    """Return the IR potential and axial field at ``z``, flat above ``edge``."""
    depth = np.clip((edge - z) / edge, 0.0, None)
    potential = plasma_potential - intercept * depth**exponent
    field = -exponent * intercept / edge * depth ** (exponent - 1)
    return potential, np.where(depth > 0, field, 0.0)


@method(
    equations={
        "ionization": r"V_{IR}(z) = V_p - U_0 \left(\frac{Z_{IR} - z}{Z_{IR}}\right)^n, \quad Z_{CS} \le z < Z_{IR}; \qquad V = V_p, \quad z \ge Z_{IR}",
        "sheath": r"V_{CS}(z) = a\, s^2 + b\, s + c, \quad s = \frac{Z_{CS} - z}{Z_{CS}}, \qquad a = -\big(U_d + V_{IR}(Z_{CS}) + E_{IR}(Z_{CS}) Z_{CS}\big), \quad b = E_{IR}(Z_{CS}) Z_{CS}, \quad c = V_{IR}(Z_{CS})",
    },
    assumptions=(
        r"$n = 1$ (constant IR field) or $n = 2$ (linear IR field, continuous with the field-free bulk)",
        r"$V$ and $E_z$ continuous at $Z_{CS}$, $V = -U_d$ at the cathode $z = 0$",
        r"a convex IR potential (net positive space charge): $B_{RT}/p$ below about 0.1 T/Pa",
    ),
    references=(
        "[C. Costin and T. M. Minea, Sci. Rep. 13, 15883 (2023)](https://doi.org/10.1038/s41598-023-42949-7), Eqs. (1a), (3a)-(6a)",
    ),
    symbolic=_axial_potential_rules,
)
def axial_potential(
    z, thickness, discharge_voltage, plasma_potential, intercept, edge, *, exponent=2
):
    """Return the potential (V) at heights ``z`` (m) above the target, for a sheath ``thickness``."""
    z, zcs = np.broadcast_arrays(np.asarray(z, float), np.asarray(thickness, float))
    v_edge, e_edge = _ionization(zcs, plasma_potential, intercept, edge, exponent)
    s = (zcs - z) / zcs
    a = -(discharge_voltage + v_edge + e_edge * zcs)
    sheath = a * s**2 + e_edge * zcs * s + v_edge
    ionization = _ionization(z, plasma_potential, intercept, edge, exponent)[0]
    return np.where(np.isnan(zcs), np.nan, np.where(z < zcs, sheath, ionization))


@method(
    equations={
        "ionization": r"E_{IR}(z) = -n \frac{U_0}{Z_{IR}} \left(\frac{Z_{IR} - z}{Z_{IR}}\right)^{n-1}, \quad Z_{CS} \le z < Z_{IR}; \qquad E_z = 0, \quad z \ge Z_{IR}",
        "sheath": r"E_{CS}(z) = \frac{2a}{Z_{CS}}\, s + E_{IR}(Z_{CS})",
    },
    assumptions=(r"$E_z = -\partial V / \partial z$, the axial component only",),
    references=(
        "[C. Costin and T. M. Minea, Sci. Rep. 13, 15883 (2023)](https://doi.org/10.1038/s41598-023-42949-7), Eqs. (1b), (3b), (6b)",
    ),
    symbolic=_axial_field_rules,
)
def axial_field(
    z, thickness, discharge_voltage, plasma_potential, intercept, edge, *, exponent=2
):
    """Return the axial field ``E_z`` (V/m) at heights ``z`` (m), for a sheath ``thickness``."""
    z, zcs = np.broadcast_arrays(np.asarray(z, float), np.asarray(thickness, float))
    v_edge, e_edge = _ionization(zcs, plasma_potential, intercept, edge, exponent)
    s = (zcs - z) / zcs
    a = -(discharge_voltage + v_edge + e_edge * zcs)
    sheath = 2 * a / zcs * s + e_edge
    ionization = _ionization(z, plasma_potential, intercept, edge, exponent)[1]
    return np.where(np.isnan(zcs), np.nan, np.where(z < zcs, sheath, ionization))


@dataclass(frozen=True)
@method(
    equations={
        "ion_current": r"j_i(r) = k\, \chi(r), \qquad \int_0^{R_c} j_i\, 2\pi r\, dr = \frac{I_d}{1 + \gamma_\mathrm{eff}} \quad \text{or} \quad 2 \int_0^{w/2} j_i(x) (L - w + 4x)\, dx = \frac{I_d}{1 + \gamma_\mathrm{eff}}",
        "ir_drop": r"U_{IR}(r) = U_0 \left(\frac{Z_{IR} - Z_{CS}(r)}{Z_{IR}}\right)^n, \qquad U_{CS}(r) = U_d + V_p - U_{IR}(r)",
        "iteration": r"Z_{CS}^{(k+1)} = \min\!\Big(Z_{CL}\big(U_{CS}(Z_{CS}^{(k)}), j_i\big),\, Z_{IR}\Big), \qquad Z_{CS}^{(0)} = 0",
    },
    assumptions=(
        r"steady state; the erosion profile $\chi$ proportional to the ion current density on the target, linear between its nodes and zero beyond the last",
        r"the right-hand side is increasing in $Z_{CS}$, so the iterates rise monotonically to the smallest fixed point",
        r"the sheath capped at $Z_{IR}$: where $j_i$ is too small (or zero) for a Child-Langmuir sheath below $Z_{IR}$, $Z_{CS} = Z_{IR}$ and $U_{IR} = 0$",
        r"the target symmetric: $|r|$ is used; a rectangular target of length $L \ge w$, with the radius $x$ measured from its long centre line",
        r"no magnetic field enters: it acts only through $\chi$, $U_0$ and $Z_{IR}$, which are inputs (in practice fitted)",
    ),
    references=(
        "[C. Costin and T. M. Minea, Sci. Rep. 13, 15883 (2023)](https://doi.org/10.1038/s41598-023-42949-7), Eqs. (2), (8)-(10b)",
    ),
    components=(
        child_langmuir_thickness,
        axial_potential,
        axial_field,
        "byob.magnetron.MagnetronPotential.ion_current_density",
        "byob.magnetron.MagnetronPotential.sheath_thickness",
    ),
)
class MagnetronPotential:
    """The analytic potential of a DC magnetron: cathode sheath and ionization region.

    ``radii`` (m, strictly increasing from 0) and ``erosion`` (any units, non-negative) give
    the erosion profile, taken as the shape of the ion current density on the target. A
    ``"rectangular"`` target needs ``target_length``; its width is ``2 * radii[-1]``.
    """

    discharge_voltage: float
    discharge_current: float
    plasma_potential: float
    edge: float
    intercept: float
    radii: np.ndarray
    erosion: np.ndarray
    ion_mass: float
    exponent: int = 2
    target: Literal["circular", "rectangular"] = "circular"
    target_length: float | None = None
    secondary_yield: float = 0.0

    def __post_init__(self) -> None:
        """Store the profile as float arrays and check the inputs."""
        radii = np.asarray(self.radii, dtype=float)
        erosion = np.asarray(self.erosion, dtype=float)
        object.__setattr__(self, "radii", radii)
        object.__setattr__(self, "erosion", erosion)
        checks = {
            "discharge_voltage must be positive": self.discharge_voltage > 0,
            "discharge_current must be positive": self.discharge_current > 0,
            "edge must be positive": self.edge > 0,
            "intercept must not be negative": self.intercept >= 0,
            "intercept must be below discharge_voltage + plasma_potential": self.intercept
            < self.discharge_voltage + self.plasma_potential,
            "secondary_yield must not be negative": self.secondary_yield >= 0,
            "ion_mass must be positive": self.ion_mass > 0,
            "exponent must be 1 or 2": self.exponent in (1, 2),
            "radii and erosion need the same shape, at least two nodes": radii.ndim == 1
            and radii.shape == erosion.shape
            and radii.size >= 2,
            "target must be 'circular' or 'rectangular'": self.target
            in ("circular", "rectangular"),
        }
        for message, ok in checks.items():
            if not ok:
                raise ValueError(message)
        if radii[0] != 0 or np.any(np.diff(radii) <= 0):
            raise ValueError("radii must start at 0 and increase strictly")
        if np.any(erosion < 0) or not np.any(erosion > 0):
            raise ValueError("erosion must be non-negative and not all zero")
        if self.target == "rectangular" and (
            self.target_length is None or self.target_length < 2 * radii[-1]
        ):
            raise ValueError("a rectangular target needs target_length >= its width")

    @property
    def _weight(self) -> np.ndarray:
        """The area per unit radius at the nodes: 2 pi r or 2 (L - w + 4x)."""
        if self.target == "circular":
            return 2 * np.pi * self.radii
        return 2 * (self.target_length - 2 * self.radii[-1] + 4 * self.radii)

    @property
    def _scale(self) -> float:
        # chi * weight is quadratic on each interval: Simpson is exact there
        mid = 0.5 * (self.radii[1:] + self.radii[:-1])
        chi_mid = 0.5 * (self.erosion[1:] + self.erosion[:-1])
        if self.target == "circular":
            w_mid = 2 * np.pi * mid
        else:
            w_mid = 2 * (self.target_length - 2 * self.radii[-1] + 4 * mid)
        f = self.erosion * self._weight
        integral = np.sum(
            np.diff(self.radii) / 6 * (f[:-1] + 4 * chi_mid * w_mid + f[1:])
        )
        return self.discharge_current / (1 + self.secondary_yield) / integral

    @method(
        equations={
            "normalisation": r"k = \frac{I_d / (1 + \gamma_\mathrm{eff})}{\int \chi\, dA}",
        },
        assumptions=(
            r"$\int \chi\, dA$ exact for the piecewise-linear $\chi$ (Simpson on each interval, whose integrand is quadratic)",
        ),
    )
    def ion_current_density(self, r) -> np.ndarray:
        """Return the ion current density (A/m^2) on the target at radius ``r`` (m)."""
        r = np.abs(np.asarray(r, dtype=float))
        chi = np.interp(r, self.radii, self.erosion, right=0.0)
        return np.where(np.isnan(r), np.nan, self._scale * chi)

    def ionization_drop(self, thickness) -> np.ndarray:
        """Return ``U_IR`` (V), the IR voltage drop above a sheath of ``thickness`` (m)."""
        depth = np.clip(
            (self.edge - np.asarray(thickness, float)) / self.edge, 0.0, None
        )
        return self.intercept * depth**self.exponent

    @method(
        equations={
            "fixed_point": r"Z_{CS} = \min\!\Big(Z_{CL}\big(U_d + V_p - U_{IR}(Z_{CS}),\, j_i\big),\, Z_{IR}\Big)",
        },
        assumptions=(
            r"iterated from $Z_{CS} = 0$ until the relative change is below $10^{-13}$, at most 200 times",
        ),
    )
    def sheath_thickness(self, r) -> np.ndarray:
        """Return the cathode sheath thickness ``Z_CS`` (m) at radius ``r`` (m)."""
        j = self.ion_current_density(r)
        thickness = np.zeros_like(j)
        for _ in range(200):
            voltage = self.discharge_voltage + self.plasma_potential
            voltage = voltage - self.ionization_drop(thickness)
            new = np.minimum(
                child_langmuir_thickness(voltage, j, self.ion_mass), self.edge
            )
            done = np.allclose(new, thickness, rtol=1e-13, atol=0.0, equal_nan=True)
            thickness = new
            if done:
                return thickness
        raise RuntimeError("the sheath thickness did not converge")  # pragma: no cover

    def _axial(self, profile, r, z) -> np.ndarray:
        r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
        if np.any(z < 0):
            raise ValueError("z must not be negative: the target is at z = 0")
        return profile(
            z,
            self.sheath_thickness(r),
            self.discharge_voltage,
            self.plasma_potential,
            self.intercept,
            self.edge,
            exponent=self.exponent,
        )

    def potential(self, r, z) -> np.ndarray:
        """Return the potential (V) at radius ``r`` and height ``z`` (m), broadcast."""
        return self._axial(axial_potential, r, z)

    def axial_field(self, r, z) -> np.ndarray:
        """Return the axial field ``E_z`` (V/m) at radius ``r`` and height ``z`` (m)."""
        return self._axial(axial_field, r, z)
