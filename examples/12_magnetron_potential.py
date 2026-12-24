"""Magnetron potential

The plasma potential in front of a DC magnetron target, in closed form (Costin and Minea 2023).

The cathode sheath is parabolic in the height $z$ and joins the ionization region, where the
potential rises as $V_p - U_0 ((Z_{IR} - z)/Z_{IR})^2$ to the plasma potential at $Z_{IR}$. The
sheath thickness $Z_{CS}(r)$ follows from the Child-Langmuir law with the ion current density
of the erosion profile: thin over the racetrack, where the ion current is largest, thick at the
sides. The set-up is that of the paper's Fig. 3: a Gaussian racetrack and an ionization region
that takes about 20 % of the discharge voltage.
"""

import matplotlib.pyplot as plt
import numpy as np
import plasma_plots  # noqa: F401

from byob import MagnetronPotential

ARGON = 39.948 * 1.66053906660e-27

radii = np.linspace(0.0, 0.025, 251)
erosion = np.exp(-(((radii - 0.012) / 0.003) ** 2)) + 0.02
magnetron = MagnetronPotential(
    discharge_voltage=323.0,
    discharge_current=0.025,
    plasma_potential=9.0,
    edge=11.5e-3,
    intercept=70.0,
    radii=radii,
    erosion=erosion,
    ion_mass=ARGON,
)

r = np.linspace(0.0, 0.025, 251)
z = np.linspace(0.0, 0.014, 281)
potential = magnetron.potential(r, z[:, None])
thickness = magnetron.sheath_thickness(r)

fig, (ax_map, ax_cut) = plt.subplots(2, 1, figsize=(6.4, 7.5), layout="constrained")
mesh = ax_map.pcolormesh(r * 1e3, z * 1e3, potential, cmap="viridis", shading="auto")
ax_map.plot(r * 1e3, thickness * 1e3, color="white", lw=1, label=r"$Z_{CS}(r)$")
ax_map.axhline(magnetron.edge * 1e3, color="white", ls="--", lw=1, label=r"$Z_{IR}$")
ax_map.set(xlabel="r (mm)", ylabel="z (mm)", title="potential (V)")
ax_map.legend(frameon=False, labelcolor="white", loc="upper right")
fig.colorbar(mesh, ax=ax_map)

for radius in (0.0, 0.006, 0.012):
    ax_cut.plot(
        z * 1e3, magnetron.potential(radius, z), label=f"r = {radius * 1e3:g} mm"
    )
ax_cut.set(xlabel="z (mm)", ylabel="potential (V)", title="axial cuts")
ax_cut.legend(frameon=False)

fig, ax = plt.subplots(layout="constrained")
ax.plot(r * 1e3, thickness * 1e3)
ax.set(
    xlabel="r (mm)",
    ylabel=r"$Z_{CS}$ (mm)",
    title="Child-Langmuir sheath on the erosion profile",
)
plt.show()
