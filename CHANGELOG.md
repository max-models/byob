# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- `Field` comes from patchwork, which holds the fields of the former `mpifield` package.
- The figures of the examples and of the tutorial stack their panels in one column, so they read
  on a phone.
- `Background.build` and `fill_probes` are faster: the symmetric matrix of the interpolation is
  factorized as such, once for all quantities with probes on the same nodes, and a region with one
  probe node takes its value without a solve, so it is exactly uniform. The solution is refined, which
  removes the round-off of fine grids and flat cells, and a fill that round-off spoils (biharmonic:
  cells some hundred times longer than wide) raises a `ValueError` instead of returning noise.
- `UniformGrid.from_simgeometry` is now `UniformGrid.from_grid`: the grid moved from simgeometry
  to mpiarray (`mpiarray.grid.Grid`).

### Fixed

- Wrong input that gave a wrong field without a word is refused with a `ValueError`: a `Wall` whose
  `kind` is not `"floating"` or `"biased"`, a probe outside the grid or with the wrong number of
  components, an unknown quantity in `Background.build`, and a `potential` probe inside a wall or
  in a region without a `density` probe (it made the potential NaN everywhere).
- The docstrings use code spans instead of reST `:func:` roles, which the API pages show as
  text, and the `byob.sheath` docstring says that the layer uses the bulk state of the point
  itself, as the code does, not the state next to the wall.
- `setup_project.sh` also renames the docs smoke paths (`api/byob/...` in `docs.yml`), so the
  docs build of a new project no longer looks for the template's API pages.

### Added

- `byob.magnetron`: the analytic plasma potential in front of a DC magnetron target of Costin
  and Minea, Sci. Rep. 13, 15883 (2023): a parabolic cathode sheath whose Child-Langmuir thickness
  follows the erosion profile, joined to a power-law ionization region. `MagnetronPotential`
  gives the sheath thickness, the potential and the axial field on circular and rectangular
  targets; example 12 draws the map of the paper's Fig. 3.
- A live demo in the docs (Getting started, Live demo): the sheath and presheath in front of a
  floating or biased wall, computed with `Background.build` and `Background.evaluate` in the
  reader's browser with Pyodide, with sliders for the density, the electron temperature, the ion
  species and the wall (`docs/src/components/byob_demo.py`, starlight-theme's `PyodideDemo`).
  The docs workflow builds the wheels it installs (`pyodide: true`), and a new Pyodide workflow
  checks that byob imports and the demo runs in Pyodide.
- Method cards (methodcard) on the equations of the model: the uniform grid, the probe fill
  (harmonic and biharmonic, in $\ln Q$), the Boltzmann potential, the Debye length, the
  floating and biased sheath drops, the Child-Langmuir width, the sheath and presheath
  profiles, the gather and the electric field of `Background`, and `FieldProfile`, with their
  assumptions and references. `test_method_cards.py` checks them: twelve SymPy rules for the
  closed forms, the observed order of the probe fill (first, against the clamped cubic spline
  in 1D), of the gather and of the bulk field (second), and the cards of the docs against
  those of the code. Adds the `methodcard` dependency.
- A Numerics section in the docs (header and sidebar): an overview of the model's equations
  (`docs/src/content/docs/numerics/index.mdx`, with the main cards) and one page per module
  (starlight-theme's `methodcard: { pages: true }`, theme 0.7.4); each method's API page shows
  its card.
- Opt-in scope-profiler regions, as in plasmacoll, wellbalanced and patchwork: `_profiling.py`
  with the package's tag (`byob`, renamed by `setup_project.sh`), registered on
  import, and an example region on `main`. Off unless the application enables the tag (e.g.
  `scope_profiler.setup(enable_tags=["byob"])`). Adds the `scope-profiler>=0.7.5`
  dependency.
- `PyPI dependencies` workflow and `scripts/check_pypi_dependencies.py`: on every pull request to
  `main`, fail if a dependency is a direct reference (`name @ git+https://...`), is not on PyPI, or
  has a version range that no release satisfies, instead of failing the release after the merge.

### Changed

- `Background` gathers its bulk quantities and the bulk electric field with mpifield's
  compiled kernels (`mpifield.Field`, new dependency) instead of scipy's
  `RegularGridInterpolator`; the values inside the grid agree to round-off. Outside the grid
  a quantity takes its edge value instead of being extrapolated linearly.

- `__version__` is read from the installed package metadata (`importlib.metadata`), not hardcoded,
  so it can no longer disagree with `pyproject.toml` (a hardcoded one went stale in releases).

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
