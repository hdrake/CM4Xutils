# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`CM4Xutils` loads and postprocesses output from the CM4X coupled climate model simulations
(GFDL CM4 with MOM6 ocean at 1/4° = `CM4Xp25` and 1/8° = `CM4Xp125`). It is a thin,
opinionated layer that turns GFDL post-processed (`pp`) NetCDF diagnostics into
`xgcm.Grid` objects that `xwmt` / `xwmb` / `sectionate` / `regionate` can consume for
water mass transformation and budget analysis. See also
https://github.com/StephenGriffies/CM4X (the model documentation papers in JAMES).

Loading depends on GFDL infrastructure — `doralite` (the Dora experiment metadata
service), `gfdl_utils.core.open_frompp`, `/archive` paths, and `dmget` tape retrieval —
so the `load_*` functions only work on GFDL analysis machines. The coarsening,
remapping, and grid utilities are portable and can be exercised on the Zarr stores in
`data/coarsened/`.

## Development workflow

**All branch/PR work happens in an isolated git worktree.** The main checkout
(`/work5/hfd/codedev/CM4Xutils`) stays on `main`; never develop a feature or fix there.
Worktrees live in `.claude/worktrees/<name>/` (Claude Code's `EnterWorktree` puts them
there automatically), one per branch/PR:

```bash
git worktree add .claude/worktrees/<name> -b <branch>
```

**Each worktree gets its own conda environment**, named `CM4Xutils_<name>` after the
worktree, with *that worktree's* CM4Xutils installed editably into it:

```bash
conda create -n CM4Xutils_<name> --clone CM4Xutils   # or build from environment.yml
conda activate CM4Xutils_<name>
pip install -e /work5/hfd/codedev/CM4Xutils/.claude/worktrees/<name>
```

The per-worktree environment is not optional bookkeeping: branches routinely carry
incompatible dependency pins (`xgcm < 0.10` vs `>= 0.10`, `xbudget 0.5` vs `0.7`, a
git-pinned vs released `xwmt`), so a single shared environment would leave some branches
unrunnable and silently test others against the wrong stack.

**Always verify a branch with its own environment.** Plain `python` resolves to whatever
env is active — usually the base `CM4Xutils`, which tracks `main`'s dependency set — and
will import the *main checkout's* CM4Xutils, not the branch's. Confirm before trusting a
result:

```bash
python -c "import CM4Xutils, xgcm; print(CM4Xutils.__file__, xgcm.__version__)"
```

The path must point inside the worktree you are working in. Beware that running `python`
from inside a worktree puts the worktree on `sys.path` regardless of the active
environment, so a correct-looking import path does *not* by itself prove the right
environment is active — check a pinned dependency's version too.

## Commands

```bash
pip install -e .                       # editable install
pip install git+https://github.com/hdrake/CM4Xutils.git@main   # user install
```

There is no test suite and no CI. Validation is done by running the notebooks in
`examples/` (`wmb_from_zarr.ipynb` is the cheapest end-to-end check — it reads a local
Zarr store rather than `/archive`).

Production data generation (run from `scripts/`, requires GFDL filesystem):

```bash
cd scripts
python coarsen_sigma2_budgets.py CM4Xp25 1750 5            # model, interval_start, interval_length (years)[, outdir]
python coarsen_sigma2_tracers.py CM4Xp25 historical 1850 5 # model, experiment, interval_start, interval_length
bash dmget_CM4Xp25-historical_ocean_month_rho2.sh          # pre-stage tape files
bash stage_wind_speed_rms.sh CM4Xp25 2010 5                # pre-stage 6-hourly winds
python wind_speed_rms.py CM4Xp25 2010 5                    # model, interval_start, interval_length[, outdir]
```

Intervals are always multiples of 5 (the pp files are 5-year chunks). Outputs land in
`data/coarsened/{model}_budgets_sigma2_{YYYY}-{YYYY}.zarr`, or in the optional fourth
argument `outdir` for the budgets script — use that to regenerate a release into its own
versioned folder without overwriting the current one. The wind product lands in
`data/gas_exchange_winds/{model}_wind_speed_rms_{YYYY}-{YYYY}.zarr`, and
`wind_speed_rms.py` takes the same optional `outdir`.

## Architecture

### Module layering

`CM4Xutils/__init__.py` star-imports everything, in dependency order:

- `grid_preprocess.py` — grid coordinate fixes, `ds_to_grid`, `cell_methods` parsing. No
  GFDL dependencies. Everything else imports from here.
- `transform.py` — `remap_vertical_coord`: conservative vertical remapping (z → sigma2).
- `coarsen.py` — `horizontally_coarsen`: grid-aware horizontal coarsening.
- `loading.py` — GFDL-specific loaders (`load_wmt_ds`, `load_wmt_grid`, `load_density`,
  `load_tracer`, `load_transient_tracers`) plus scenario/time alignment.
- `metadata.py` — `finalize_metadata`: purely *descriptive* output metadata (`units`,
  `long_name`, `standard_name`, `comment`, coordinate `axis`/`bounds`, dataset-level
  CF/ACDD attributes). It never writes `cell_methods`/`cell_measures`, which the
  pipeline dispatches on and which therefore live with the code that consumes them.

The canonical pipeline (see `scripts/remap_functions.py`) is:
`load_wmt_grid` → `add_sigma2_coords` → `remap_vertical_coord("sigma2", ...)` →
`ds_to_grid` → `horizontally_coarsen` → `finalize_metadata` → `to_zarr`.

### Per-variable provenance

The dataset-level `provenance` attribute cannot describe this product accurately,
because variables take different paths: `umo`/`vmo` from `ocean_month_rho2` were
remapped into density layers **online** by the model, while everything else is remapped
**offline** here from monthly means. So every step that transforms a variable appends a
sentence to *that variable's* `provenance` attribute via
`append_provenance(obj, sentence)` (grid_preprocess.py) — coarsening (with the factors
and the weighting actually applied to that variable), offline vertical remapping, the
online rho2→sigma2 relabel, surface-flux vertical expansion, `taux`/`tauy`
interpolation, sea-ice regridding, ideal-age time interpolation, and every derived
variable. Sentences append and are never de-duplicated.

**Placement matters.** `horizontally_coarsen` and `remap_vertical_coord` both reassign
`.attrs` wholesale near the end, so both collect sentences in a dict during their loops
and stamp them *after* those reassignments. Anything written earlier is silently lost.
Same reason `finalize_metadata` is called last, in the generation scripts.

### `cell_methods` is load-bearing metadata

This is the single most important convention in the codebase. Both
`horizontally_coarsen` and `remap_vertical_coord` dispatch on each variable's
`cell_methods` attribute (e.g. `"area:mean z_l:sum yh:mean xh:mean time:mean"`) to decide
whether to area-weight, volume-weight, sum, or subsample along each dimension:

- `{xh:mean, yh:mean}` → area-weighted average (or volume-weighted if `z_l:mean`, i.e. an
  intensive tracer like `thetao`; `wet` is a special case weighted by *total* cell area).
- `{xh:sum, yh:sum}` → wet-masked sum (`areacello`).
- `point` → subsample.
- Mixed cases (`wet_u`, `wet_v`) are handled per-axis, weighted by the face widths
  `dyCu` / `dxCv`.

A variable **without** a `cell_methods` attribute is silently skipped with a printed
warning. When adding or deriving a new variable anywhere in the codebase, set
`cell_methods` (and `cell_measures`) explicitly — see how `rsdoabsorb`,
`boundary_forcing_h_tendency`, and the interpolated `taux`/`tauy` do it in `loading.py`.
`parse_cell_methods` / `stringify_cell_methods_dict` round-trip the string form.

### Grid coordinates

CM4X static files have **wrong** `geolon`/`geolat`. The authoritative grid is the
supergrid ("hgrid") file, hard-coded per model in `exp_dict[model]["hgrid"]`.
`fix_geo_coords(og, sg)` reconstructs all eight geo-coordinate arrays from the supergrid
by strided slicing, auto-detecting whether the static file is native (`nx//2`) or already
d2-coarsened (`nx//4`).

`add_grid_coords(ds, og)` then attaches those coords to a diagnostics dataset and
**replaces `xh`/`yh`/`xq`/`yq` with plain integer indices** — nominal lat/lon are dropped
in favor of `geolat`/`geolon` 2D coords. Downstream code assumes this.

`ds_to_grid(ds, Zprefix=None)` builds the `xgcm.Grid` with X/Y (`xh`/`xq`, `yh`/`yq`),
an inferred Z axis, `areacello` as the (X,Y) metric, `boundary={"X":"periodic",
"Y":"extend", "Z":"extend"}`, and `autoparse_metadata=False`. Z inference order:
`sigma2_l` → `rho2_l` → `zl` → `z_l`; pass `Zprefix="z_"` to force it.

### The CM4Xp125 "d2" complication

For `CM4Xp125`, 3D budget tendencies are only archived on a 2×-coarsened ("d2") grid
while surface fluxes are archived on the native grid. `load_wmt_averages_and_snapshots`
therefore coarsens the surface fields by `{X:2, Y:2}` at load time. Additionally the
archived d2 static file coordinates are wrong, so `make_wmt_grid` regenerates them by
coarsening the *full-resolution* static file, and derives a 3D `wet_mask` from native
`thkcello` which it applies to every mean-mean-sum variable. Sea ice diagnostics come on
their own grid (`xT`/`yT` → `xh_ice`/`yh_ice`) and are coarsened/merged by `regrid_ice`.
Anything touching CM4Xp125 grid metadata needs to respect this whole chain.

### Experiments, time axes, and the `exp` dimension

`exp_dict` maps `(model, experiment)` → Dora `odiv-` IDs; `pp_dict` holds hard-coded
`/archive` paths used as a fallback when Dora is down (`get_wmt_pathDict` try/excepts on
this). Experiments: `piControl-spinup`, `piControl`, `piControl-continued`, `historical`,
`ssp585`.

Datasets carry **two time dimensions**: `time` (5-year-chunked monthly means) and
`time_bounds` (instantaneous snapshots). Snapshot variables are renamed with a `_bounds`
suffix (`thetao_bounds`, `sigma2_bounds`, …) so both can live in one dataset.
Loading a single 5-year interval also pulls the *last snapshot of the preceding
interval*, with hard-coded corner cases at experiment branch points (`0096`, `1845`,
`0356` for p25, `0446` for p125, `2010`) where the preceding interval belongs to a
different experiment.

`load_wmt_ds` concatenates the control and forced branches into an `exp` dimension with
values `["control", "forced"]`. `align_dates` maps control years onto historical years
(offset +1749) and stores the original control calendar as `time_since_init` /
`time_bounds_since_init`.

### Vertical remapping

`remap_vertical_coord("sigma2", ds, grid)` uses `xgcm`'s conservative transform. Extensive
variables (`z_l:sum`) are remapped directly; intensive ones (`z_l:mean`) are multiplied by
`thkcello`, remapped, then divided by the remapped thickness. The target
sigma2 grid is the 74-layer coordinate in `data/sigma2_coords.nc`, which
`add_sigma2_coords` loads and pads with one extra layer at each end to cover all
plausible ocean densities.

**Transports come from the online-remapped rho2 diagnostics where available (v2.0.0+).**
Density is *not* the model's native vertical coordinate — `ocean_month_rho2` is itself a
remapping, but one MOM6 performs *online*, at every timestep and using the instantaneous
density, accumulating the layer-integrated mass transports `umo`/`vmo` into
potential-density (`rho2`) layers where they conserve mass exactly within each layer. The
budget pipeline sources them from there: `load_rho2_transports` /
`load_rho2_transports_ds` (loading.py) load the online-remapped transports, and `rho2_transports_to_sigma2` (grid_preprocess.py) relabels `rho2_l →
sigma2_l` (`sigma2 = rho2 − 1000`) and zero-pads the two expansion layers onto the
76-layer sigma2 grid — no offline vertical remapping. Because `ocean_month_rho2` is
archived at *native* resolution (even for CM4Xp125, whose budget tendencies are on d2),
the transports are coarsened by `{X:12, Y:10}` for CM4Xp125 (vs `{X:6, Y:5}` for the d2
budgets) so they land on the same coarse grid. `remap_functions.py` then adopts the budget
product's horizontal coordinates onto the coarsened transports before merging them in.

**Not every model archives both transports.** CM4Xp125 saves both `umo` and `vmo` in
`ocean_month_rho2`, but **CM4Xp25 saves only `vmo`** (no `umo`). `available_rho2_transports`
/ `online_rho2_transport_vars` (loading.py) probe the filesystem, and
`remap_budgets_to_sigma2_and_coarsen` only uses the online path when **both** `umo` and
`vmo` are present across every experiment in the interval (i.e. CM4Xp125). Otherwise
(CM4Xp25) it falls back to the older offline z→sigma2 transport remap for both terms — via
`itp_tracer_to_transports` (the v1.2.0 fix, returning NaN where either neighbor is dry),
preserved behind `remap_vertical_coord(..., remap_transports=True)` (the default). So only
CM4Xp125 changes *transport provenance* in v2.0.0. CM4Xp25 `umo`/`vmo` still change
numerically, because the EOS change below shifts the sigma2 bins they are accumulated into.

**The `piControl-spinup` (1750–1849) is an exception for CM4Xp125 too.** The v7 spinup
wrote `ocean_month_rho2` on a 64-layer `rho2` coordinate, not the production runs' 74, and
the two grids are not nested, so relabeling would put transports in the wrong density
classes. `rho2_layers_match_sigma2_grid` probes the archived layer count (one file header,
preferring a file already on disk since DMF has no partial recall) and
`online_rho2_transport_vars` withholds the online path when it does not match; those
intervals take the offline remap. The spinup also lacks some diagnostics added to
`state_vars` later (e.g. CM4Xp25 `zos`); `drop_unarchived_vars` silently drops requested
variables with no archived files instead of letting `open_frompp` fail the whole interval,
but a category's *probe* variable is still required.

### The offline sigma2 uses the model's own EOS (v2.0.0+)

CM4X ran with `EQN_OF_STATE = "WRIGHT"`, so the offline sigma2 coordinate is computed with
the same MOM6 Wright (1997) reduced-range EOS via `xeos`, not gsw/TEOS-10.
`CM4X_EOS` and `cm4x_watermass(grid)` (loading.py) are the single funnel for this —
build `xwmt.WaterMass` through `cm4x_watermass`, never `xwmt.WaterMass(grid)` directly,
or that call silently reverts to gsw. (The two bare `xwmt.WaterMass(grid)` calls that
remain are deliberate: they only use `expand_surface_array_vertically`, which is
geometric and never evaluates the EOS.) `cm4x_watermass` declares
`t_var="potential"` / `s_var="practical"` — see its docstring for why that, and not
`xwmt`'s conservative/absolute default, reproduces the model's arithmetic. This shifts
sigma2 by O(0.01–0.1 kg/m³) versus ≤v1.3.0 and matches the online density to ~1e-12 kg/m³.

The two v2.0.0 changes are complementary: the online-transport path relabels the model's
own `rho2` layers as sigma2, and this makes the offline sigma2 coordinate use the same
equation of state that defined those layers.

### RMS wind speed for gas exchange (v2.1.0+)

`load_reference_winds` / `load_wind_speed_ds` (loading.py) and `scripts/wind_speed_rms.py`
build the wind input for quadratic gas-exchange laws (`kw ∝ u²`, as in OCIM2): the
monthly mean of the *squared* 10 m wind speed and its square root. CM4X archives no wind
fields on the ocean grid and no squared-wind diagnostic, and the monthly atmospheric
means cannot supply one (`wind_ref` is the mean speed; monthly `u_ref`/`v_ref` are vector
means), so the mean square is accumulated from the 6-hourly `u_ref`/`v_ref` in
`atmos/ts/6hr/5yr` — the only archived stream that resolves sub-monthly wind variance.

This product is deliberately *not* part of the ocean pipeline: it stays on the
atmospheric 0.5° lat-lon grid (`lat`/`lon`, 360 × 576), never passes through
`horizontally_coarsen`, and shares only the `exp` and `time` axes with the budget stores
(built by `_assemble_experiments`, the same selection/alignment logic as `load_wmt_ds`).

**Average `wind_speed_squared`, never `wind_speed_rms`.** The mean square is what
averages linearly; time- or area-averaging the RMS reintroduces the bias the product
exists to remove. The winds are all-surface grid-cell means with no sea-ice weighting.

**Trust it over the ocean only.** The independent check is `⟨u²⟩ ≥ ⟨|u|⟩²` against the
model's monthly `wind_ref`. It holds over the ocean (violated in <0.01% of cell-months
equatorward of 88°, ratio ≈ 1.13 globally and ≈ 1.15 at 40–60°), but fails in a few
percent of cell-months over tropical land, where four fixed-hour samples a day alias the
diurnal cycle, and in ~20% within 2° of the poles, where the regridded components cancel.

## Versioning and provenance

`CM4Xutils/version.py` holds the package version; it is stamped into the `provenance`
attribute of every coarsened/remapped dataset. `finalize_metadata` writes it once more
as the machine-readable `product_version` (bare semver) plus `source_software`; the
generation scripts supply only the prose `version_notes`. This replaces the older
hand-formatted `ds.attrs["version"] = f"v{__version__}"`, which restated the same
number in a second format — stores written before v2.0.0 carry `version`, not
`product_version`.

When a change alters numerical output (which most bug fixes here do — see the git log:
d2 coarsening, area masks, boundary conditions, transport interpolation), bump the
package version, update the `version_notes` string in
`scripts/coarsen_sigma2_*.py`, and regenerate. Older buggy outputs are kept in parallel
directories (`data/coarsened_d2_bug/`, `data/coarsened_incorrect_wetmask/`,
`data/coarsened_nanbugged/`, …) for comparison — don't delete these.

Two of those parallel directories exist specifically to isolate the two v2.0.0 changes
from each other for the 2010-2014 CM4Xp125 interval:

- `data/coarsened_pre_native_transports/` — offline transports, **gsw** sigma2.
- `data/coarsened_pre_native_transports_WRIGHT/` — offline transports, **Wright** sigma2.

Differencing the WRIGHT copy against `data/coarsened/` isolates the transport change at
fixed EOS; differencing it against `coarsened_pre_native_transports/` isolates the EOS
change at fixed transport provenance.

All 140 budget stores in `data/coarsened/` (both models, 1750–2099) were regenerated at
v2.0.0 in August 2026 and carry `product_version = "2.0.0"`.

`data/` is not git-tracked apart from `sigma2_coords.nc`; most of it is generated or
staged output.

## Known rough edges

- **Never call `Dataset.chunk` directly — use `chunk_dataset(ds, chunks)`.** How xarray
  treats a chunk dict that does not name every dim of a variable is version-dependent: in
  xarray >= 2026.7.0, rechunking a dask-backed *cftime* variable that way raises
  `ValueError: zip() argument 2 is longer than argument 1` (`_get_chunk` builds `dims`
  from `chunks.keys()`, then does `zip(dims, shape, strict=True)`). Every chunk dict here
  omits something — `nv` on `time_bnds`, the `xh_ice`/`yh_ice` ice grid, `exp` — so the
  loaders died on `time_bnds` partway through a five-year interval under 2026.7.0.
  `chunk_dataset` (grid_preprocess.py) completes the dict against `ds.dims` first, leaving
  unnamed dims at their current chunking. `DataArray.chunk` on float data is unaffected;
  only cftime arrays reach that code path.
- **Chunk at load time, and name every dim — unnamed dims are left to the *file*, not left
  whole.** `open_frompp` sets no `chunks=` of its own, so an unchunked open gives one dask
  chunk per variable per 5-year file (114 GB for native `vmo`), and rechunking afterwards
  cannot fix it. Worse, a spec that omits the horizontal dims inherits the file's own
  layout, and the experiments differ: `historical` is contiguous netCDF3 while `piControl`
  is stored in 280 × 360 horizontal blocks, so the *same* loader returned 600 blocks for
  one and 38,400 for the other. That propagated until `umo` left `horizontally_coarsen`
  with 2.7 million tasks for a single month, and the graph — not the data — filled ~120 GB.
  `OPEN_CHUNKS` / `RHO2_OPEN_CHUNKS` spell out `yh`/`yq`/`xh`/`xq` as `-1` for this reason.
  Corollary for benchmarking: anything timed only against `historical` will look fine and
  mispredict the pipeline, since that is the experiment without the pathology.
- **Peak memory grows steeply with the months written per `to_zarr` call**, so budget
  writes go through `write_in_time_batches` (4 months ≈ 47 GB; 6 ≈ 87 GB; all 60 at once
  does not fit a 125 GB node). Throughput is flat at ~200 s/month, so a smaller batch costs
  almost nothing. Measure peak with `sacct MaxRSS`, **not** an in-process sampler thread —
  that thread is GIL-starved while numpy computes and undercounts by ~2×.
- `CM4Xutils/.ipynb_checkpoints/` is untracked and gitignored. As of v1.3.0 its module
  copies are absorbed into the live modules, **except** `new_loading-checkpoint.py`, which
  is the only surviving copy of a removed `new_loading` module
  (`load_averages_and_snapshots`, `swap_rho2_for_sigma2`, `load_CM4X_diags`). Don't delete
  that one without checking; exclude the directory when grepping.
