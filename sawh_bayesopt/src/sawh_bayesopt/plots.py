"""Every figure, from the run directory: ``python -m sawh_bayesopt.plots [--only NAME ...]``.

Methodology figures read what train/validate saved (coverage curves, surrogate grids and
convergence, BO tuning regret); result figures read the merged global maps. A figure whose
inputs are not on disk yet is reported and skipped, so this can be run after any stage. Map
figures need cartopy (the ``maps`` extra), which does not install on Sherlock: there they
are reported and skipped too, and drawn wherever cartopy is installed.
Global maps use viridis (purple = low, so purple = cheaper for LCOW), like the repo's
earlier global figures; yield runs reversed, so purple is the better end on both. Figures go to <run-dir>/figures/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sawh_bayesopt.optimize import ACQUISITIONS, INFO_MODES, KERNELS, SCENARIOS, TILT_MODES  # noqa: E402
from sawh_bayesopt.surrogates import FAMILIES, GRIDS  # noqa: E402
from sawh_bayesopt.train import DEFAULT_RUN_DIR, load_selection  # noqa: E402

MAP_COLUMNS = (("lcow_usd_m3", "LCOW (USD/m³)"), ("water_kg_m2_day", "yield (kg/m²/day)"),
               ("hydrogel_thickness_mm", "hydrogel thickness (mm)"), ("tilt_mean_deg", "mean tilt (deg)"))
# Maps show cells between the polar circles only, and LCOW up to LCOW_MAX; the rest is gray.
POLAR_CIRCLE_DEG = 66.56
LCOW_MAX = 10.0
STORAGE_LCOW_MAX = 30.0
# Per-cell population (GHS-POP 2020), from scripts/build_population.py.
POPULATION_CSV = Path(__file__).resolve().parents[2] / "data" / "population.csv"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--only", nargs="*", help="Figure names to draw (default all).")
    args = ap.parse_args(argv)
    out = args.run_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figures = {"sampling": fig_sampling, "surrogate_grids": fig_surrogate_grids,
               "surrogate_convergence": fig_surrogate_convergence, "surrogate_comparison": fig_surrogate_comparison,
               "bo_tuning": fig_bo_tuning, "global_maps": fig_global_maps, "scenarios": fig_scenarios,
               "validation": fig_validation, "storage": fig_storage, "storage_record": fig_storage_record}
    for name, fn in figures.items():
        if args.only and name not in args.only:
            continue
        try:
            fn(args.run_dir, out)
            print(f"drew {name}")
        except FileNotFoundError as e:
            print(f"skipped {name}: {e.filename} not found")
        except ModuleNotFoundError as e:
            if (e.name or "").split(".")[0] != "cartopy":
                raise
            print(f"skipped {name}: needs cartopy (pip install -e '.[maps]')")
    return 0


def fig_sampling(run_dir: Path, out: Path) -> None:
    """Where the training cells are (by sampling stage and split), and how coverage
    converges as alg. 16.8 adds cells: d_max after each pick."""
    sel = load_selection(run_dir)
    cov = np.load(run_dir / "coverage.npz")
    fig = plt.figure(figsize=(15, 5), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.8, 1])
    ax = _map_axes(fig, gs[0])
    for (stage, split), g in sel.groupby(["stage", "split"]):
        ax.scatter(g.lon, g.lat, s=7, marker="o" if stage == "space_filling" else "^",
                   label=f"{stage.replace('_', '-')} / {split} ({len(g)})", transform=_plate())
    ax.legend(loc="lower left", fontsize=7.5, markerscale=1.5)
    ax.set_title("Training locations: space-filling subset + desert oversampling", loc="left")
    ax = fig.add_subplot(gs[1])
    ax.plot(np.arange(1, len(cov["space_filling_d_max"]) + 1), cov["space_filling_d_max"], label="all cells")
    ax.plot(np.arange(1, len(cov["desert_d_max"]) + 1), cov["desert_d_max"], label="desert stage (BWh, BWk)")
    ax.set_xlabel("cells selected")
    ax.set_ylabel("d_max: farthest cell to its nearest pick\n(standardized descriptor units)")
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("Coverage convergence (Kochenderfer alg. 16.8)")
    _save(fig, out / "sampling.png")


def fig_surrogate_grids(run_dir: Path, out: Path) -> None:
    """Validation water RMSE over every family's hyperparameter grid (heat maps; ridge as a
    curve over alpha)."""
    grid = pd.read_csv(run_dir / "surrogate_grid.csv")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), layout="constrained")
    r = grid[grid.family == "ridge"].sort_values("hyper_alpha")
    axes[0].semilogx(r.hyper_alpha, r.val_water_rmse, marker="o")
    axes[0].set(xlabel="alpha", ylabel="validation water RMSE (kg/m²/day)", title="ridge")
    panels = [("random_forest", "hyper_max_features", "hyper_min_samples_leaf", None),
              *[("mlp", "hyper_width", "hyper_depth", lr) for lr in sorted({g["lr"] for g in GRIDS["mlp"]})]]
    for ax, (family, rows_col, cols_col, lr) in zip(axes[1:], panels):
        g = grid[grid.family == family]
        if lr is not None:
            g = g[np.isclose(g.hyper_lr, lr)]
        if g.empty:
            ax.set_axis_off()
            continue
        piv = g.pivot(index=rows_col, columns=cols_col, values="val_water_rmse")
        im = ax.imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
        for (i, j), v in np.ndenumerate(piv.to_numpy()):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="w", fontsize=8)
        ax.set_xticks(range(piv.shape[1]), piv.columns)
        ax.set_yticks(range(piv.shape[0]), piv.index)
        ax.set(xlabel=cols_col.removeprefix("hyper_"), ylabel=rows_col.removeprefix("hyper_"),
               title=family.replace("_", " ") + (f", lr {lr:g}" if lr is not None else ""))
        fig.colorbar(im, ax=ax, shrink=0.8, label="val water RMSE")
    fig.suptitle("Surrogate hyperparameter grids (validation cells)", x=0.01, ha="left", fontweight="bold")
    _save(fig, out / "surrogate_grids.png")


def fig_surrogate_convergence(run_dir: Path, out: Path) -> None:
    """Validation error against training iterations: MLP loss per step (train and val, every
    config faint, the selected one bold), forest size."""
    comp = json.loads((run_dir / "surrogate_comparison.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for ax, family, xlabel in zip(axes, ("mlp", "random_forest"), ("optimizer step", "trees")):
        for d in sorted((run_dir / "surrogates" / family).glob("config_*")):
            c = np.load(d / "convergence.npz")
            chosen = family in comp and comp[family]["config"] == d.name
            kw = dict(linewidth=2.2, alpha=1.0, zorder=3) if chosen else dict(linewidth=0.8, alpha=0.35)
            if family == "mlp":
                ax.plot(c["iteration"], c["val_loss"], color="C0", **kw, label="validation" if chosen else None)
                ax.plot(c["iteration"], c["train_loss"], color="C1", **kw, label="train" if chosen else None)
            else:
                ax.plot(c["iteration"], c["val_water_rmse"], color="C0", **kw,
                        label=f"selected {d.name}" if chosen else None)
        ax.set(xlabel=xlabel, ylabel="loss" if family == "mlp" else "validation water RMSE (kg/m²/day)",
               title=family.replace("_", " "))
        ax.set_yscale("log")
        ax.legend()
    fig.suptitle("Surrogate convergence", x=0.01, ha="left", fontweight="bold")
    _save(fig, out / "surrogate_convergence.png")


def fig_surrogate_comparison(run_dir: Path, out: Path) -> None:
    """Test-cell scores of each family's selected config, and the annual error by Koppen
    group; plus the deployed model's chained annual yield against physics."""
    comp = json.loads((run_dir / "surrogate_comparison.json").read_text())
    fams = [f for f in FAMILIES if f in comp]
    groups = sorted(k for k in comp[fams[0]]["test"] if k != "all")
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), layout="constrained")
    x = np.arange(len(fams))
    axes[0].bar(x - 0.2, [comp[f]["test"]["all"]["water_rmse"] for f in fams], 0.4, label="daily water RMSE (kg/m²/day)")
    axes[0].bar(x + 0.2, [comp[f]["test"]["all"]["annual_median_rel_err"] for f in fams], 0.4,
                label="annual yield, median relative error")
    axes[0].set_xticks(x, [f.replace("_", "\n") for f in fams])
    axes[0].set_title(f"Test cells (deployed: {comp['deployed']})")
    axes[0].legend(fontsize=8)
    mat = np.array([[comp[f]["test"][g]["annual_median_rel_err"] or np.nan for g in groups] for f in fams])
    im = axes[1].imshow(100 * mat, cmap="viridis", aspect="auto")
    for (i, j), v in np.ndenumerate(100 * mat):
        axes[1].text(j, i, f"{v:.1f}", ha="center", va="center", color="w", fontsize=8)
    axes[1].set_xticks(range(len(groups)), groups, rotation=30)
    axes[1].set_yticks(range(len(fams)), fams)
    axes[1].set_title("Annual yield median error by Koppen group (%)")
    fig.colorbar(im, ax=axes[1], shrink=0.8)
    mat = np.array([[comp[f]["test"][g]["water_rmse"] for g in groups] for f in fams])
    im = axes[2].imshow(mat, cmap="viridis", aspect="auto")
    for (i, j), v in np.ndenumerate(mat):
        axes[2].text(j, i, f"{v:.3f}", ha="center", va="center", color="w", fontsize=8)
    axes[2].set_xticks(range(len(groups)), groups, rotation=30)
    axes[2].set_yticks(range(len(fams)), fams)
    axes[2].set_title("Daily water RMSE by Koppen group (kg/m²/day)")
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    _save(fig, out / "surrogate_comparison.png")


def fig_bo_tuning(run_dir: Path, out: Path) -> None:
    """Final mean regret over kernel x acquisition; regret curves of the best configs; and
    what BO is searching -- LCOW against thickness at a few tuning cells."""
    tun = np.load(run_dir / "bo_tuning.npz")
    truth = np.load(run_dir / "bo_truth.npz")
    chosen = json.loads((run_dir / "bo_config.json").read_text())
    keys, regret = list(tun["keys"]), tun["regret"]
    final = regret.mean(axis=1)[:, -1]
    mat = np.full((len(KERNELS), len(ACQUISITIONS)), np.nan)
    for k, v in zip(keys, final):
        parts = k.split("|")
        if parts[0] == "sweep1":
            mat[KERNELS.index(parts[1]), ACQUISITIONS.index((parts[2], float(parts[3])))] = v
    fig, axes = plt.subplots(1, 3, figsize=(20, 4.8), layout="constrained")
    # Floored at 0.001%: a config that finds every optimum has zero regret, which a log
    # scale cannot show.
    im = axes[0].imshow(np.maximum(100 * mat, 1e-3), cmap="viridis_r", aspect="auto", norm=matplotlib.colors.LogNorm())
    axes[0].set_xticks(range(len(ACQUISITIONS)), [f"{a}\n{p:g}" for a, p in ACQUISITIONS], fontsize=8)
    axes[0].set_yticks(range(len(KERNELS)), KERNELS)
    axes[0].set_title("Mean relative regret after 15 evaluations (%)")
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    for i in np.argsort(final)[:6]:
        axes[1].semilogy(np.arange(1, regret.shape[2] + 1), 100 * np.maximum(regret[i].mean(axis=0), 1e-4),
                         label=keys[i].replace("|", " "))
    axes[1].axvline(chosen["budget"], color="0.5", linestyle="--", linewidth=0.8)
    axes[1].set(xlabel="evaluations", ylabel="mean relative regret (%)",
                title=f"Best configurations (chosen budget {chosen['budget']})")
    axes[1].legend(fontsize=7)
    lcow = np.where(truth["feasible"], truth["lcow"], np.nan)
    for i in np.linspace(0, len(lcow) - 1, 6).astype(int):
        axes[2].plot(truth["thickness_m"] * 1e3, lcow[i], label=f"cell {truth['cell'][i]}")
    axes[2].set(xlabel="hydrogel thickness (mm)", ylabel="surrogate LCOW (USD/m³)",
                title="The 1-D objective at six tuning cells (daily tilt, hindsight)")
    axes[2].legend(fontsize=7)
    _save(fig, out / "bo_tuning.png")


def fig_global_maps(run_dir: Path, out: Path) -> None:
    """For each merged scenario: LCOW, yield, thickness and mean tilt at every cell between
    the polar circles. Gray: cells beyond them, infeasible cells, and on the LCOW panel LCOW
    above LCOW_MAX. Also prints the land-area share (between the polar circles) and the world
    population share where LCOW < 5 USD/m³ and where the yield exceeds 2 L/m²/day."""
    from scipy.spatial import cKDTree

    population = pd.read_csv(POPULATION_CSV)
    tree = cKDTree(population[["lat", "lon"]].to_numpy())
    drew = False
    for tilt_mode, info in SCENARIOS:
        path = run_dir / f"maps_{tilt_mode}_{info}.csv"
        if not path.exists():
            continue
        m = pd.read_csv(path)
        dist, idx = tree.query(m[["lat", "lon"]].to_numpy())
        if (dist > 1e-3).any():
            raise ValueError(f"{int((dist > 1e-3).sum())} cell(s) have no entry in {POPULATION_CSV}")
        pop = population.population.to_numpy()[idx]
        band = m.lat.abs().to_numpy() < POLAR_CIRCLE_DEG
        shown = band & m.feasible.to_numpy()
        # ponytail: cos(lat) cell area assumes the cells are a uniform-degree grid (they are,
        # ~1 deg); weight by Voronoi area if the grid ever goes irregular.
        area = np.cos(np.radians(m.lat.to_numpy()))
        print(f"{tilt_mode}/{info}:")
        for name, hit in (("LCOW < 5 USD/m³", m.lcow_usd_m3 < 5.0), ("yield > 2 L/m²/day", m.water_kg_m2_day > 2.0)):
            hit = shown & hit.to_numpy()
            print(f"  {name:20s} {area[hit].sum() / area[band].sum():6.1%} of land area between the polar circles, "
                  f"{pop[hit].sum() / population.population.sum():6.1%} of world population")
        with plt.rc_context({"font.size": 17}):
            fig = plt.figure(figsize=(20, 9.5), layout="constrained")
            for k, (col, label) in enumerate(MAP_COLUMNS):
                ax = _map_axes(fig, (2, 2, k + 1))
                ok = shown & (m[col].to_numpy() <= LCOW_MAX) if col == "lcow_usd_m3" else shown
                ax.scatter(m.lon[~ok], m.lat[~ok], color="0.9", s=4, transform=_plate())
                s = m[ok]
                sc = ax.scatter(s.lon, s.lat, c=s[col], s=4, cmap="viridis_r" if col == "water_kg_m2_day" else "viridis",
                                vmin=s[col].min(), vmax=LCOW_MAX if col == "lcow_usd_m3" else s[col].max(),
                                transform=_plate())
                fig.colorbar(sc, ax=ax, shrink=0.8, label=label, extend="max" if col == "lcow_usd_m3" else "neither")
                ax.set_title(f"{label}: median {m.loc[shown, col].median():.2f}", loc="left")
            fig.suptitle(f"Global optimum, tilt {tilt_mode.replace('_', ' ')}, {info} weather "
                         f"({int(shown.sum()):,} feasible cells between the polar circles)\n"
                         f"gray: beyond them, infeasible, or LCOW > {LCOW_MAX:g} USD/m³",
                         x=0.01, ha="left", fontweight="bold")
            _save(fig, out / f"map_{tilt_mode}_{info}.png")
        drew = True
    if not drew:
        raise FileNotFoundError(None, None, str(run_dir / "maps_*.csv"))


def fig_scenarios(run_dir: Path, out: Path) -> None:
    """Median LCOW over tilt mode x information regime (the value of moving the panel more
    often and of knowing more about the weather), and by Koppen group."""
    maps = {(t, i): pd.read_csv(run_dir / f"maps_{t}_{i}.csv") for t, i in SCENARIOS
            if (run_dir / f"maps_{t}_{i}.csv").exists()}
    if not maps:
        raise FileNotFoundError(None, None, str(run_dir / "maps_*.csv"))
    mat = np.full((len(TILT_MODES), len(INFO_MODES)), np.nan)
    for (t, i), m in maps.items():
        mat[TILT_MODES.index(t), INFO_MODES.index(i)] = m.loc[m.feasible, "lcow_usd_m3"].median()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), layout="constrained")
    im = axes[0].imshow(mat, cmap="viridis", aspect="auto")
    for (r, c), v in np.ndenumerate(mat):
        axes[0].text(c, r, f"{v:.2f}", ha="center", va="center", color="w")
    axes[0].set_xticks(range(len(INFO_MODES)), INFO_MODES)
    axes[0].set_yticks(range(len(TILT_MODES)), [t.replace("_", " ") for t in TILT_MODES])
    axes[0].set_title("Median LCOW (USD/m³) by scenario")
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    table = pd.concat([m.loc[m.feasible].assign(scenario=f"{t}/{i}") for (t, i), m in maps.items()])
    piv = table.groupby(["koppen_group", "scenario"]).lcow_usd_m3.median().unstack()
    im = axes[1].imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
    axes[1].set_xticks(range(piv.shape[1]), piv.columns, rotation=60, ha="right", fontsize=8)
    axes[1].set_yticks(range(piv.shape[0]), piv.index)
    axes[1].set_title("Median LCOW (USD/m³) by Koppen group")
    fig.colorbar(im, ax=axes[1], shrink=0.8)
    _save(fig, out / "scenarios.png")


def fig_validation(run_dir: Path, out: Path) -> None:
    """Surrogate-assisted against physics-only BO at the test cells: the optima's true
    LCOWs, both searches' convergence, and the surrogate's own predictions against physics
    for every scenario."""
    v = run_dir / "validate"
    table = pd.read_csv(v / "validation.csv")
    pb, sb = np.load(v / "physics_bo.npz"), np.load(v / "surrogate_bo.npz")
    piv = table.pivot(index="cell", columns="source", values="physics_lcow")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
    lim = [np.nanmin(piv[["physics_bo", "surrogate_bo"]].to_numpy()), np.nanmax(piv[["physics_bo", "surrogate_bo"]].to_numpy())]
    axes[0].scatter(piv.physics_bo, piv.surrogate_bo, s=18)
    axes[0].plot(lim, lim, color="0.5", linewidth=0.8)
    axes[0].set(xlabel="physics-only BO optimum, physics LCOW (USD/m³)",
                ylabel="surrogate BO optimum, physics LCOW (USD/m³)", title="Which search finds the better optimum")
    for z, label in ((pb, "physics BO (true LCOW)"), (sb, "surrogate BO (surrogate LCOW)")):
        y = np.where(z["trace_feasible"], z["trace_y"], np.nan)
        best = np.fmin.accumulate(np.nan_to_num(y, nan=np.inf), axis=1) / np.nanmin(y, axis=1, keepdims=True)
        axes[1].plot(np.arange(1, best.shape[1] + 1), np.median(best, axis=0) - 1, label=label)
    axes[1].set_yscale("log")
    axes[1].set(xlabel="evaluations", ylabel="median (best so far / own final best) - 1", title="Convergence")
    axes[1].legend()
    s = table[table.source.ne("physics_bo") & table.physics_lcow.notna()]
    axes[2].scatter(s.physics_lcow, s.predicted_lcow, s=8, c=pd.factorize(s.source)[0], cmap="viridis")
    lim = [s[["physics_lcow", "predicted_lcow"]].min().min(), s[["physics_lcow", "predicted_lcow"]].max().max()]
    axes[2].plot(lim, lim, color="0.5", linewidth=0.8)
    axes[2].set(xlabel="physics LCOW (USD/m³)", ylabel="surrogate-predicted LCOW (USD/m³)",
                title="Surrogate fidelity at its own optima, every scenario")
    _save(fig, out / "validation.png")


def fig_storage(run_dir: Path, out: Path) -> None:
    """Storage against demand ratio alpha = O_c / mean yield (median and IQR over cells) under
    both reliability criteria, and the LCOW with storage it implies: the knee as alpha -> 1
    is the storage-vs-collector-area trade."""
    files = sorted(run_dir.glob("storage_*.npz"))
    if not files:
        raise FileNotFoundError(None, None, str(run_dir / "storage_*.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for f in files:
        z = np.load(f)
        for c, ls in (("horizon", "-"), ("time", "--")):
            label = f"{f.stem.removeprefix('storage_')} / {c}"
            for ax, key in ((axes[0], f"storage_days_{c}"), (axes[1], f"lcow_{c}")):
                q = np.percentile(z[key], [25, 50, 75], axis=0)
                (line,) = ax.plot(z["alpha"], q[1], ls, label=label)
                ax.fill_between(z["alpha"], q[0], q[2], color=line.get_color(), alpha=0.15)
    axes[0].set(yscale="log", xlabel="Demand / mean yield (alpha)", ylabel="Storage (days of demand)",
                title="Required storage, 99.9% reliability")
    axes[1].set(yscale="log", xlabel="Demand / mean yield (alpha)", ylabel="LCOW with storage (USD/m³)",
                title=f"LCOW with storage, demand {float(z['demand_m3_per_day']):g} m³/day")
    axes[0].legend(fontsize=8)
    _save(fig, out / "storage.png")


def fig_storage_record(run_dir: Path, out: Path, start: str = "cyclic") -> None:
    """For each storage_record_*.csv (storage --record-year): the smallest tank that never runs
    dry over 2024 at the fixed area and demand, and the LCOW with it, from the ``start`` level.
    Gray: beyond the polar circles, infeasible (cyclic: the year makes less than it delivers),
    and on the LCOW panel LCOW above STORAGE_LCOW_MAX."""
    from matplotlib.colors import LogNorm

    files = sorted(run_dir.glob("storage_record_*.csv"))
    if not files:
        raise FileNotFoundError(None, None, str(run_dir / "storage_record_*.csv"))
    for f in files:
        m = pd.read_csv(f)
        tank, lcow = m[f"tank_l_{start}"].to_numpy(), m[f"lcow_storage_usd_m3_{start}"].to_numpy()
        band = m.lat.abs().to_numpy() < POLAR_CIRCLE_DEG
        shown = band & np.isfinite(tank)
        with plt.rc_context({"font.size": 17}):
            fig = plt.figure(figsize=(20, 5.5), layout="constrained")
            for k, (v, label, ok) in enumerate((
                    (tank, "tank (L)", shown),
                    (lcow, "LCOW with storage (USD/m³)", shown & (lcow <= STORAGE_LCOW_MAX)))):
                ax = _map_axes(fig, (1, 2, k + 1))
                ax.scatter(m.lon[~ok], m.lat[~ok], color="0.9", s=4, transform=_plate())
                sc = ax.scatter(m.lon[ok], m.lat[ok], c=v[ok], s=4, cmap="viridis", transform=_plate(),
                                norm=LogNorm(v[ok].min(), v[ok].max()) if k == 0 else None,
                                vmax=None if k == 0 else STORAGE_LCOW_MAX)
                fig.colorbar(sc, ax=ax, shrink=0.8, label=label, extend="neither" if k == 0 else "max")
                ax.set_title(f"{label}: median {np.median(v[shown]):.{0 if k == 0 else 2}f}", loc="left")
            fig.suptitle(f"{f.stem.removeprefix('storage_record_').replace('_', ' ')}: 1 m² collector, 2 L/day "
                         f"demand, 2024 record, {start} start ({int(shown.sum()):,} feasible cells)\n"
                         f"gray: beyond the polar circles, yield below demand, or LCOW > {STORAGE_LCOW_MAX:g} USD/m³",
                         x=0.01, ha="left", fontweight="bold")
            _save(fig, out / f"map_{f.stem}_{start}.png")


def _map_axes(fig, spec):
    import cartopy.feature as cfeature

    ax = fig.add_subplot(*spec, projection=_plate()) if isinstance(spec, tuple) else fig.add_subplot(spec, projection=_plate())
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", "110m", facecolor="0.9", edgecolor="0.4",
                                                linewidth=0.3, zorder=0))
    ax.coastlines(resolution="110m", color="0.35", linewidth=0.4, zorder=1)
    ax.set_extent([-180, 180, -58, 80], crs=_plate())
    return ax


def _plate():
    import cartopy.crs as ccrs

    return ccrs.PlateCarree()


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
