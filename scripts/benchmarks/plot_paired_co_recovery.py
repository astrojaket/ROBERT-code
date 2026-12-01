#!/usr/bin/env python3
"""Plot paired Stage 9 native- and shared-line-only CO recovery results.

The spectral envelopes use the saved matched 100-draw predictions. Gas
abundance intervals use every sample and weight in ``result_arrays.npz``.
This script reads saved files only; it does not run the forward model.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "robert-paired-co-recovery-mpl"),
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault(
    "XDG_CACHE_HOME",
    str(Path(tempfile.gettempdir()) / "robert-paired-co-recovery-cache"),
)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402


STYLE_HELPER = Path("/Users/jaketaylor/.codex/plotting/wasp15b_plot_style.py")
GAS_PARAMETERS = (
    ("H2O", "log10_vmr_H2O"),
    ("CO", "log10_vmr_CO"),
    ("CO2", "log10_vmr_CO2"),
    ("CH4", "log10_vmr_CH4"),
)
QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)
QUANTILE_NAMES = ("q025", "q16", "q50", "q84", "q975")
POSTERIOR_COLOUR = "mediumpurple"
MODEL_COLOUR = "#6F3CC3"
DATA_COLOUR = "#111111"


class PlotInputError(ValueError):
    """Raised when a saved retrieval product does not meet the plot contract."""


def _apply_style() -> None:
    """Use the shared WASP-15b helper when it is available."""
    if STYLE_HELPER.is_file():
        spec = importlib.util.spec_from_file_location(
            "robert_wasp15b_plot_style", STYLE_HELPER
        )
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.apply_style()
            return

    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "black",
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "axes.grid": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _style_axis(axis: Any) -> None:
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.7)
    axis.tick_params(which="both", direction="in", top=True, right=True, pad=2)
    axis.tick_params(which="major", length=3.0, width=0.7)
    axis.tick_params(which="minor", length=1.5, width=0.5)
    axis.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
    if axis.get_yscale() == "linear":
        axis.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))


def _as_names(value: np.ndarray, label: str) -> tuple[str, ...]:
    array = np.asarray(value)
    if array.ndim == 0:
        item = array.item()
        if isinstance(item, bytes):
            item = item.decode("utf-8")
        if isinstance(item, str):
            try:
                decoded = json.loads(item)
            except json.JSONDecodeError:
                decoded = [part.strip() for part in item.split(",") if part.strip()]
            array = np.asarray(decoded)
    if array.ndim != 1:
        raise PlotInputError(f"{label} must be a one-dimensional string array")
    names = tuple(
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in array.tolist()
    )
    if not names or len(set(names)) != len(names):
        raise PlotInputError(f"{label} is empty or contains duplicate names")
    return names


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise PlotInputError(f"required saved product is missing: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {key: np.asarray(archive[key]) for key in archive.files}
    except (OSError, ValueError) as exc:
        raise PlotInputError(f"cannot read {path}: {exc}") from exc


def _truth_mapping(
    matched: dict[str, np.ndarray],
    names: tuple[str, ...],
    run_directory: Path,
) -> dict[str, float]:
    truth: dict[str, float] = {}
    if "truth" in matched:
        values = np.asarray(matched["truth"])
        if values.ndim == 0:
            item = values.item()
            if isinstance(item, bytes):
                item = item.decode("utf-8")
            if isinstance(item, str):
                decoded = json.loads(item)
                if isinstance(decoded, dict):
                    truth = {str(key): float(value) for key, value in decoded.items()}
                else:
                    values = np.asarray(decoded, dtype=float)
            else:
                values = np.asarray(item, dtype=float)
        if values.ndim == 1:
            if values.size != len(names):
                raise PlotInputError(
                    f"truth has {values.size} values but parameter_names has {len(names)}"
                )
            truth = {name: float(value) for name, value in zip(names, values, strict=True)}

    run_config = run_directory / "run.json"
    if run_config.is_file():
        try:
            config = json.loads(run_config.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PlotInputError(f"cannot read {run_config}: {exc}") from exc
        configured = {
            str(parameter["name"]): float(parameter["truth"])
            for parameter in config.get("parameters", [])
            if isinstance(parameter, dict) and "name" in parameter and "truth" in parameter
        }
        if truth:
            for name, value in configured.items():
                if name in truth and not np.isclose(
                    truth[name], value, rtol=0.0, atol=1.0e-10
                ):
                    raise PlotInputError(
                        f"matched truth for {name} differs from {run_config}"
                    )
        else:
            truth = configured

    missing = [name for _, name in GAS_PARAMETERS if name not in truth]
    if missing:
        raise PlotInputError(
            "truth values for the fitted gas abundances are missing: "
            + ", ".join(missing)
        )
    if not all(np.isfinite(value) for value in truth.values()):
        raise PlotInputError("truth contains a non-finite parameter value")
    return truth


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.ndim != 1 or weights.shape != values.shape:
        raise PlotInputError("weighted quantile values and weights have incompatible shapes")
    if not (0.0 <= quantile <= 1.0):
        raise PlotInputError(f"invalid quantile: {quantile}")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(weights)):
        raise PlotInputError("weighted samples or weights contain non-finite values")
    if np.any(weights < 0.0) or not np.sum(weights) > 0.0:
        raise PlotInputError("posterior weights must be non-negative with positive sum")
    order = np.argsort(values)
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order], dtype=float)
    cumulative /= cumulative[-1]
    return float(np.interp(quantile, cumulative, sorted_values))


def _load_run(run_directory: Path, label: str) -> dict[str, Any]:
    matched = _load_npz(run_directory / "matched_posterior.npz")
    result = _load_npz(run_directory / "result_arrays.npz")
    result_metadata_path = run_directory / "result.json"
    result_metadata: dict[str, Any] = {}
    if result_metadata_path.is_file():
        result_metadata = json.loads(result_metadata_path.read_text(encoding="utf-8"))

    required_matched = (
        "wavelength_micron",
        "observed_depth",
        "uncertainty",
        "spectral_draws",
        "parameter_draws",
        "parameter_names",
        "truth",
    )
    missing = [key for key in required_matched if key not in matched]
    if missing:
        raise PlotInputError(
            f"{run_directory}/matched_posterior.npz is missing: {', '.join(missing)}"
        )
    for key in ("samples", "weights"):
        if key not in result:
            raise PlotInputError(f"{run_directory}/result_arrays.npz is missing {key}")

    names = _as_names(matched["parameter_names"], f"{label} parameter_names")
    if "parameter_names" in result_metadata:
        result_names = tuple(str(item) for item in result_metadata["parameter_names"])
        if result_names != names:
            raise PlotInputError(f"{label} matched names differ from result.json")

    samples = np.asarray(result["samples"], dtype=float)
    weights = np.asarray(result["weights"], dtype=float)
    parameter_draws = np.asarray(matched["parameter_draws"], dtype=float)
    spectral_draws = np.asarray(matched["spectral_draws"], dtype=float)
    wavelength = np.asarray(matched["wavelength_micron"], dtype=float)
    observed = np.asarray(matched["observed_depth"], dtype=float)
    uncertainty = np.asarray(matched["uncertainty"], dtype=float)

    if samples.ndim != 2 or samples.shape[1] != len(names) or samples.shape[0] == 0:
        raise PlotInputError(f"{label} full weighted samples have an invalid shape")
    if weights.shape != (samples.shape[0],):
        raise PlotInputError(f"{label} full posterior weights have an invalid shape")
    if parameter_draws.ndim != 2 or parameter_draws.shape[1] != len(names):
        raise PlotInputError(f"{label} matched parameter_draws have an invalid shape")
    if parameter_draws.shape[0] != 100:
        raise PlotInputError(f"{label} matched posterior must contain exactly 100 draws")
    if wavelength.ndim != 1 or wavelength.size == 0:
        raise PlotInputError(f"{label} wavelengths must be a non-empty vector")
    if spectral_draws.shape != (100, wavelength.size):
        raise PlotInputError(f"{label} spectral_draws must have shape (100, N_wavelength)")
    if observed.shape != wavelength.shape or uncertainty.shape != wavelength.shape:
        raise PlotInputError(f"{label} observation arrays do not match the wavelength grid")
    if (
        not np.all(np.isfinite(samples))
        or not np.all(np.isfinite(parameter_draws))
        or not np.all(np.isfinite(spectral_draws))
        or not np.all(np.isfinite(wavelength))
        or not np.all(np.isfinite(observed))
        or not np.all(np.isfinite(uncertainty))
    ):
        raise PlotInputError(f"{label} saved arrays contain non-finite values")
    if np.any(np.diff(wavelength) <= 0.0) or np.any(uncertainty <= 0.0):
        raise PlotInputError(f"{label} wavelengths or uncertainties are invalid")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0) or weights.sum() <= 0.0:
        raise PlotInputError(f"{label} posterior weights are invalid")

    required_parameters = [name for _, name in GAS_PARAMETERS]
    absent_parameters = [name for name in required_parameters if name not in names]
    if absent_parameters:
        raise PlotInputError(
            f"{label} result does not contain fitted gas parameters: "
            + ", ".join(absent_parameters)
        )

    quantile_records: dict[str, dict[str, float]] = {}
    for _, parameter_name in GAS_PARAMETERS:
        column = names.index(parameter_name)
        quantile_records[parameter_name] = {
            quantile_name: _weighted_quantile(samples[:, column], weights, quantile)
            for quantile_name, quantile in zip(QUANTILE_NAMES, QUANTILES, strict=True)
        }

    return {
        "label": label,
        "run_directory": run_directory,
        "run_id": result_metadata.get("problem_name", run_directory.name),
        "names": names,
        "truth": _truth_mapping(matched, names, run_directory),
        "parameter_quantiles": quantile_records,
        "sample_count": int(samples.shape[0]),
        "wavelength": wavelength,
        "observed": observed,
        "uncertainty": uncertainty,
        "spectral_draws": spectral_draws,
    }


def _assert_matched_observations(native: dict[str, Any], shared: dict[str, Any]) -> None:
    if native["names"] != shared["names"]:
        raise PlotInputError("paired retrievals use different parameter names or order")
    for key in ("wavelength", "uncertainty"):
        left = native[key]
        right = shared[key]
        if left.shape != right.shape or not np.allclose(
            left, right, rtol=0.0, atol=1.0e-12
        ):
            raise PlotInputError(f"paired retrievals do not share identical {key} arrays")
    for name in native["names"]:
        if not np.isclose(
            native["truth"][name], shared["truth"][name], rtol=0.0, atol=1.0e-10
        ):
            raise PlotInputError(f"paired retrievals have different truth for {name}")


def _spectral_quantiles(draws: np.ndarray) -> dict[str, np.ndarray]:
    return {
        quantile_name: np.quantile(draws, quantile, axis=0)
        for quantile_name, quantile in zip(QUANTILE_NAMES, QUANTILES, strict=True)
    }


def _plot_spectrum(
    native: dict[str, Any], shared: dict[str, Any], output_directory: Path
) -> None:
    wavelength = native["wavelength"]
    native_observed_ppm = native["observed"] * 1.0e6
    shared_observed_ppm = shared["observed"] * 1.0e6
    native_uncertainty_ppm = native["uncertainty"] * 1.0e6
    shared_uncertainty_ppm = shared["uncertainty"] * 1.0e6
    native_quantiles = _spectral_quantiles(native["spectral_draws"] * 1.0e6)
    shared_quantiles = _spectral_quantiles(shared["spectral_draws"] * 1.0e6)

    figure, (spectrum_axis, residual_axis) = plt.subplots(
        2,
        1,
        figsize=(6.8, 5.4),
        sharex=True,
        gridspec_kw={"height_ratios": (2.2, 1.0), "hspace": 0.04},
    )
    spectrum_axis.errorbar(
        wavelength,
        native_observed_ppm,
        yerr=native_uncertainty_ppm,
        fmt="o",
        color=DATA_COLOUR,
        markerfacecolor=DATA_COLOUR,
        markeredgecolor=DATA_COLOUR,
        markersize=2.5,
        elinewidth=0.6,
        capsize=0,
        linestyle="none",
        label="Native-injection observed spectrum",
        zorder=5,
    )
    spectrum_axis.errorbar(
        wavelength,
        shared_observed_ppm,
        yerr=shared_uncertainty_ppm,
        fmt="s",
        color=DATA_COLOUR,
        markerfacecolor="white",
        markeredgecolor=DATA_COLOUR,
        markersize=2.5,
        elinewidth=0.6,
        capsize=0,
        linestyle="none",
        label="Shared-injection observed spectrum",
        zorder=5,
    )

    for quantiles, hatch in ((shared_quantiles, "////"), (native_quantiles, None)):
        spectrum_axis.fill_between(
            wavelength,
            quantiles["q025"],
            quantiles["q975"],
            color=POSTERIOR_COLOUR,
            alpha=0.11 if hatch else 0.14,
            hatch=hatch,
            linewidth=0.0,
            zorder=1,
        )
        spectrum_axis.fill_between(
            wavelength,
            quantiles["q16"],
            quantiles["q84"],
            color=POSTERIOR_COLOUR,
            alpha=0.23 if hatch else 0.29,
            hatch=hatch,
            linewidth=0.0,
            zorder=2,
        )

    spectrum_axis.plot(
        wavelength,
        native_quantiles["q50"],
        color=POSTERIOR_COLOUR,
        linewidth=1.0,
        linestyle="-",
        label="Native line-only posterior median model",
        zorder=3,
    )
    spectrum_axis.plot(
        wavelength,
        shared_quantiles["q50"],
        color=POSTERIOR_COLOUR,
        linewidth=1.0,
        linestyle="--",
        label="Shared line-only posterior median model",
        zorder=4,
    )

    for record, quantiles, marker, line_style in (
        (native, native_quantiles, "o", "-"),
        (shared, shared_quantiles, "s", "--"),
    ):
        observed_ppm = record["observed"] * 1.0e6
        uncertainty_ppm = record["uncertainty"] * 1.0e6
        median_residual = observed_ppm - quantiles["q50"]
        residual_axis.fill_between(
            wavelength,
            observed_ppm - quantiles["q975"],
            observed_ppm - quantiles["q025"],
            color=POSTERIOR_COLOUR,
            alpha=0.11,
            hatch="////" if marker == "s" else None,
            linewidth=0.0,
            zorder=1,
        )
        residual_axis.fill_between(
            wavelength,
            observed_ppm - quantiles["q84"],
            observed_ppm - quantiles["q16"],
            color=POSTERIOR_COLOUR,
            alpha=0.21,
            hatch="////" if marker == "s" else None,
            linewidth=0.0,
            zorder=2,
        )
        residual_axis.plot(
            wavelength,
            median_residual,
            color=POSTERIOR_COLOUR,
            linestyle=line_style,
            linewidth=0.9,
            zorder=3,
        )
        residual_axis.errorbar(
            wavelength,
            median_residual,
            yerr=uncertainty_ppm,
            fmt=marker,
            color=DATA_COLOUR,
            markerfacecolor=DATA_COLOUR if marker == "o" else "white",
            markeredgecolor=DATA_COLOUR,
            markersize=2.0,
            elinewidth=0.45,
            capsize=0,
            linestyle="none",
            zorder=4,
        )
    residual_axis.axhline(0.0, color=DATA_COLOUR, linewidth=0.65, zorder=0)

    spectrum_axis.set_ylabel("Eclipse depth (ppm)")
    residual_axis.set_ylabel("Observed − model (ppm)")
    residual_axis.set_xlabel("Wavelength (µm)")
    for axis in (spectrum_axis, residual_axis):
        _style_axis(axis)
    handles = [
        Line2D([0], [0], marker="o", color=DATA_COLOUR, linestyle="none", markersize=3,
               markerfacecolor=DATA_COLOUR, label="Native-injection observed spectrum"),
        Line2D([0], [0], marker="s", color=DATA_COLOUR, linestyle="none", markersize=3,
               markerfacecolor="white", label="Shared-injection observed spectrum"),
        Line2D([0], [0], color=POSTERIOR_COLOUR, linestyle="-", linewidth=1,
               label="Native line-only posterior median model"),
        Line2D([0], [0], color=POSTERIOR_COLOUR, linestyle="--", linewidth=1,
               label="Shared line-only posterior median model"),
        Patch(facecolor=POSTERIOR_COLOUR, alpha=0.27, label="1-sigma interval"),
        Patch(facecolor=POSTERIOR_COLOUR, alpha=0.12, hatch="////", label="2-sigma interval"),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=2,
        frameon=False,
        columnspacing=1.5,
        handlelength=2.3,
    )
    figure.subplots_adjust(left=0.12, right=0.99, bottom=0.18, top=0.99, hspace=0.05)
    for extension in ("png", "pdf"):
        figure.savefig(
            output_directory / f"paired_spectrum_residuals.{extension}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)


def _plot_gas_abundances(
    native: dict[str, Any], shared: dict[str, Any], output_directory: Path
) -> None:
    figure, axis = plt.subplots(figsize=(6.8, 3.9))
    centers = np.arange(len(GAS_PARAMETERS), dtype=float) * 2.0
    native_y = centers - 0.34
    shared_y = centers + 0.34

    for index, (species, parameter_name) in enumerate(GAS_PARAMETERS):
        truth = native["truth"][parameter_name]
        axis.plot(
            truth,
            centers[index],
            marker="|",
            color=DATA_COLOUR,
            markersize=10,
            markeredgewidth=1.5,
            linestyle="none",
            zorder=6,
        )
        for record, y, method in (
            (native, native_y[index], "native"),
            (shared, shared_y[index], "shared"),
        ):
            quantiles = record["parameter_quantiles"][parameter_name]
            line_style = "-" if method == "native" else "--"
            marker = "o" if method == "native" else "s"
            axis.plot(
                [quantiles["q025"], quantiles["q975"]],
                [y, y],
                color=MODEL_COLOUR,
                alpha=0.44,
                linewidth=1.0,
                linestyle=line_style,
                solid_capstyle="round",
                zorder=1,
            )
            axis.plot(
                [quantiles["q16"], quantiles["q84"]],
                [y, y],
                color=POSTERIOR_COLOUR,
                linewidth=3.2,
                linestyle=line_style,
                solid_capstyle="round",
                zorder=2,
            )
            axis.plot(
                quantiles["q50"],
                y,
                marker=marker,
                color=POSTERIOR_COLOUR,
                markerfacecolor=POSTERIOR_COLOUR if method == "native" else "white",
                markeredgecolor=POSTERIOR_COLOUR,
                markeredgewidth=1.0,
                markersize=4.2,
                linestyle="none",
                zorder=4,
            )

    axis.set_yticks(centers, [species for species, _ in GAS_PARAMETERS])
    axis.invert_yaxis()
    axis.set_xlabel(r"$\log_{10}$ VMR")
    axis.set_ylabel("Fitted gas")
    axis.set_ylim(centers[-1] + 0.95, centers[0] - 0.95)
    axis.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(2))
    _style_axis(axis)
    handles = [
        Line2D([0], [0], color=MODEL_COLOUR, linestyle="-", linewidth=1.2,
               marker="o", markerfacecolor=POSTERIOR_COLOUR, markeredgecolor=POSTERIOR_COLOUR,
               label="Native line-only posterior median"),
        Line2D([0], [0], color=MODEL_COLOUR, linestyle="--", linewidth=1.2,
               marker="s", markerfacecolor="white", markeredgecolor=POSTERIOR_COLOUR,
               label="Shared line-only posterior median"),
        Line2D([0], [0], color=MODEL_COLOUR, linewidth=1.0, alpha=0.44,
               label="2-sigma interval"),
        Line2D([0], [0], color=POSTERIOR_COLOUR, linewidth=3.2,
               label="1-sigma interval"),
        Line2D([0], [0], marker="|", color=DATA_COLOUR, linestyle="none",
               markersize=9, markeredgewidth=1.5, label="Injected truth"),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
        frameon=False,
        columnspacing=1.4,
        handlelength=2.1,
    )
    figure.subplots_adjust(left=0.12, right=0.99, bottom=0.21, top=0.99)
    for extension in ("png", "pdf"):
        figure.savefig(
            output_directory / f"paired_gas_abundances.{extension}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)


def _summary(native: dict[str, Any], shared: dict[str, Any]) -> dict[str, Any]:
    gases: dict[str, Any] = {}
    for species, parameter_name in GAS_PARAMETERS:
        gases[species] = {
            "parameter": parameter_name,
            "truth": native["truth"][parameter_name],
            "native_line_only": native["parameter_quantiles"][parameter_name],
            "shared_line_only": shared["parameter_quantiles"][parameter_name],
        }
    return {
        "interval_definition": {
            "1-sigma": "central weighted q16-q84 for parameters; q16-q84 of 100 saved draws for spectra",
            "2-sigma": "central weighted q2.5-q97.5 for parameters; q2.5-q97.5 of 100 saved draws for spectra",
            "representative_model": "posterior median",
            "parameter_sample_source": "all native weighted samples and their saved posterior weights",
            "spectral_sample_source": "the same 100 matched posterior draws saved for each retrieval",
            "paired_observations": "each retrieval is plotted against its own PICASO-injected spectrum",
        },
        "runs": {
            "native_line_only": {
                "run_id": native["run_id"],
                "directory": str(native["run_directory"]),
                "weighted_sample_count": native["sample_count"],
            },
            "shared_line_only": {
                "run_id": shared["run_id"],
                "directory": str(shared["run_directory"]),
                "weighted_sample_count": shared["sample_count"],
            },
        },
        "gas_abundances": gases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-run", type=Path, required=True)
    parser.add_argument("--shared-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    native_directory = args.native_run.resolve(strict=True)
    shared_directory = args.shared_run.resolve(strict=True)
    output_directory = args.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    _apply_style()
    native = _load_run(native_directory, "native line-only")
    shared = _load_run(shared_directory, "shared line-only")
    _assert_matched_observations(native, shared)

    _plot_spectrum(native, shared, output_directory)
    _plot_gas_abundances(native, shared, output_directory)
    summary = _summary(native, shared)
    (output_directory / "paired_co_recovery_intervals.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_directory / "figure_captions.txt").write_text(
        "paired_spectrum_residuals: Each retrieval is shown with its own PICASO-injected "
        "observed eclipse spectrum and posterior median model. Filled circles mark the "
        "native-injection observation; open squares mark the shared-injection observation. "
        "Shaded regions show central 1-sigma and 2-sigma intervals from the 100 matched "
        "posterior draws. The lower panel shows each observation minus its own posterior "
        "median model.\n"
        "paired_gas_abundances: Full-weighted-posterior medians and central 1-sigma "
        "(q16-q84) and 2-sigma (q2.5-q97.5) intervals for the four fitted gas VMRs. "
        "Black ticks show the injected truth.\n",
        encoding="utf-8",
    )
    print(f"Wrote paired plots and interval summary to {output_directory}")


if __name__ == "__main__":
    main()
