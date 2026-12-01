"""Adapters for PICASO tests using one exact shared correlated-k bundle.

The adapter writes ROBERT ``CorrelatedKTable`` values to the per-species HDF5
layout read by PICASO's public ``resortrebin`` loader. It does not interpolate
or regrid source tables. The thermal forward path uses PICASO's native SH4
solver and native resort-rebin gas mixer. CIA and Rayleigh are disabled so the
PICASO and ROBERT shared-table cases use molecular lines only.

PICASO stores log coefficients. Exact zero coefficients are stored as
``-inf``. The wrapper keeps PICASO's native mixing at each P/T corner and uses
an exact-zero-aware log blend between those corners. It does not replace zero
with a numerical floor.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray


AVOGADRO_PER_MOLE = 6.02214086e23
MOLECULAR_SPECIES = ("H2O", "CO", "CO2", "CH4")


def _finite_1d(name: str, values: Any) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < 2 or not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} must be a finite one-dimensional axis with >=2 points"
        )
    return array


def _validate_strict_axis(
    name: str, values: NDArray[np.float64], *, positive: bool
) -> None:
    if positive and np.any(values <= 0.0):
        raise ValueError(f"{name} must contain only positive values")
    differences = np.diff(values)
    if not (np.all(differences > 0.0) or np.all(differences < 0.0)):
        raise ValueError(f"{name} must be strictly monotonic")


def _bundle_data(bundle: Any) -> dict[str, Any]:
    """Validate the shared bundle contract and return read-only array views."""

    species = tuple(str(item) for item in bundle.species)
    if not species or len(set(species)) != len(species):
        raise ValueError("bundle species must be non-empty and unique")
    if any(re.fullmatch(r"[A-Za-z0-9_+-]+", item) is None for item in species):
        raise ValueError("bundle species names are not safe PICASO file names")

    pressure = _finite_1d("bundle.pressure_bar", bundle.pressure_bar)
    temperature = _finite_1d("bundle.temperature_K", bundle.temperature_K)
    wavenumber = _finite_1d(
        "bundle.wavenumber_centers_cm_inverse",
        bundle.wavenumber_centers_cm_inverse,
    )
    g_samples = _finite_1d("bundle.g_samples", bundle.g_samples)
    g_weights = _finite_1d("bundle.g_weights", bundle.g_weights)
    _validate_strict_axis("pressure_bar", pressure, positive=True)
    _validate_strict_axis("temperature_K", temperature, positive=True)
    _validate_strict_axis("wavenumber_centers_cm_inverse", wavenumber, positive=True)
    if np.any(g_samples < 0.0) or np.any(g_samples > 1.0):
        raise ValueError("g samples must be within [0, 1]")
    if np.any(g_weights < 0.0) or not np.isclose(
        np.sum(g_weights), 1.0, rtol=1.0e-8, atol=1.0e-10
    ):
        raise ValueError("g weights must be non-negative and sum to one")
    if g_samples.shape != g_weights.shape:
        raise ValueError("g sample and weight axes must have the same shape")

    widths = _finite_1d(
        "bundle.delta_wavenumber_cm_inverse",
        bundle.delta_wavenumber_cm_inverse,
    )
    if widths.shape != wavenumber.shape or np.any(widths <= 0.0):
        raise ValueError(
            "PICASO bin widths must be positive and match the wavenumber grid"
        )
    edges_value = getattr(bundle, "wavenumber_edges_cm_inverse", None)
    edges: NDArray[np.float64] | None = None
    if edges_value is not None:
        edges = np.asarray(edges_value, dtype=float)
        if edges.ndim != 1 or edges.size != wavenumber.size + 1:
            raise ValueError(
                "wavenumber edges must contain one more point than centers"
            )
        if not np.all(np.isfinite(edges)):
            raise ValueError("wavenumber edges must be finite")
        _validate_strict_axis("wavenumber_edges_cm_inverse", edges, positive=True)
        if not np.allclose(np.abs(np.diff(edges)), widths, rtol=2.0e-12, atol=0.0):
            raise ValueError(
                "declared PICASO widths differ from exact shared bin edges"
            )
        lower = np.minimum(edges[:-1], edges[1:])
        upper = np.maximum(edges[:-1], edges[1:])
        if np.any((wavenumber <= lower) | (wavenumber >= upper)):
            raise ValueError(
                "each wavenumber center must lie inside its exact bin edges"
            )

    tables = bundle.tables
    if isinstance(tables, Mapping):
        by_species = {name: tables[name] for name in species}
    else:
        by_species = {str(table.species): table for table in tables}
    if set(by_species) != set(species):
        raise ValueError("bundle table names do not match the ordered species list")

    expected_shape = (pressure.size, temperature.size, wavenumber.size, g_samples.size)
    for name in species:
        table = by_species[name]
        if str(table.unit).strip().lower() not in {
            "cm^2/molecule",
            "cm2/molecule",
        }:
            raise ValueError(f"{name} units must be cm^2/molecule; got {table.unit!r}")
        for axis_name, actual, expected in (
            ("pressure_bar", table.pressure_bar, pressure),
            ("temperature_K", table.temperature_K, temperature),
            ("wavenumber_cm_inverse", table.wavenumber_cm_inverse, wavenumber),
            ("g_samples", table.g_samples, g_samples),
            ("g_weights", table.g_weights, g_weights),
        ):
            if not np.array_equal(np.asarray(actual), expected):
                raise ValueError(
                    f"{name} {axis_name} differs from the exact bundle axis"
                )
        coefficients = np.asarray(table.kcoeff, dtype=float)
        if coefficients.shape != expected_shape:
            raise ValueError(
                f"{name} kcoeff shape {coefficients.shape} differs from {expected_shape}"
            )
        if not np.all(np.isfinite(coefficients)) or np.any(coefficients < 0.0):
            raise ValueError(f"{name} coefficients must be finite and non-negative")

    return {
        "species": species,
        "tables": by_species,
        "pressure_bar": pressure,
        "temperature_K": temperature,
        "wavenumber_cm_inverse": wavenumber,
        "delta_wavenumber_cm_inverse": widths,
        "wavenumber_edges_cm_inverse": edges,
        "g_samples": g_samples,
        "g_weights": g_weights,
    }


def _source_sha256(bundle: Any, species: str) -> str:
    values = getattr(bundle, "source_sha256", {})
    digest = values.get(species, "") if isinstance(values, Mapping) else ""
    if digest and re.fullmatch(r"[0-9a-fA-F]{64}", str(digest)) is None:
        raise ValueError(f"invalid SHA256 recorded for {species}")
    return str(digest)


def _metadata_json(bundle: Any) -> str:
    provenance = getattr(bundle, "provenance", {})
    if callable(provenance):
        provenance = provenance()
    try:
        return json.dumps(
            provenance, sort_keys=True, default=str, separators=(",", ":")
        )
    except (TypeError, ValueError):
        return "{}"


def _write_species_hdf5(
    path: Path, bundle: Any, data: Mapping[str, Any], species: str
) -> dict[str, Any]:
    table = data["tables"][species]
    source_path = getattr(bundle, "source_paths", {})
    source_path_value = (
        source_path.get(species, "") if isinstance(source_path, Mapping) else ""
    )
    coefficients = np.asarray(table.kcoeff, dtype=float)
    n_pressure, n_temperature, n_wavenumber, n_g = coefficients.shape
    zero_count = int(np.count_nonzero(coefficients == 0.0))
    positive_min = (
        float(np.min(coefficients[coefficients > 0.0]))
        if zero_count < coefficients.size
        else None
    )
    relative_error_max = 0.0

    with h5py.File(path, "w") as handle:
        handle.create_dataset("wno", data=data["wavenumber_cm_inverse"])
        handle.create_dataset("delta_wno", data=data["delta_wavenumber_cm_inverse"])
        handle.create_dataset("pressures", data=data["pressure_bar"])
        handle.create_dataset("temperatures", data=data["temperature_K"])
        handle.create_dataset("gauss_pts", data=data["g_samples"])
        handle.create_dataset("gauss_wts", data=data["g_weights"])
        handle.create_dataset(
            "nc_p",
            data=np.full(n_temperature, n_pressure, dtype=np.int32),
        )
        logged = handle.create_dataset(
            "kcoeffs",
            shape=(n_pressure, n_temperature, n_wavenumber, n_g),
            dtype=np.float64,
            chunks=(1, 1, min(n_wavenumber, 128), n_g),
        )
        for p_index in range(n_pressure):
            raw = coefficients[p_index]
            log_values = np.full(raw.shape, -np.inf, dtype=np.float64)
            np.log(raw, out=log_values, where=raw > 0.0)
            logged[p_index] = log_values
            restored = np.exp(log_values)
            if not np.array_equal(restored == 0.0, raw == 0.0):
                raise ValueError(
                    f"{species} exact zero coefficients did not round-trip"
                )
            positive = raw > 0.0
            if np.any(positive):
                relative = np.abs(restored[positive] / raw[positive] - 1.0)
                relative_error_max = max(relative_error_max, float(np.max(relative)))
        handle.attrs["robert_source_path"] = str(source_path_value)
        handle.attrs["robert_source_sha256"] = _source_sha256(bundle, species)
        handle.attrs["robert_coefficient_unit"] = "cm^2/molecule"
        handle.attrs["picaso_kcoeffs_storage"] = "natural logarithm; exact zero is -inf"
        handle.attrs["robert_provenance_json"] = _metadata_json(bundle)
        handle.flush()

    return {
        "species": species,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "source_path": str(source_path_value),
        "source_sha256": _source_sha256(bundle, species),
        "coefficient_count": int(coefficients.size),
        "exact_zero_count": zero_count,
        "positive_coefficient_min_cm2_molecule": positive_min,
        "positive_value_log_exp_max_relative_error": relative_error_max,
    }


def write_picaso_resortrebin_database(
    bundle: Any, target_dir: str | Path
) -> dict[str, Any]:
    """Write an exact shared bundle as PICASO ``<species>_1460.hdf5`` files.

    The target must not exist. Staging occurs beside the destination and the
    directory is promoted only after all HDF5 axes and coefficient values pass
    readback checks.
    """

    data = _bundle_data(bundle)
    target = Path(target_dir).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"refusing to replace existing PICASO database: {target}")

    temporary = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent)
    )
    products: list[dict[str, Any]] = []
    try:
        for species in data["species"]:
            path = temporary / f"{species}_1460.hdf5"
            products.append(_write_species_hdf5(path, bundle, data, species))
        _validate_picaso_database(temporary, data)
        os.replace(temporary, target)
    except Exception:
        # Preserve the failed staging directory for diagnosis; it is never
        # presented as a complete database because promotion did not occur.
        raise
    return {
        "database_dir": str(target),
        "species": list(data["species"]),
        "pressure_count": int(data["pressure_bar"].size),
        "temperature_count": int(data["temperature_K"].size),
        "wavenumber_count": int(data["wavenumber_cm_inverse"].size),
        "g_count": int(data["g_samples"].size),
        "files": products,
        "zero_policy": "exact zeros stored as -inf; no opacity floor",
    }


def _validate_picaso_database(directory: Path, data: Mapping[str, Any]) -> None:
    expected_axes = {
        "wno": data["wavenumber_cm_inverse"],
        "delta_wno": data["delta_wavenumber_cm_inverse"],
        "pressures": data["pressure_bar"],
        "temperatures": data["temperature_K"],
        "gauss_pts": data["g_samples"],
        "gauss_wts": data["g_weights"],
        "nc_p": np.full(
            data["temperature_K"].size,
            data["pressure_bar"].size,
            dtype=np.int32,
        ),
    }
    for species in data["species"]:
        path = directory / f"{species}_1460.hdf5"
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty staged PICASO table: {path}")
        table = data["tables"][species]
        with h5py.File(path, "r") as handle:
            missing = set((*expected_axes, "kcoeffs")) - set(handle.keys())
            if missing:
                raise ValueError(f"{species} staged file is missing {sorted(missing)}")
            for name, expected in expected_axes.items():
                if not np.array_equal(np.asarray(handle[name]), expected):
                    raise ValueError(f"{species} staged {name} failed exact readback")
            if handle["kcoeffs"].shape != np.asarray(table.kcoeff).shape:
                raise ValueError(f"{species} staged kcoeff shape changed")
            for p_index in range(handle["kcoeffs"].shape[0]):
                restored = np.exp(np.asarray(handle["kcoeffs"][p_index]))
                expected = np.asarray(table.kcoeff[p_index], dtype=float)
                if not np.array_equal(restored == 0.0, expected == 0.0):
                    raise ValueError(f"{species} exact zero pattern failed readback")
                positive = expected > 0.0
                if np.any(positive) and not np.allclose(
                    restored[positive], expected[positive], rtol=2.0e-14, atol=0.0
                ):
                    raise ValueError(f"{species} positive coefficients failed readback")


def picaso_rectangular_mixing_indices(
    atmosphere: Any,
    pressure_bar: Sequence[float] | NDArray[np.float64],
    temperature_K: Sequence[float] | NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Return PICASO-style brackets with endpoint clamping on lookup only.

    Index rows are pressure-low, pressure-high, temperature-low,
    temperature-high. Temperature fractions are linear in inverse K and
    pressure fractions are linear in log10(bar), as in native PICASO.
    """

    p_grid = _finite_1d("PICASO pressure axis", pressure_bar)
    t_grid = _finite_1d("PICASO temperature axis", temperature_K)
    if np.any(p_grid <= 0.0) or np.any(t_grid <= 0.0):
        raise ValueError("PICASO pressure and temperature axes must be positive")
    if np.any(np.diff(p_grid) <= 0.0) or np.any(np.diff(t_grid) <= 0.0):
        raise ValueError(
            "PICASO rectangular pressure and temperature axes must increase"
        )
    pressure = np.asarray(atmosphere.layer["pressure"], dtype=float)
    conversion = float(atmosphere.c.pconv)
    temperature = np.asarray(atmosphere.layer["temperature"], dtype=float)
    if pressure.ndim != 1 or temperature.shape != pressure.shape:
        raise ValueError(
            "PICASO layer pressure and temperature arrays are inconsistent"
        )
    if not np.isfinite(conversion) or conversion <= 0.0:
        raise ValueError("PICASO pressure conversion must be positive")
    pressure_bar_layer = pressure / conversion
    if (
        np.any(~np.isfinite(pressure_bar_layer))
        or np.any(pressure_bar_layer <= 0.0)
        or np.any(~np.isfinite(temperature))
        or np.any(temperature <= 0.0)
    ):
        raise ValueError("PICASO layer state must contain positive finite P and T")

    log_grid = np.log10(p_grid)
    log_layer = np.log10(np.clip(pressure_bar_layer, p_grid[0], p_grid[-1]))
    p_low = np.clip(
        np.searchsorted(log_grid, log_layer, side="right") - 1, 0, p_grid.size - 2
    )
    p_high = p_low + 1
    p_fraction = (log_layer - log_grid[p_low]) / (log_grid[p_high] - log_grid[p_low])

    clipped_temperature = np.clip(temperature, t_grid[0], t_grid[-1])
    inv_grid = 1.0 / t_grid
    inv_layer = 1.0 / clipped_temperature
    t_low = np.clip(
        np.searchsorted(t_grid, clipped_temperature, side="right") - 1,
        0,
        t_grid.size - 2,
    )
    t_high = t_low + 1
    inv_low = inv_grid[t_low]
    inv_high = inv_grid[t_high]
    t_fraction = (inv_layer - inv_low) / (inv_high - inv_low)

    indices = np.vstack((p_low, p_high, t_low, t_high)).astype(np.int64, copy=False)
    return indices, t_fraction, p_fraction


def _zero_aware_log_blend(
    corner_log_k: NDArray[np.float64],
    t_fraction: NDArray[np.float64],
    p_fraction: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Blend four log-k corners, preserving exact zeros without ``0 * -inf``."""

    values = np.asarray(corner_log_k, dtype=float)
    t = np.asarray(t_fraction, dtype=float)
    p = np.asarray(p_fraction, dtype=float)
    if (
        values.ndim != 4
        or values.shape[-1] != 4
        or values.shape[0] != t.size
        or p.shape != t.shape
    ):
        raise ValueError(
            "mixed corner logs and interpolation fractions have incompatible shapes"
        )
    if np.any(np.isnan(values)) or np.any(np.isposinf(values)):
        raise ValueError("PICASO mixed log-k contains NaN or positive infinity")
    if np.any(~np.isfinite(t)) or np.any(~np.isfinite(p)):
        raise ValueError("PICASO interpolation fractions must be finite")
    if np.any(
        (t < -1.0e-12) | (t > 1.0 + 1.0e-12) | (p < -1.0e-12) | (p > 1.0 + 1.0e-12)
    ):
        raise ValueError(
            "clamped PICASO interpolation fractions must lie within [0, 1]"
        )

    weights = np.stack(
        (
            (1.0 - t) * (1.0 - p),
            t * (1.0 - p),
            (1.0 - t) * p,
            t * p,
        ),
        axis=-1,
    )
    weights = weights[:, None, None, :]
    zero_corner = np.isneginf(values) & (weights > 0.0)
    safe_logs = np.where(weights > 0.0, values, 0.0)
    blended = np.exp(np.sum(safe_logs * weights, axis=-1))
    blended[np.any(zero_corner, axis=-1)] = 0.0
    if not np.all(np.isfinite(blended)) or np.any(blended < 0.0):
        raise ValueError(
            "zero-aware PICASO P/T interpolation produced invalid coefficients"
        )
    return blended


def _restore_absolute_line_vmr(
    mixed_cross_section_cm2_molecule: NDArray[np.float64],
    species_vmr: Sequence[NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Convert a VMR-normalized line mixture to absolute gas abundance."""

    mixed = np.asarray(mixed_cross_section_cm2_molecule, dtype=float)
    vmr_arrays = [np.asarray(values, dtype=float) for values in species_vmr]
    if mixed.ndim != 3 or not vmr_arrays:
        raise ValueError("mixed line opacity must be layer x wavelength x g")
    if any(values.shape != (mixed.shape[0],) for values in vmr_arrays):
        raise ValueError("line VMR arrays must have one value per atmosphere layer")
    if any(
        np.any(~np.isfinite(values)) or np.any(values <= 0.0) for values in vmr_arrays
    ):
        raise ValueError(
            "loaded line-gas VMRs must be positive and finite; no floor is applied"
        )
    total_vmr = np.sum(np.stack(vmr_arrays, axis=0), axis=0)
    if np.any(~np.isfinite(total_vmr)) or np.any(total_vmr <= 0.0):
        raise ValueError("sum of loaded line-gas VMRs must be positive and finite")
    if np.any(~np.isfinite(mixed)) or np.any(mixed < 0.0):
        raise ValueError("mixed line cross sections must be finite and non-negative")
    return mixed * AVOGADRO_PER_MOLE * total_vmr[:, None, None]


def _exact_wavelength_support(wavenumber, edges):
    """Convert the declared shared wavenumber edges to exact wavelength bins."""
    if edges is None:
        raise ValueError("Shared PICASO tables must declare spectral bin edges")
    centers = 1.0e4 / wavenumber
    first = 1.0e4 / edges[:-1]
    second = 1.0e4 / edges[1:]
    order = np.argsort(centers)
    return (
        centers[order],
        np.minimum(first, second)[order],
        np.maximum(first, second)[order],
        order.astype(np.int64),
    )


def _install_line_mixer(opacity: Any, line_species: Sequence[str]) -> None:
    """Use native PICASO resort-rebin mixing with exact-zero-safe P/T blending."""

    from picaso.deq_chem import mix_all_gases_gasesfly

    species = tuple(line_species)
    if not species or len(set(species)) != len(species):
        raise ValueError("line species must be non-empty and unique")
    if set(opacity.molecules) != set(species):
        raise ValueError(
            "PICASO loaded line species differ from requested species: "
            f"loaded={tuple(opacity.molecules)!r}, requested={species!r}"
        )

    def exact_rectangular_lookup(
        atmosphere: Any,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        return picaso_rectangular_mixing_indices(
            atmosphere,
            opacity.pressures,
            opacity.temps,
        )

    opacity.get_mixing_indices = exact_rectangular_lookup

    kappas: list[NDArray[np.float64]] = []
    for name in species:
        if name not in opacity.kappas:
            raise ValueError(f"PICASO has no correlated-k table for {name}")
        log_k = np.asarray(opacity.kappas[name], dtype=float)
        if np.any(np.isnan(log_k)) or np.any(np.isposinf(log_k)):
            raise ValueError(f"PICASO log-k table for {name} contains invalid values")
        kappas.append(log_k)
    g_points = np.asarray(opacity.gauss_pts, dtype=float)
    g_weights = np.asarray(opacity.gauss_wts, dtype=float)

    def mix_and_restore_absolute_vmr(atmosphere: Any, exclude_mol: Any = 1) -> None:
        del exclude_mol  # Frozen Stage 9 supplies continuum and Rayleigh exclusions.
        actual_species = tuple(name for name in species if name in atmosphere.molecules)
        if actual_species != species:
            raise ValueError("PICASO atmosphere does not contain every loaded line gas")
        mixes: list[NDArray[np.float64]] = []
        for name in species:
            values = np.asarray(atmosphere.layer["mixingratios"][name], dtype=float)
            if (
                values.ndim != 1
                or not np.all(np.isfinite(values))
                or np.any(values <= 0.0)
            ):
                raise ValueError(
                    f"PICASO line-gas VMR for {name} must be positive and finite; no zero floor is applied"
                )
            mixes.append(values)

        indices, t_fraction, p_fraction = opacity.get_mixing_indices(atmosphere)
        corner_log_k = np.asarray(
            mix_all_gases_gasesfly(kappas, mixes, g_points, g_weights, indices),
            dtype=float,
        )
        mixed_k = _zero_aware_log_blend(corner_log_k, t_fraction, p_fraction)
        opacity.molecular_opa = _restore_absolute_line_vmr(mixed_k, mixes)

    opacity.mix_my_opacities_gasesfly = mix_and_restore_absolute_vmr


def _make_forward_class() -> type[Any]:
    import emission_intercomparison_v2_stage_9_native as frozen

    class PicasoLineOnlyForward(frozen.PicasoNativeForward):
        def __init__(
            self,
            common: Mapping[str, Any],
            scenario_name: str,
            *,
            database_dir: str | Path,
            line_species: Sequence[str],
            expected_axes: Mapping[str, NDArray[np.float64]] | None = None,
        ) -> None:
            from picaso import justdoit as jdi

            frozen.NativeForward.__init__(self, common, scenario_name)
            reference = (
                Path(os.environ.get("picaso_refdata", "")).expanduser().resolve()
            )
            database = Path(database_dir).expanduser().resolve()
            if not reference.is_dir():
                raise RuntimeError(
                    "picaso_refdata must point to an existing reference directory"
                )
            if not database.is_dir():
                raise FileNotFoundError(
                    f"PICASO correlated-k directory is missing: {database}"
                )
            self.line_species = tuple(str(name) for name in line_species)
            self.opacity = jdi.opannection(
                method="resortrebin",
                ck_db=str(database),
                preload_gases=list(self.line_species),
                verbose=False,
            )
            if set(self.opacity.molecules) != set(self.line_species):
                raise ValueError(
                    "PICASO loader returned unexpected ordered species: "
                    f"{tuple(self.opacity.molecules)!r}"
                )
            if expected_axes is not None:
                for attribute, expected in (
                    ("pressures", expected_axes["pressure_bar"]),
                    ("temps", expected_axes["temperature_K"]),
                    ("wno", expected_axes["wavenumber_cm_inverse"]),
                    ("delta_wno", expected_axes["delta_wavenumber_cm_inverse"]),
                    ("gauss_pts", expected_axes["g_samples"]),
                    ("gauss_wts", expected_axes["g_weights"]),
                ):
                    if not np.array_equal(
                        np.asarray(getattr(self.opacity, attribute)), expected
                    ):
                        raise ValueError(
                            f"PICASO loader changed exact {attribute} axis"
                        )
            self.opacity.avail_continuum = []
            self.opacity.rayleigh_molecules = []
            self.opacity.rayleigh_opa = {}
            if expected_axes is not None:
                _install_line_mixer(self.opacity, self.line_species)
            else:
                native_mix = self.opacity.mix_my_opacities_gasesfly

                def mix_with_absolute_abundances(atmosphere, exclude_mol=1):
                    native_mix(atmosphere, exclude_mol=exclude_mol)
                    total_vmr = np.sum(
                        [
                            np.asarray(atmosphere.layer["mixingratios"][name])
                            for name in self.line_species
                        ],
                        axis=0,
                    )
                    self.opacity.molecular_opa *= total_vmr[:, None, None]

                self.opacity.mix_my_opacities_gasesfly = mix_with_absolute_abundances
            self._picaso_wavenumber = np.asarray(self.opacity.wno, dtype=float)
            self._picaso_delta_wavenumber = np.asarray(
                self.opacity.delta_wno, dtype=float
            )
            if expected_axes is None:
                support = frozen._picaso_native_wavelength_support(
                    self._picaso_wavenumber, self._picaso_delta_wavenumber
                )
            else:
                support = _exact_wavelength_support(
                    self._picaso_wavenumber,
                    expected_axes["wavenumber_edges_cm_inverse"],
                )
            (
                self._picaso_wavelength,
                self._picaso_bin_lower_micron,
                self._picaso_bin_upper_micron,
                self._picaso_wavelength_order,
            ) = support
            self.native_binning_method = "picaso_native_bin_support_overlap"

    return PicasoLineOnlyForward


def make_picaso_shared_forward(
    common: Mapping[str, Any],
    scenario_name: str,
    bundle: Any,
    database_dir: str | Path,
) -> Any:
    """Create the PICASO SH4 forward model for exact shared line tables."""

    data = _bundle_data(bundle)
    if data["species"] != MOLECULAR_SPECIES:
        raise ValueError(
            f"shared PICASO comparison requires species {MOLECULAR_SPECIES!r}; "
            f"got {data['species']!r}"
        )
    return _make_forward_class()(
        common,
        scenario_name,
        database_dir=database_dir,
        line_species=data["species"],
        expected_axes=data,
    )


def make_picaso_native_line_only_forward(
    common: Mapping[str, Any],
    scenario_name: str,
    database_dir: str | Path,
) -> Any:
    """Create native PICASO's four-gas control with absolute line abundances.

    This applies the same sum-of-loaded-VMR restoration as the shared-table
    adapter. It does not add CIA or Rayleigh opacity.
    """

    return _make_forward_class()(
        common,
        scenario_name,
        database_dir=database_dir,
        line_species=MOLECULAR_SPECIES,
    )


def _synthetic_bundle() -> Any:
    from types import SimpleNamespace

    pressure = np.array([1.0e-4, 1.0e-2])
    temperature = np.array([500.0, 1000.0])
    wavenumber = np.array([1000.0, 1500.0, 2000.0])
    widths = np.array([375.0, 500.0, 375.0])
    edges = np.array([875.0, 1250.0, 1750.0, 2125.0])
    g_samples = np.array([0.25, 0.75])
    g_weights = np.array([0.5, 0.5])
    table_map: dict[str, Any] = {}
    for index, species in enumerate(MOLECULAR_SPECIES):
        kcoeff = np.full((2, 2, 3, 2), (index + 1) * 1.0e-27)
        kcoeff[0, 0, 0, 0] = 0.0 if species != "H2O" else 1.0e-28
        table_map[species] = SimpleNamespace(
            species=species,
            unit="cm^2/molecule",
            pressure_bar=pressure.copy(),
            temperature_K=temperature.copy(),
            wavenumber_cm_inverse=wavenumber.copy(),
            g_samples=g_samples.copy(),
            g_weights=g_weights.copy(),
            kcoeff=kcoeff,
        )
    return SimpleNamespace(
        species=MOLECULAR_SPECIES,
        tables=table_map,
        pressure_bar=pressure,
        temperature_K=temperature,
        wavenumber_centers_cm_inverse=wavenumber,
        delta_wavenumber_cm_inverse=widths,
        wavenumber_edges_cm_inverse=edges,
        g_samples=g_samples,
        g_weights=g_weights,
        source_paths={name: f"synthetic/{name}.h5" for name in MOLECULAR_SPECIES},
        source_sha256={},
        provenance={"test_only": True},
    )


def run_synthetic_self_test() -> None:
    """Check HDF serialization, endpoint brackets, and exact-zero blending."""

    from types import SimpleNamespace

    bundle = _synthetic_bundle()
    data = _bundle_data(bundle)
    _, lower, upper, order = _exact_wavelength_support(
        data["wavenumber_cm_inverse"], data["wavenumber_edges_cm_inverse"]
    )
    np.testing.assert_array_equal(lower[1:], upper[:-1])
    np.testing.assert_array_equal(order, [2, 1, 0])
    with tempfile.TemporaryDirectory(prefix="picaso-shared-ktables-self-test-") as root:
        target = Path(root) / "tables"
        manifest = write_picaso_resortrebin_database(bundle, target)
        _validate_picaso_database(target, data)
        if not manifest["files"][1]["exact_zero_count"]:
            raise AssertionError("synthetic zero coefficient was not serialized")

    atmosphere = SimpleNamespace(
        layer={
            "pressure": np.array([1.0e-8, 1.0e-4, 1.0e2]),
            "temperature": np.array([300.0, 750.0, 1800.0]),
        },
        c=SimpleNamespace(pconv=1.0),
    )
    indices, t_fraction, p_fraction = picaso_rectangular_mixing_indices(
        atmosphere,
        np.array([1.0e-6, 1.0e-3, 1.0]),
        np.array([500.0, 1000.0, 1500.0]),
    )
    if (
        tuple(indices[:, 0]) != (0, 1, 0, 1)
        or p_fraction[0] != 0.0
        or t_fraction[0] != 0.0
    ):
        raise AssertionError("low-end lookup clamp failed")
    if (
        tuple(indices[:, -1]) != (1, 2, 1, 2)
        or p_fraction[-1] != 1.0
        or t_fraction[-1] != 1.0
    ):
        raise AssertionError("high-end lookup clamp failed")

    corner_logs = np.log(np.array([[[[2.0, 3.0, 4.0, 5.0]]], [[[2.0, 3.0, 4.0, 5.0]]]]))
    corner_logs[0, 0, 0, 0] = -np.inf
    blended = _zero_aware_log_blend(
        corner_logs,
        np.array([0.0, 0.0]),
        np.array([0.0, 0.5]),
    )
    if blended[0, 0, 0] != 0.0:
        raise AssertionError("exact zero at a positive-weight corner was not preserved")
    if not np.isclose(blended[1, 0, 0], np.sqrt(2.0 * 4.0)):
        raise AssertionError("zero-weight corner changed a positive exact-grid value")

    absolute = _restore_absolute_line_vmr(
        np.ones((2, 1, 2)),
        (np.array([0.01, 0.02]), np.array([0.03, 0.01])),
    )
    if not np.allclose(absolute[:, 0, 0], AVOGADRO_PER_MOLE * np.array([0.04, 0.03])):
        raise AssertionError("absolute molecular VMR restoration is incorrect")
    try:
        _restore_absolute_line_vmr(
            np.ones((1, 1, 1)),
            (np.array([0.0]), np.array([0.01])),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("zero line-gas VMR was silently accepted")

    class FakeOpacity:
        pass

    opacity = FakeOpacity()
    opacity.pressures = np.array([1.0e-6, 1.0e-3, 1.0])
    opacity.temps = np.array([500.0, 1000.0, 1500.0])
    fake_atmosphere = SimpleNamespace(
        layer={"pressure": np.array([1.0e2]), "temperature": np.array([1800.0])},
        c=SimpleNamespace(pconv=1.0),
    )
    idx, tf, pf = picaso_rectangular_mixing_indices(
        fake_atmosphere, opacity.pressures, opacity.temps
    )
    if tuple(idx[:, 0]) != (1, 2, 1, 2) or tf[0] != 1.0 or pf[0] != 1.0:
        raise AssertionError(
            "rectangular grid failed to select its final valid bracket"
        )


def run_native_mixer_synthetic_self_test() -> None:
    """Test exact-zero handling through PICASO's real resort-rebin mixer."""

    from types import SimpleNamespace

    import pandas as pd
    from picaso.deq_chem import mix_all_gases_gasesfly

    names = MOLECULAR_SPECIES
    pressure = np.array([1.0e-4, 1.0e-2])
    temperature = np.array([500.0, 1000.0])
    g_points = np.array([0.125, 0.375, 0.625, 0.875])
    g_weights = np.full(4, 0.25)
    rng = np.random.default_rng(41)
    log_tables: list[NDArray[np.float64]] = []
    vmrs: list[NDArray[np.float64]] = []
    for species_index, _species in enumerate(names):
        raw = np.exp(rng.normal(-60.0, 2.0, (2, 2, 2, 4)))
        raw[:, :, 0, :] = 0.0
        raw[:, :, 1, 0] = 0.0 if species_index else raw[:, :, 1, 0]
        logged = np.full(raw.shape, -np.inf, dtype=float)
        np.log(raw, out=logged, where=raw > 0.0)
        log_tables.append(logged)
        vmrs.append(np.full(2, 0.01 * (species_index + 1)))

    indices = np.array([[0], [1], [0], [1]], dtype=np.int64)
    native_corner_logs = mix_all_gases_gasesfly(
        log_tables, vmrs, g_points, g_weights, indices
    )
    if np.any(np.isnan(native_corner_logs)) or np.any(np.isposinf(native_corner_logs)):
        raise AssertionError("native PICASO mixer returned NaN or positive infinity")
    if not np.any(np.isneginf(native_corner_logs)):
        raise AssertionError("native PICASO mixer did not retain a fully zero band")

    class FakeOpacity:
        pass

    opacity = FakeOpacity()
    opacity.molecules = list(names)
    opacity.kappas = dict(zip(names, log_tables, strict=True))
    opacity.pressures = pressure
    opacity.temps = temperature
    opacity.gauss_pts = g_points
    opacity.gauss_wts = g_weights
    opacity.get_mixing_indices = lambda atmosphere: picaso_rectangular_mixing_indices(
        atmosphere, pressure, temperature
    )
    atmosphere = SimpleNamespace(
        molecules=np.asarray(names),
        layer={
            "pressure": np.full(2, 1.0e-3),
            "temperature": np.full(2, 750.0),
            "mixingratios": pd.DataFrame(
                {name: vmr for name, vmr in zip(names, vmrs, strict=True)}
            ),
        },
        c=SimpleNamespace(pconv=1.0),
    )
    _install_line_mixer(opacity, names)
    opacity.mix_my_opacities_gasesfly(atmosphere)
    if not np.all(np.isfinite(opacity.molecular_opa)) or np.any(
        opacity.molecular_opa < 0.0
    ):
        raise AssertionError("native mixer abundance scaling returned invalid opacity")
    if not np.allclose(opacity.molecular_opa[0], opacity.molecular_opa[1]):
        raise AssertionError(
            "native mixer abundance scaling differs between equal layers"
        )
    if not np.any(opacity.molecular_opa == 0.0):
        raise AssertionError(
            "native zero band was not preserved after P/T interpolation"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run synthetic serialization, exact-zero, and lookup checks",
    )
    parser.add_argument(
        "--native-mixer-self-test",
        action="store_true",
        help="test zero handling with PICASO's installed native gas mixer",
    )
    args = parser.parse_args()
    if args.self_test:
        run_synthetic_self_test()
        print("synthetic PICASO shared-table adapter checks passed")
        return 0
    if args.native_mixer_self_test:
        run_native_mixer_synthetic_self_test()
        print("synthetic PICASO native-mixer zero/scaling checks passed")
        return 0
    parser.error("select a self-test or import the adapter from a benchmark driver")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
