"""Load shared pRT HDF tables for cross-framework emission benchmarks.

This module keeps source axes and coefficient arrays unchanged. It records
source-file hashes, checks exact common axes and g ordinates, and exposes a
ROBERT adapter that uses the frozen Stage-9 atmospheric and emission paths
without CIA opacity.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from robert_exoplanets import (
    CorrelatedKOpacityProvider,
    CorrelatedKTable,
)


MOLECULAR_SPECIES = ("H2O", "CO", "CO2", "CH4")
_SPECTRAL_EDGE_KEYS = ("bin_edges", "wavenumber_edges_cm_inverse")
_SPECTRAL_WIDTH_KEYS = (
    "delta_wavenumber_cm_inverse",
    "delta_wavenumber",
    "delta_wno",
    "bin_widths_cm_inverse",
    "bin_widths",
)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(values: NDArray[Any]) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    digest = sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _axis_collection_sha256(axes: Mapping[str, NDArray[Any]]) -> str:
    digest = sha256()
    for name, values in axes.items():
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_array_sha256(values).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _decode_attribute(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict").strip()
    return str(value).strip()


def _unit_token(value: str) -> str:
    return value.strip().lower().replace(" ", "").replace("**", "^")


def _support_from_hdf(
    path: Path, n_wavenumber: int
) -> tuple[
    NDArray[np.float64] | None,
    NDArray[np.float64],
    str,
    dict[str, str],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Read exact bin edges or exact per-bin widths from the source file."""

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("pRT HDF loading requires h5py") from exc

    with h5py.File(path, "r") as handle:
        units: dict[str, str] = {}
        for name in ("p", "t", "bin_centers", "samples", "weights", "kcoeff"):
            if name not in handle:
                raise ValueError(f"{path} is missing required HDF dataset {name!r}")
        raw_g_samples = np.asarray(handle["samples"], dtype=np.float64)
        raw_g_weights = np.asarray(handle["weights"], dtype=np.float64)
        for name, expected_unit, allowed in (
            ("p", "bar", {"bar"}),
            ("t", "K", {"k"}),
            ("bin_centers", "cm^-1", {"cm^-1", "cm-1", "1/cm"}),
        ):
            declared = _decode_attribute(handle[name].attrs.get("units", ""))
            if not declared:
                # pRT HDF schema defines these units when the attribute is
                # absent: pressure in bar, temperature in K, wavenumber in cm^-1.
                declared = expected_unit
            if _unit_token(declared) not in allowed:
                raise ValueError(
                    f"{path} has unsupported {name} units "
                    f"{declared!r}; expected {expected_unit}"
                )
            units[name] = declared
        unit_dataset = handle["kcoeff"]
        kcoeff_unit = _decode_attribute(unit_dataset.attrs.get("units", ""))
        if _unit_token(kcoeff_unit) != "cm^2/molecule":
            raise ValueError(
                f"{path} has unsupported or missing kcoeff units {kcoeff_unit!r}; "
                "expected cm^2/molecule"
            )
        units["kcoeff"] = kcoeff_unit

        edge_name = next((name for name in _SPECTRAL_EDGE_KEYS if name in handle), None)
        width_name = next(
            (name for name in _SPECTRAL_WIDTH_KEYS if name in handle), None
        )
        edges: NDArray[np.float64] | None = None
        widths: NDArray[np.float64] | None = None
        support_source = ""

        if edge_name is not None:
            dataset = handle[edge_name]
            edge_unit = _decode_attribute(dataset.attrs.get("units", "")) or "cm^-1"
            units[edge_name] = edge_unit
            if _unit_token(edge_unit) not in {"cm^-1", "cm-1", "1/cm"}:
                raise ValueError(
                    f"{path} has unsupported {edge_name} units {edge_unit!r}"
                )
            candidate = np.asarray(dataset, dtype=np.float64)
            if candidate.shape == (n_wavenumber + 1,) and np.all(
                np.isfinite(candidate)
            ):
                differences = np.diff(candidate)
                if np.all(differences > 0.0) or np.all(differences < 0.0):
                    support = np.minimum(candidate[:-1], candidate[1:])
                    support_upper = np.maximum(candidate[:-1], candidate[1:])
                    centers = np.asarray(handle["bin_centers"], dtype=np.float64)
                    tolerance = 2.0e-12 * np.maximum(1.0, np.abs(centers))
                    if np.all(centers >= support - tolerance) and np.all(
                        centers <= support_upper + tolerance
                    ):
                        edges = candidate
                        widths = np.abs(differences)
                        support_source = f"{edge_name}"
                    elif width_name is None:
                        raise ValueError(
                            f"{path} {edge_name} do not bracket the corresponding "
                            "bin_centers, and no exact width dataset is available"
                        )

        if width_name is not None:
            dataset = handle[width_name]
            width_unit = _decode_attribute(dataset.attrs.get("units", "")) or "cm^-1"
            units[width_name] = width_unit
            if _unit_token(width_unit) not in {"cm^-1", "cm-1", "1/cm"}:
                raise ValueError(
                    f"{path} has unsupported {width_name} units {width_unit!r}"
                )
            candidate_widths = np.asarray(dataset, dtype=np.float64)
            if (
                candidate_widths.shape != (n_wavenumber,)
                or np.any(~np.isfinite(candidate_widths))
                or np.any(candidate_widths <= 0.0)
            ):
                raise ValueError(
                    f"{path} {width_name} must contain one finite positive width "
                    "per bin"
                )
            if widths is not None and not np.array_equal(widths, candidate_widths):
                raise ValueError(
                    f"{path} bin_edges and {width_name} describe different widths"
                )
            widths = candidate_widths
            support_source = width_name

    if widths is None:
        raise ValueError(
            f"{path} has no usable exact spectral bin support; include a valid "
            "bin_edges dataset or one per-bin delta-wavenumber dataset"
        )
    widths = np.array(widths, dtype=np.float64, copy=True)
    widths.setflags(write=False)
    if edges is not None:
        edges = np.array(edges, dtype=np.float64, copy=True)
        edges.setflags(write=False)
    return edges, widths, support_source, units, raw_g_samples, raw_g_weights


@dataclass(frozen=True)
class SharedKTableBundle:
    """Exact common pRT axes, source tables, and provenance."""

    species: tuple[str, ...]
    tables: Mapping[str, CorrelatedKTable]
    source_paths: Mapping[str, str]
    source_sha256: Mapping[str, str]
    axis_sha256: Mapping[str, Mapping[str, str]]
    common_axes_sha256: str
    raw_g_weights: NDArray[np.float64]
    wavenumber_edges_cm_inverse: NDArray[np.float64] | None
    delta_wavenumber_cm_inverse: NDArray[np.float64]
    spectral_support_source: str
    source_units: Mapping[str, Mapping[str, str]]

    def __post_init__(self) -> None:
        species = tuple(self.species)
        tables = dict(self.tables)
        if not species or tuple(tables) != species:
            raise ValueError("table mapping order must match the species tuple")
        if any(tables[name].species != name for name in species):
            raise ValueError("each table species must match its mapping key")
        object.__setattr__(self, "species", species)
        object.__setattr__(self, "tables", MappingProxyType(tables))
        object.__setattr__(
            self, "source_paths", MappingProxyType(dict(self.source_paths))
        )
        object.__setattr__(
            self, "source_sha256", MappingProxyType(dict(self.source_sha256))
        )
        object.__setattr__(
            self,
            "axis_sha256",
            MappingProxyType(
                {
                    name: MappingProxyType(dict(self.axis_sha256[name]))
                    for name in species
                }
            ),
        )
        object.__setattr__(
            self,
            "source_units",
            MappingProxyType(
                {
                    name: MappingProxyType(dict(self.source_units[name]))
                    for name in species
                }
            ),
        )
        if self.wavenumber_edges_cm_inverse is not None:
            edges = np.array(
                self.wavenumber_edges_cm_inverse, dtype=np.float64, copy=True
            )
            edges.setflags(write=False)
            object.__setattr__(self, "wavenumber_edges_cm_inverse", edges)
        raw_weights = np.array(self.raw_g_weights, dtype=np.float64, copy=True)
        raw_weights.setflags(write=False)
        object.__setattr__(self, "raw_g_weights", raw_weights)
        widths = np.array(self.delta_wavenumber_cm_inverse, dtype=np.float64, copy=True)
        widths.setflags(write=False)
        object.__setattr__(self, "delta_wavenumber_cm_inverse", widths)

    @property
    def pressure_bar(self) -> NDArray[np.float64]:
        return self.tables[self.species[0]].pressure_bar

    @property
    def temperature_K(self) -> NDArray[np.float64]:
        return self.tables[self.species[0]].temperature_K

    @property
    def wavenumber_centers_cm_inverse(self) -> NDArray[np.float64]:
        return self.tables[self.species[0]].wavenumber_cm_inverse

    @property
    def wavenumber_cm_inverse(self) -> NDArray[np.float64]:
        """Compatibility name used by ``CorrelatedKTable``."""

        return self.wavenumber_centers_cm_inverse

    @property
    def g_samples(self) -> NDArray[np.float64]:
        return self.tables[self.species[0]].g_samples

    @property
    def g_weights(self) -> NDArray[np.float64]:
        return self.tables[self.species[0]].g_weights

    @property
    def kcoeff_unit(self) -> str:
        """Common unit declared by every source table."""

        return self.tables[self.species[0]].unit

    @property
    def unit(self) -> str:
        """Common k-coefficient unit."""

        return self.kcoeff_unit

    def provenance(self) -> dict[str, Any]:
        """Return a JSON-compatible record of the exact source lineage."""

        return {
            "species": list(self.species),
            "source_paths": dict(self.source_paths),
            "source_sha256": dict(self.source_sha256),
            "axis_sha256": {
                name: dict(self.axis_sha256[name]) for name in self.species
            },
            "common_axes_sha256": self.common_axes_sha256,
            "spectral_support_source": self.spectral_support_source,
            "source_units": {
                name: dict(self.source_units[name]) for name in self.species
            },
            "pressure_bar_sha256": _array_sha256(self.pressure_bar),
            "temperature_K_sha256": _array_sha256(self.temperature_K),
            "wavenumber_centers_cm_inverse_sha256": _array_sha256(
                self.wavenumber_centers_cm_inverse
            ),
            "g_samples_sha256": _array_sha256(self.g_samples),
            "g_weights_normalized_sha256": _array_sha256(self.g_weights),
            "g_weights_raw_sha256": _array_sha256(self.raw_g_weights),
            "delta_wavenumber_cm_inverse_sha256": _array_sha256(
                self.delta_wavenumber_cm_inverse
            ),
            "wavenumber_edges_cm_inverse_sha256": (
                None
                if self.wavenumber_edges_cm_inverse is None
                else _array_sha256(self.wavenumber_edges_cm_inverse)
            ),
        }


def load_shared_ktables(
    paths_by_species: Mapping[str, str | Path],
    *,
    species: tuple[str, ...] = MOLECULAR_SPECIES,
) -> SharedKTableBundle:
    """Load four pRT HDF tables and require exact shared axes and g ordinates.

    ``species`` defines the order used by the frozen Stage-9 gas-combination
    path. Each HDF source must carry exact bin edges or exact per-bin
    wavenumber widths. The loader never estimates widths from bin centres.
    """

    ordered_species = tuple(str(item) for item in species)
    if len(set(ordered_species)) != len(ordered_species) or not ordered_species:
        raise ValueError("species must be a non-empty ordered set")
    raw_paths = {
        str(name): Path(path).expanduser() for name, path in paths_by_species.items()
    }
    if len(raw_paths) != len(paths_by_species) or set(raw_paths) != set(
        ordered_species
    ):
        missing = tuple(name for name in ordered_species if name not in raw_paths)
        extra = tuple(name for name in raw_paths if name not in ordered_species)
        raise ValueError(
            "source mapping keys and species must match exactly "
            f"(missing={missing}, extra={extra}, mapping_order={tuple(raw_paths)})"
        )
    supplied = {name: raw_paths[name].resolve(strict=True) for name in ordered_species}

    tables: dict[str, CorrelatedKTable] = {}
    source_paths: dict[str, str] = {}
    file_hashes: dict[str, str] = {}
    axis_hashes: dict[str, dict[str, str]] = {}
    source_units: dict[str, dict[str, str]] = {}
    support_edges: NDArray[np.float64] | None = None
    support_widths: NDArray[np.float64] | None = None
    common_raw_g_weights: NDArray[np.float64] | None = None
    support_source = ""
    common_axes: dict[str, NDArray[np.float64]] | None = None

    for name in ordered_species:
        path = supplied[name]
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"source HDF file is missing or empty: {path}")
        table = CorrelatedKTable.from_petitradtrans_hdf(path, species=name)
        edges, widths, this_support_source, units, raw_g_samples, raw_g_weights = (
            _support_from_hdf(path, table.wavenumber_cm_inverse.size)
        )
        if not np.array_equal(raw_g_samples, table.g_samples):
            raise ValueError(f"{name} samples differ between HDF and table loader")
        normalized_raw_weights = raw_g_weights / np.sum(raw_g_weights, dtype=np.float64)
        if not np.array_equal(normalized_raw_weights, table.g_weights):
            raise ValueError(f"{name} weight normalization differs from table loader")
        axes = {
            "pressure_bar": np.asarray(table.pressure_bar, dtype=np.float64),
            "temperature_K": np.asarray(table.temperature_K, dtype=np.float64),
            "wavenumber_cm_inverse": np.asarray(
                table.wavenumber_cm_inverse, dtype=np.float64
            ),
            "g_samples": np.asarray(table.g_samples, dtype=np.float64),
            "g_weights_raw": np.asarray(raw_g_weights, dtype=np.float64),
            "g_weights_normalized": np.asarray(table.g_weights, dtype=np.float64),
            "delta_wavenumber_cm_inverse": np.asarray(widths, dtype=np.float64),
        }
        if edges is not None:
            axes["wavenumber_edges_cm_inverse"] = np.asarray(edges, dtype=np.float64)
        hashes = {axis: _array_sha256(values) for axis, values in axes.items()}

        if common_axes is None:
            common_axes = {
                axis: np.array(values, copy=True) for axis, values in axes.items()
            }
            support_edges = edges
            support_widths = widths
            common_raw_g_weights = raw_g_weights
            support_source = this_support_source
        else:
            expected_names = set(common_axes)
            if set(axes) != expected_names:
                raise ValueError(
                    f"{name} has different exact spectral-support metadata from "
                    f"{ordered_species[0]}"
                )
            for axis, reference in common_axes.items():
                if not np.array_equal(reference, axes[axis]):
                    raise ValueError(f"{name} {axis} differs from {ordered_species[0]}")
            if this_support_source != support_source:
                raise ValueError(
                    "pRT tables do not use the same spectral support field"
                )

        if tables and table.unit != tables[ordered_species[0]].unit:
            raise ValueError("pRT tables declare different k-coefficient units")
        tables[name] = table
        source_paths[name] = str(path)
        file_hashes[name] = _sha256_file(path)
        axis_hashes[name] = hashes
        source_units[name] = units

    assert common_axes is not None and support_widths is not None
    assert common_raw_g_weights is not None
    common_hash = _axis_collection_sha256(common_axes)
    return SharedKTableBundle(
        species=ordered_species,
        tables=tables,
        source_paths=source_paths,
        source_sha256=file_hashes,
        axis_sha256=axis_hashes,
        common_axes_sha256=common_hash,
        raw_g_weights=common_raw_g_weights,
        wavenumber_edges_cm_inverse=support_edges,
        delta_wavenumber_cm_inverse=support_widths,
        spectral_support_source=support_source,
        source_units=source_units,
    )


def make_robert_native_forward(
    common: Mapping[str, Any],
    scenario_name: str,
    bundle: SharedKTableBundle,
    *,
    cia_tables: Mapping[str, Any] | None = None,
) -> Any:
    """Build the frozen ROBERT native adapter with the supplied opacity tables.

    The frozen adapter module must already be importable, normally after the
    caller has run its ``load_frozen_support`` guard. The common H2O table sets
    the line-lookup hull; this method does not extend that hull or extrapolate
    opacity coefficients.
    """

    try:
        import emission_intercomparison_v2_stage_9_native as frozen
    except ImportError as exc:
        raise RuntimeError(
            "the frozen Stage-9 adapter is not on sys.path; load frozen support first"
        ) from exc

    if tuple(bundle.species) != tuple(frozen.MOLECULAR_SPECIES):
        raise ValueError(
            "shared tables must follow the frozen Stage-9 species order "
            f"{tuple(frozen.MOLECULAR_SPECIES)}"
        )

    class SharedRobertNativeForward(frozen.RobertNativeForward):
        """Stage-9 native transfer with shared line and optional CIA tables."""

        def __init__(self) -> None:
            frozen.NativeForward.__init__(self, common, scenario_name)
            from robert_exoplanets import (
                PreparedCorrelatedKOpacity,
                SpectralGrid,
            )

            self.tables = dict(bundle.tables)
            self.cia_tables = dict(cia_tables or {})
            self.shared_table_bundle = bundle
            self.shared_table_provenance = bundle.provenance()
            first = self.tables["H2O"]
            full_wavelength = np.asarray(first.wavelength_micron, dtype=float)
            mask = (full_wavelength >= 0.3) & (full_wavelength <= 12.1)
            self.wavelength = np.sort(full_wavelength[mask])
            if self.wavelength.size == 0:
                raise ValueError("shared H2O table does not cover the Stage-9 hull")
            self.shared_wavelength_hull_micron = (
                float(full_wavelength.min()),
                float(full_wavelength.max()),
            )
            spectral_grid = SpectralGrid.from_array(
                self.wavelength, unit="micron", role="opacity"
            )
            self.providers = {
                name: CorrelatedKOpacityProvider(
                    {name: table},
                    name=f"shared-pRT-{name}",
                    interpolation="log_pressure_temperature_log_k_clip",
                )
                for name, table in self.tables.items()
            }
            self.prepared_species = {
                name: provider.prepare(spectral_grid, self.pressure, species=(name,))
                for name, provider in self.providers.items()
            }
            self.prepared = PreparedCorrelatedKOpacity(
                provider_name="shared-pRT-HDF-four-species",
                spectral_grid=spectral_grid,
                pressure_grid=self.pressure,
                species=bundle.species,
                g_samples=first.g_samples,
                g_weights=first.g_weights,
                cache_key=f"shared-pRT-HDF-{bundle.common_axes_sha256[:16]}",
                metadata={
                    "gas_combination": "random_overlap",
                    "line_source_sha256": bundle.common_axes_sha256,
                    "cia": "shared" if self.cia_tables else "disabled",
                },
            )
            self.g_weights = np.asarray(first.g_weights, dtype=float)

        def native_flux(
            self, values: Mapping[str, float]
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            from robert_exoplanets import (
                AtmosphereState,
                EvaluatedCorrelatedKOpacity,
                assemble_gas_optical_depth,
                cia_optical_depth,
                gauss_legendre_disk_geometry,
                planck_radiance_wavelength,
                solve_emission,
            )
            from robert_exoplanets.rt import solve_thermal_sh4_spectrum

            state = frozen.atmospheric_state(self.common, self.scenario.name, values)
            composition = {
                name: np.full(self.pressure.n_layers, state.gas_vmr[index])
                for index, name in enumerate(state.gas_names)
            }
            atmosphere = AtmosphereState(
                pressure_grid=self.pressure,
                temperature=state.temperature_cells_k,
                temperature_edges=state.temperature_edges_k,
                composition=composition,
                mean_molecular_weight=np.full(
                    self.pressure.n_layers, state.mean_molecular_weight_u
                ),
            )
            evaluated = np.empty(
                (
                    len(bundle.species),
                    self.pressure.n_layers,
                    self.wavelength.size,
                    self.g_weights.size,
                ),
                dtype=float,
            )
            for index, name in enumerate(bundle.species):
                evaluated[index] = (
                    self.providers[name]
                    .evaluate(atmosphere, self.prepared_species[name])
                    .kcoeff[0]
                )
            opacity = EvaluatedCorrelatedKOpacity(
                prepared=self.prepared,
                kcoeff=evaluated,
                unit=self.tables[bundle.species[0]].unit,
                metadata={
                    "source": "shared pRT HDF",
                    "common_axes_sha256": bundle.common_axes_sha256,
                    "cia": "shared" if self.cia_tables else "disabled",
                },
            )
            gas = assemble_gas_optical_depth(
                atmosphere,
                opacity,
                gravity_m_s2=float(
                    self.common["derived_quantities"]["surface_gravity_m_s2"]
                ),
                gas_combination="random_overlap",
                retain_species_tau=False,
            )
            continuum = [
                cia_optical_depth(
                    gas,
                    table,
                    coefficient_interpolation="log",
                    temperature_extrapolation="clip",
                    spectral_extrapolation="zero",
                )
                for table in self.cia_tables.values()
            ]
            if not self.scenario.cloudy:
                result = solve_emission(
                    gas,
                    geometry=gauss_legendre_disk_geometry(n_mu=8),
                    bottom_boundary="blackbody",
                    additional_optical_depths=continuum,
                    multiple_scattering_backend="none",
                )
                return self.wavelength, np.pi * np.asarray(result.radiance.values)

            cloud = frozen.power_law_cloud_tau(
                self.pressure.edges,
                self.wavelength,
                optical_depth_at_reference=state.cloud_tau_5um,
                cloud_top_pressure_bar=state.cloud_top_pressure_bar,
                extinction_slope=0.0,
            )[..., None]
            extinction = np.asarray(gas.total_tau, dtype=float) + cloud
            for component in continuum:
                extinction += component.tau[..., None]
            omega = np.divide(
                cloud * state.cloud_single_scattering_albedo,
                extinction,
                out=np.zeros_like(extinction),
                where=extinction > 0.0,
            )
            levels = np.stack(
                [
                    planck_radiance_wavelength(self.wavelength, temperature)
                    for temperature in state.temperature_edges_k
                ]
            )
            geometry = gauss_legendre_disk_geometry(n_mu=8)
            result = solve_thermal_sh4_spectrum(
                extinction,
                omega,
                np.zeros_like(extinction),
                levels,
                geometry.emission_angle_cosines,
                geometry.emission_angle_weights,
                self.g_weights,
                bottom_planck_radiance=levels[-1],
                delta_m=False,
                backend="numba",
                boundary_backend="numba",
            )
            return self.wavelength, np.pi * np.asarray(result.radiance)

    return SharedRobertNativeForward()


def synthetic_loader_check() -> dict[str, Any]:
    """Create tiny pRT-style HDF files and verify loading and grid rejection."""

    import tempfile

    import h5py

    from robert_exoplanets.core import RobertCoverageError, RobertValidationError

    pressure = np.array([1.0e-4, 1.0], dtype=np.float64)
    temperature = np.array([500.0, 2500.0], dtype=np.float64)
    centers = np.array([100.0, 200.0, 300.0], dtype=np.float64)
    edges = np.array([50.0, 150.0, 250.0, 350.0], dtype=np.float64)
    samples = np.array([0.25, 0.75], dtype=np.float64)
    weights = np.array([0.5, 0.5], dtype=np.float64)
    kcoeff = np.full((2, 2, 3, 2), 1.0e-25, dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="robert-shared-hdf-") as directory:
        root = Path(directory)
        paths: dict[str, Path] = {}
        for species in MOLECULAR_SPECIES:
            path = root / f"{species}.h5"
            with h5py.File(path, "w") as handle:
                handle.create_dataset("mol_name", data=np.bytes_(species))
                for name, values, units in (
                    ("p", pressure, "bar"),
                    ("t", temperature, ""),
                    ("bin_centers", centers, ""),
                    ("bin_edges", edges, ""),
                    ("samples", samples, ""),
                    ("weights", weights, ""),
                    ("kcoeff", kcoeff, "cm^2/molecule"),
                ):
                    dataset = handle.create_dataset(name, data=values)
                    if units:
                        dataset.attrs["units"] = units
            paths[species] = path

        bundle = load_shared_ktables(paths)
        if bundle.species != MOLECULAR_SPECIES:
            raise AssertionError("loader changed the requested species order")
        if bundle.wavenumber_edges_cm_inverse is None:
            raise AssertionError("loader did not retain the exact bin edges")
        if len(set(bundle.source_sha256.values())) != len(MOLECULAR_SPECIES):
            raise AssertionError("synthetic source files should have distinct hashes")

        bad_path = root / "CO_bad.h5"
        with h5py.File(bad_path, "w") as handle:
            handle.create_dataset("mol_name", data=np.bytes_("CO"))
            for name, values, units in (
                ("p", pressure, "bar"),
                ("t", temperature, ""),
                ("bin_centers", centers, ""),
                ("bin_edges", edges, ""),
                ("samples", np.array([0.2, 0.8]), ""),
                ("weights", weights, ""),
                ("kcoeff", kcoeff, "cm^2/molecule"),
            ):
                dataset = handle.create_dataset(name, data=values)
                if units:
                    dataset.attrs["units"] = units
        mismatch_paths = dict(paths)
        mismatch_paths["CO"] = bad_path
        try:
            load_shared_ktables(mismatch_paths)
        except (ValueError, RobertCoverageError, RobertValidationError) as exc:
            mismatch_rejected = "g_samples" in str(exc) or "g grid" in str(exc)
            if not mismatch_rejected:
                raise
        else:
            raise AssertionError("loader accepted a mismatched g ordinate grid")

        scaled_weight_path = root / "CO_scaled_weights.h5"
        scaled_weights = weights * (1.0 + 2.0e-7)
        with h5py.File(scaled_weight_path, "w") as handle:
            handle.create_dataset("mol_name", data=np.bytes_("CO"))
            for name, values, units in (
                ("p", pressure, "bar"),
                ("t", temperature, ""),
                ("bin_centers", centers, ""),
                ("bin_edges", edges, ""),
                ("samples", samples, ""),
                ("weights", scaled_weights, ""),
                ("kcoeff", kcoeff, "cm^2/molecule"),
            ):
                dataset = handle.create_dataset(name, data=values)
                if units:
                    dataset.attrs["units"] = units
        scaled_paths = dict(paths)
        scaled_paths["CO"] = scaled_weight_path
        try:
            load_shared_ktables(scaled_paths)
        except (ValueError, RobertCoverageError, RobertValidationError) as exc:
            raw_weight_mismatch_rejected = "g_weights_raw" in str(exc)
            if not raw_weight_mismatch_rejected:
                raise
        else:
            raise AssertionError(
                "loader accepted a source raw g-weight vector that only matches "
                "after normalization"
            )

        return {
            "status": "passed",
            "species": list(bundle.species),
            "common_axes_sha256": bundle.common_axes_sha256,
            "source_sha256": dict(bundle.source_sha256),
            "g_samples": bundle.g_samples.tolist(),
            "g_weights": bundle.g_weights.tolist(),
            "bin_widths_cm_inverse": bundle.delta_wavenumber_cm_inverse.tolist(),
            "mismatched_g_grid_rejected": mismatch_rejected,
            "raw_weight_mismatch_rejected": raw_weight_mismatch_rejected,
        }


if __name__ == "__main__":
    print(json.dumps(synthetic_loader_check(), indent=2, sort_keys=True))
