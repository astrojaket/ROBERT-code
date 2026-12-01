#!/usr/bin/env python3
"""Compare frozen Version-2 Stage 2–3 PICASO cases with shared ExoMol tables.

The frozen contract builders and spectral diagnostics define the cases. The
shared PICASO route uses the canonical pRT-derived molecular line tables.
Stage 2 has no CIA; Stage 3 uses checksum-verified shared H2-H2/H2-He tables
where the frozen PICASO public exclusion API can represent the requested
case. The H2-He-only case remains unsupported, as in the frozen native
PICASO worker. Shared mode omits H2 molecular line opacity, which the frozen
native worker preloads; the report records this opacity-set difference.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import math
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
COMMON_RELATIVE = Path("docs/data/emission_intercomparison/version_2/common_contract.json")
STAGES = (2, 3)
RESOLUTIONS = (40, 80, 160)
MOLECULAR_SPECIES = ("H2O", "CO", "CO2", "CH4")
STAGE2_ZERO_DEPTH_REASON = "picaso_sh4_zero_layer_optical_depth"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen benchmark module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _accurate_frozen_float_sum(stage2_module: Any):
    """Avoid Python 3.11/3.12 one-ulp drift in frozen VMR-sum checks."""

    namespace = stage2_module.Version2CommonContract.__post_init__.__globals__
    missing = object()
    previous = namespace.get("sum", missing)
    namespace["sum"] = math.fsum
    try:
        yield
    finally:
        if previous is missing:
            namespace.pop("sum", None)
        else:
            namespace["sum"] = previous


def _load_context(frozen_source: Path, common_path: Path | None) -> dict[str, Any]:
    frozen_source = frozen_source.resolve(strict=True)
    examples = frozen_source / "examples"
    scripts_dir = REPOSITORY / "scripts/benchmarks"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from run_stage9_replay import load_frozen_support

    load_frozen_support(frozen_source)

    stage2 = _load_module(
        "matched_stage2_contracts",
        examples / "benchmark_emission_intercomparison_v2_stage_2.py",
    )
    stage3 = _load_module(
        "matched_stage3_contracts",
        examples / "benchmark_emission_intercomparison_v2_stage_3.py",
    )
    stage2_worker = _load_module(
        "matched_stage2_picaso_worker",
        examples / "run_emission_intercomparison_v2_stage_2_external.py",
    )
    stage3_worker = _load_module(
        "matched_stage3_picaso_worker",
        examples / "run_emission_intercomparison_v2_stage_3_external.py",
    )
    selected_common = common_path or frozen_source / COMMON_RELATIVE
    with _accurate_frozen_float_sum(stage2):
        common = stage2.load_version_2_common_contract(selected_common.resolve(strict=True))
    if stage2.COMMON_CONTRACT != stage3.COMMON_CONTRACT:
        raise ValueError("Stage 2 and Stage 3 point to different frozen common contracts")
    return {
        "frozen_source": frozen_source,
        "common_path": selected_common.resolve(strict=True),
        "frozen_contract_source_sha256": {
            relative: _sha256(frozen_source / relative)
            for relative in (
                "examples/benchmark_emission_intercomparison_v2_stage_2.py",
                "examples/run_emission_intercomparison_v2_stage_2_external.py",
                "examples/benchmark_emission_intercomparison_v2_stage_3.py",
                "examples/run_emission_intercomparison_v2_stage_3_external.py",
            )
        },
        "common": common,
        "stage2": stage2,
        "stage3": stage3,
        "stage2_worker": stage2_worker,
        "stage3_worker": stage3_worker,
    }


def _build_contracts(
    context: dict[str, Any],
    stages: tuple[int, ...] = STAGES,
    resolutions: tuple[int, ...] = RESOLUTIONS,
) -> dict[int, dict[int, dict[str, np.ndarray]]]:
    stage2 = context["stage2"]
    stage3 = context["stage3"]
    stage3_worker = context["stage3_worker"]
    common = context["common"]
    contracts: dict[int, dict[int, dict[str, np.ndarray]]] = {
        stage: {} for stage in stages
    }
    with _accurate_frozen_float_sum(stage2):
        for n_cells in resolutions:
            if 2 in contracts:
                contracts[2][n_cells] = stage2.build_stage_2_contract(
                    common, n_cells, include_abundance_check=True
                )
                _validate_stage2_contract(contracts[2][n_cells], n_cells)
            if 3 in contracts:
                contracts[3][n_cells] = stage3.build_stage_3_contract(common, n_cells)
                stage3_worker._validate_contract(contracts[3][n_cells])
    return contracts


def _validate_stage2_contract(contract: dict[str, np.ndarray], n_cells: int) -> None:
    cases = int(contract["case_id"].size)
    expected_count = 14 if n_cells == 80 else 12
    if cases != expected_count:
        raise ValueError(f"Stage 2 {n_cells}-cell contract has {cases} cases, expected {expected_count}")
    if contract["gas_vmr"].shape != (cases, 6):
        raise ValueError("Stage 2 gas composition must have six entries per case")
    if not np.allclose(np.sum(contract["gas_vmr"], axis=1), 1.0, rtol=0.0, atol=5.0e-16):
        raise ValueError("Stage 2 case compositions do not sum to one")
    if contract["temperature_edges_k"].shape != (cases, n_cells + 1):
        raise ValueError("Stage 2 temperature-edge shape differs from the frozen contract")
    if contract["temperature_cells_k"].shape != (cases, n_cells):
        raise ValueError("Stage 2 temperature-cell shape differs from the frozen contract")


def _load_shared_inputs(
    paths_json: Path,
    common_cia_root: Path | None,
) -> tuple[Any, dict[str, Any] | None, dict[str, Any]]:
    benchmark_dir = REPOSITORY / "examples/benchmarks"
    scripts_dir = REPOSITORY / "scripts/benchmarks"
    for entry in (str(benchmark_dir), str(scripts_dir)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from run_shared_ktable_emission import CANONICAL_SHA256
    from shared_ktables import load_shared_ktables

    raw_mapping = json.loads(paths_json.read_text())
    paths = {str(name): Path(path).expanduser().resolve(strict=True) for name, path in raw_mapping.items()}
    bundle = load_shared_ktables(paths)
    if tuple(bundle.species) != MOLECULAR_SPECIES:
        raise ValueError("shared source must contain the four frozen Stage 2–3 line gases")
    if dict(bundle.source_sha256) != CANONICAL_SHA256:
        raise ValueError("shared HDF files do not match the canonical October source hashes")

    cia: dict[str, Any] | None = None
    if common_cia_root is not None:
        from shared_cia import load_common_cia

        cia = load_common_cia(common_cia_root)
    manifest = {
        "line_species": list(bundle.species),
        "line_source_paths": dict(bundle.source_paths),
        "line_source_sha256": dict(bundle.source_sha256),
        "line_common_axes_sha256": bundle.common_axes_sha256,
        "line_axis_sha256": {name: dict(value) for name, value in bundle.axis_sha256.items()},
        "line_source_units": {name: dict(value) for name, value in bundle.source_units.items()},
        "line_spectral_support_source": bundle.spectral_support_source,
        "cia_source": None if cia is None else cia["identifiers"],
    }
    return bundle, cia, manifest


def _picaso_imports() -> tuple[Any, Any, Any, Any]:
    import astropy.units as u
    import pandas as pd
    from picaso import justdoit as jdi
    from picaso_shared_ktables import _install_line_mixer

    return u, pd, jdi, _install_line_mixer


def _make_opacity(
    database: Path,
    species: tuple[str, ...],
    *,
    expected_axes: Any,
    comparison_band_edges_micron: np.ndarray | None = None,
) -> Any:
    _, _, jdi, install_mixer = _picaso_imports()
    opacity = jdi.opannection(
        method="resortrebin",
        ck_db=str(database),
        preload_gases=list(species),
        verbose=False,
    )
    if set(str(name) for name in opacity.molecules) != set(species):
        raise ValueError(
            "PICASO loaded a different line-gas set: "
            f"{tuple(opacity.molecules)!r} != {species!r}"
        )
    for attribute, expected in (
        ("pressures", expected_axes.pressure_bar),
        ("temps", expected_axes.temperature_K),
        ("wno", expected_axes.wavenumber_centers_cm_inverse),
        ("delta_wno", expected_axes.delta_wavenumber_cm_inverse),
        ("gauss_pts", expected_axes.g_samples),
        ("gauss_wts", expected_axes.g_weights),
    ):
        if not np.array_equal(np.asarray(getattr(opacity, attribute)), expected):
            raise ValueError(f"PICASO changed the shared {attribute} axis")
    if comparison_band_edges_micron is not None:
        _restrict_opacity_to_comparison_band(opacity, comparison_band_edges_micron)
    install_mixer(opacity, species)
    return opacity


def _raw_spectral_band_mask(
    wavenumber_cm_inverse: np.ndarray,
    delta_wavenumber_cm_inverse: np.ndarray,
    comparison_band_edges_micron: np.ndarray,
) -> np.ndarray:
    wno = np.asarray(wavenumber_cm_inverse, dtype=float)
    widths = np.abs(np.asarray(delta_wavenumber_cm_inverse, dtype=float))
    edges = np.asarray(comparison_band_edges_micron, dtype=float)
    if (
        wno.ndim != 1
        or widths.shape != wno.shape
        or edges.ndim != 1
        or edges.size < 2
        or np.any(~np.isfinite(wno))
        or np.any(~np.isfinite(widths))
        or np.any(widths <= 0.0)
        or np.any(~np.isfinite(edges))
        or np.any(edges <= 0.0)
        or np.any(np.diff(edges) <= 0.0)
    ):
        raise ValueError("PICASO spectral bins or comparison-band edges are invalid")
    band_lower_wno = 1.0e4 / float(edges[-1])
    band_upper_wno = 1.0e4 / float(edges[0])
    bin_lower_wno = wno - 0.5 * widths
    bin_upper_wno = wno + 0.5 * widths
    mask = (bin_upper_wno > band_lower_wno) & (bin_lower_wno < band_upper_wno)
    if not np.any(mask):
        raise ValueError("PICASO raw opacity grid has no bins in the comparison band")
    return mask


def _restrict_opacity_to_comparison_band(
    opacity: Any, comparison_band_edges_micron: np.ndarray
) -> dict[str, Any]:
    """Slice a loaded in-memory opacity object to exact overlapping raw bins."""

    original_wno = np.asarray(opacity.wno, dtype=float)
    original_widths = np.asarray(opacity.delta_wno, dtype=float)
    mask = _raw_spectral_band_mask(
        original_wno, original_widths, comparison_band_edges_micron
    )
    if np.all(mask):
        return {
            "raw_bin_count_before": int(mask.size),
            "raw_bin_count_used": int(mask.size),
            "raw_bin_selection": "all loaded bins overlap the comparison band",
        }
    for name in ("wno", "delta_wno"):
        setattr(opacity, name, np.asarray(getattr(opacity, name))[mask])
    if hasattr(opacity, "wave"):
        wave = np.asarray(opacity.wave)
        if wave.shape == mask.shape:
            opacity.wave = wave[mask]
    for name in ("kappas",):
        tables = getattr(opacity, name, None)
        if isinstance(tables, dict):
            for species, values in tables.items():
                table = np.asarray(values)
                if table.ndim < 2 or table.shape[-2] != mask.size:
                    raise ValueError(
                        f"PICASO {species} table does not match its full spectral axis"
                    )
                tables[species] = table[..., mask, :]
    rayleigh = getattr(opacity, "rayleigh_opa", None)
    if isinstance(rayleigh, dict):
        for species, values in tuple(rayleigh.items()):
            array = np.asarray(values)
            if array.ndim > 0 and array.shape[-1] == mask.size:
                rayleigh[species] = array[..., mask]
    opacity.nwno = int(np.count_nonzero(mask))
    return {
        "raw_bin_count_before": int(mask.size),
        "raw_bin_count_used": int(np.count_nonzero(mask)),
        "raw_bin_selection": "exact raw bins whose wavenumber edges overlap the frozen R100 comparison band",
    }


class _ZeroLayerOpticalDepthDetected(Exception):
    def __init__(self, details: dict[str, Any]) -> None:
        super().__init__(STAGE2_ZERO_DEPTH_REASON)
        self.details = details


class _Stage2ZeroLayerDepthGuard:
    """Stop only PICASO SH4 calls with exact-zero optical depth in-band."""

    def __init__(
        self, justdoit: Any, comparison_band_edges_micron: np.ndarray
    ) -> None:
        self.justdoit = justdoit
        self.comparison_band_edges_micron = np.asarray(
            comparison_band_edges_micron, dtype=float
        )
        self.opacity: Any | None = None
        self.active_case: int | None = None
        self.records: dict[int, dict[str, Any]] = {}
        self._original_thermal: Any = None

    def __enter__(self) -> _Stage2ZeroLayerDepthGuard:
        self._original_thermal = self.justdoit.get_thermal_SH

        def guarded_thermal(*args: Any, **kwargs: Any) -> Any:
            stream = args[18] if len(args) > 18 else kwargs.get("stream")
            if self.active_case is not None and stream == 4:
                if self.opacity is None:
                    raise RuntimeError("Stage 2 SH4 guard has no loaded opacity axes")
                wno = np.asarray(args[1] if len(args) > 1 else kwargs["wno"], dtype=float)
                dtau = np.asarray(args[6] if len(args) > 6 else kwargs["dtau"], dtype=float)
                if not np.array_equal(wno, np.asarray(self.opacity.wno, dtype=float)):
                    raise RuntimeError("Stage 2 SH4 wavenumber axis changed after band slicing")
                if dtau.ndim != 2 or dtau.shape[1] != wno.size:
                    raise RuntimeError("Stage 2 SH4 layer optical depth has an unexpected shape")
                band_mask = _raw_spectral_band_mask(
                    wno,
                    np.asarray(self.opacity.delta_wno, dtype=float),
                    self.comparison_band_edges_micron,
                )
                zero_mask = dtau[:, band_mask] == 0.0
                if np.any(zero_mask):
                    raw_indices = np.flatnonzero(band_mask)
                    local_bins = np.flatnonzero(np.any(zero_mask, axis=0))
                    raw_bins = raw_indices[local_bins]
                    details = {
                        "unsupported_reason": STAGE2_ZERO_DEPTH_REASON,
                        "comparison_band_bounds_micron": [
                            float(self.comparison_band_edges_micron[0]),
                            float(self.comparison_band_edges_micron[-1]),
                        ],
                        "zero_layer_optical_depth_cell_count_per_sh_call": int(np.count_nonzero(zero_mask)),
                        "affected_layer_indices": np.flatnonzero(np.any(zero_mask, axis=1)).astype(int).tolist(),
                        "affected_sliced_spectral_indices": raw_bins.astype(int).tolist(),
                        "affected_wavelength_centers_micron": (1.0e4 / wno[raw_bins]).astype(float).tolist(),
                    }
                    self.records[self.active_case] = details
                    raise _ZeroLayerOpticalDepthDetected(details)
            return self._original_thermal(*args, **kwargs)

        self.justdoit.get_thermal_SH = guarded_thermal
        return self

    @contextmanager
    def case(self, case_index: int):
        previous = self.active_case
        self.active_case = int(case_index)
        try:
            yield
        finally:
            self.active_case = previous

    def set_opacity(self, opacity: Any) -> None:
        self.opacity = opacity

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.justdoit.get_thermal_SH = self._original_thermal

    def serializable_records(self, case_count: int) -> tuple[list[str | None], list[dict[str, Any] | None]]:
        reasons: list[str | None] = [None] * case_count
        details: list[dict[str, Any] | None] = [None] * case_count
        for case_index, record in self.records.items():
            reasons[case_index] = STAGE2_ZERO_DEPTH_REASON
            details[case_index] = dict(record)
        return reasons, details


def _picaso_case_setup(
    contract: dict[str, np.ndarray],
    case_index: int,
    *,
    gas_names: list[str],
    exclude_mol: Any,
    stage3: bool,
) -> Any:
    u, pd, jdi, _ = _picaso_imports()
    profile: dict[str, Any] = {
        "pressure": contract["pressure_edges_bar"],
        "temperature": contract["temperature_edges_k"][case_index],
    }
    for gas_index, gas_name in enumerate(gas_names):
        value = float(contract["gas_vmr"][case_index, gas_index])
        if value > 0.0:
            profile[gas_name] = np.full(contract["pressure_edges_bar"].size, value)
    case = jdi.inputs(calculation="browndwarf")
    case.gravity(gravity=float(contract["gravity_m_s2"]), gravity_unit=u.m / u.s**2)
    case.atmosphere(df=pd.DataFrame(profile), exclude_mol=exclude_mol, verbose=False)
    case.approx(
        rt_method="SH",
        stream=4,
        delta_eddington=False,
        raman="none",
        w_single_rayleigh="off",
        w_multi_rayleigh="off",
        psingle_rayleigh="off",
    )
    return case


def _run_shared_stage2(
    contract: dict[str, np.ndarray],
    database: Path,
    bundle: Any,
    worker: Any,
    comparison_band_edges_micron: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run each isolated absorber with a singleton shared-table mixer."""

    from picaso41_public_api import picaso41_exclude_mol

    gas_names = [str(value) for value in contract["gas_name"]]
    case_species = [str(value) for value in contract["species_name"]]
    case_count = len(case_species)
    output_flux: list[np.ndarray | None] = [None] * case_count
    formal_flux: list[np.ndarray | None] = [None] * case_count
    native_tau: list[np.ndarray | None] = [None] * case_count
    contribution: list[np.ndarray | None] = [None] * case_count
    timings = np.zeros(case_count)
    finite = np.zeros(case_count, dtype=bool)
    wavelength = np.empty(0)
    weights: np.ndarray | None = None
    exclude_mol = picaso41_exclude_mol(continuum=gas_names, rayleigh=gas_names)
    _, _, jdi, _ = _picaso_imports()
    zero_guard = _Stage2ZeroLayerDepthGuard(jdi, comparison_band_edges_micron)

    with zero_guard:
        for species in MOLECULAR_SPECIES:
            selected = [index for index, value in enumerate(case_species) if value == species]
            if not selected:
                continue
            opacity = _make_opacity(
                database,
                (species,),
                expected_axes=bundle,
                comparison_band_edges_micron=comparison_band_edges_micron,
            )
            zero_guard.set_opacity(opacity)
            native_wavelength = 1.0e4 / np.asarray(opacity.wno, dtype=float)
            order = np.argsort(native_wavelength)
            wavelength = native_wavelength[order]
            for case_index in selected:
                case = _picaso_case_setup(
                    contract,
                    case_index,
                    gas_names=gas_names,
                    exclude_mol=exclude_mol,
                    stage3=False,
                )
                started = perf_counter()
                try:
                    with zero_guard.case(case_index):
                        result = case.spectrum(opacity, calculation="thermal", full_output=True)
                except _ZeroLayerOpticalDepthDetected:
                    timings[case_index] = perf_counter() - started
                    nwave = np.asarray(opacity.wno).size
                    nlayer = int(contract["pressure_centers_bar"].size)
                    ngauss = np.asarray(opacity.gauss_wts).size
                    output_flux[case_index] = np.full(nwave, np.nan)
                    formal_flux[case_index] = np.full(nwave, np.nan)
                    native_tau[case_index] = np.full((nlayer, nwave, ngauss), np.nan)
                    contribution[case_index] = np.full((nlayer, nwave), np.nan)
                    finite[case_index] = False
                else:
                    timings[case_index] = perf_counter() - started
                    native_wavelength = 1.0e4 / np.asarray(result["wavenumber"], dtype=float)
                    order = np.argsort(native_wavelength)
                    wavelength = native_wavelength[order]
                    native_flux = np.asarray(result["thermal"], dtype=float)[order] * 0.1
                    full = result["full_output"]
                    gas_tau = np.asarray(full["taugas"], dtype=float)[:, order]
                    output_flux[case_index] = native_flux
                    native_tau[case_index] = gas_tau
                    finite[case_index] = bool(np.all(np.isfinite(native_flux)))
                    formal = worker._formal_contribution(
                        wavelength,
                        contract["temperature_edges_k"][case_index],
                        gas_tau,
                        np.asarray(opacity.gauss_wts, dtype=float),
                        contract["emission_mu"],
                        contract["disk_weights"],
                        normalize=False,
                    )
                    formal_flux[case_index] = np.pi * np.sum(formal, axis=0)
                    contribution[case_index] = worker._normalize(formal)
                current_weights = np.asarray(opacity.gauss_wts, dtype=float)
                if weights is not None and not np.array_equal(weights, current_weights):
                    raise ValueError("PICASO changed g weights between singleton species")
                weights = current_weights

    if any(value is None for group in (output_flux, formal_flux, native_tau, contribution) for value in group):
        raise RuntimeError("Stage 2 shared run omitted a frozen contract case")
    reasons, details = zero_guard.serializable_records(case_count)
    return {
        "wavelength_micron": wavelength,
        "flux_w_m2_m": np.asarray(output_flux, dtype=float),
        "native_spectrum_finite_case_mask": finite,
        "absorbing_formal_reference_flux_w_m2_m": np.asarray(formal_flux, dtype=float),
        "native_gas_tau": np.asarray(native_tau, dtype=np.float32),
        "absorbing_formal_reference_normalized_vertical_diagnostic": np.asarray(
            contribution, dtype=np.float32
        ),
        "runtime_s": timings,
        "g_weights": np.asarray(weights, dtype=float),
        "unsupported_reason_by_case": reasons,
        "unsupported_details_by_case": details,
    }


def _install_subset_cia_hook(opacity: Any) -> None:
    """Let the frozen shared CIA coefficients serve PICASO's requested subset."""

    original = opacity.get_continuum

    def get_selected(self: Any, atmosphere: Any) -> None:
        requested = {"".join(str(part) for part in pair) for pair in atmosphere.continuum_molecules}
        if not requested:
            self.continuum_opa = {}
            return
        allowed = {"H2H2", "H2He"}
        if not requested <= allowed:
            raise ValueError(f"unexpected PICASO CIA request: {sorted(requested)}")
        proxy = SimpleNamespace(
            layer=atmosphere.layer,
            c=atmosphere.c,
            continuum_molecules=[["H2", "H2"], ["H2", "He"]],
        )
        original(proxy)
        self.continuum_opa = {
            name: values
            for name, values in self.continuum_opa.items()
            if name in requested
        }

    opacity.get_continuum = MethodType(get_selected, opacity)


def _run_shared_stage3(
    contract: dict[str, np.ndarray],
    database: Path,
    bundle: Any,
    worker: Any,
    cia_tables: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Run the Stage-3 CIA factorial with exact shared lines and CIA inputs."""

    from shared_cia import install_picaso_cia

    species = tuple(str(value) for value in contract["molecular_species_name"])
    gas_names = [str(value) for value in contract["gas_name"]]
    opacity = _make_opacity(database, species, expected_axes=bundle)
    opacity.avail_continuum = []
    opacity.rayleigh_molecules = []
    opacity.rayleigh_opa = {}
    install_picaso_cia(SimpleNamespace(opacity=opacity), cia_tables)
    _install_subset_cia_hook(opacity)

    output_flux: list[np.ndarray] = []
    output_formal_flux: list[np.ndarray] = []
    output_tau: list[np.ndarray] = []
    output_contribution: list[np.ndarray] = []
    supported: list[bool] = []
    requested_pairs: list[str] = []
    timings: list[float] = []
    wavelength = np.empty(0)
    gauss_weights = np.asarray(opacity.gauss_wts, dtype=float)
    n_cells = int(contract["pressure_centers_bar"].size)

    for case_index in range(contract["case_id"].size):
        pairs = worker._requested_cia_pairs(contract, case_index)
        requested_pairs.append(json.dumps(list(pairs)))
        exclude_mol = worker.picaso41_cia_exclude_mol(
            include_h2_h2=bool(contract["include_h2_h2_cia"][case_index]),
            include_h2_he=bool(contract["include_h2_he_cia"][case_index]),
            continuum=species,
            rayleigh=gas_names,
        )
        case_supported = exclude_mol is not None
        supported.append(case_supported)
        if not case_supported:
            output_flux.append(np.full(wavelength.size or np.asarray(opacity.wno).size, np.nan))
            output_formal_flux.append(np.full(wavelength.size or np.asarray(opacity.wno).size, np.nan))
            output_tau.append(np.full((n_cells, wavelength.size or np.asarray(opacity.wno).size, gauss_weights.size), np.nan))
            output_contribution.append(np.full((n_cells, wavelength.size or np.asarray(opacity.wno).size), np.nan))
            timings.append(0.0)
            continue

        case = _picaso_case_setup(
            contract,
            case_index,
            gas_names=gas_names,
            exclude_mol=exclude_mol,
            stage3=True,
        )
        started = perf_counter()
        result = case.spectrum(opacity, calculation="thermal", full_output=True)
        timings.append(perf_counter() - started)
        native_wavelength = 1.0e4 / np.asarray(result["wavenumber"], dtype=float)
        order = np.argsort(native_wavelength)
        wavelength = native_wavelength[order]
        native_flux = np.asarray(result["thermal"], dtype=float)[order] * 0.1
        full = result["full_output"]
        gas_tau = np.asarray(full["taugas"], dtype=float)[:, order]
        output_flux.append(native_flux)
        output_tau.append(gas_tau)
        formal = worker._formal_contribution(
            wavelength,
            contract["temperature_edges_k"][case_index],
            gas_tau,
            gauss_weights,
            contract["emission_mu"],
            contract["disk_weights"],
            normalize=False,
        )
        output_formal_flux.append(np.pi * np.sum(formal, axis=0))
        output_contribution.append(worker._normalize(formal))

    return {
        "wavelength_micron": wavelength,
        "flux_w_m2_m": np.asarray(output_flux),
        "native_spectrum_finite_mask": np.isfinite(np.asarray(output_flux)),
        "native_framework_probe_flux_w_m2_m": np.asarray(output_flux),
        "absorbing_formal_diagnostic_flux_w_m2_m": np.asarray(output_formal_flux),
        "layer_tau": np.asarray(output_tau, dtype=np.float32),
        "normalized_vertical_diagnostic": np.asarray(output_contribution, dtype=np.float32),
        "runtime_s": np.asarray(timings),
        "g_weights": gauss_weights,
        "maximum_abs_rayleigh_tau": np.array(0.0),
        "maximum_abs_cloud_tau": np.array(0.0),
        "requested_cia_pairs_json": np.asarray(requested_pairs),
        "picaso_case_supported_mask": np.asarray(supported, dtype=bool),
    }


def _compare_stage(
    stage: int,
    contract: dict[str, np.ndarray],
    native: dict[str, np.ndarray],
    shared: dict[str, np.ndarray],
    common: Any,
    diagnostics: Any,
) -> dict[str, Any]:
    native_binned = diagnostics._bin_flux(common, native)
    shared_binned = diagnostics._bin_flux(common, shared)
    if native_binned.shape != shared_binned.shape:
        raise ValueError(f"Stage {stage} native and shared binned spectra differ in shape")
    if stage == 3:
        native_supported = np.asarray(native["picaso_case_supported_mask"], dtype=bool)
        shared_supported = np.asarray(shared["picaso_case_supported_mask"], dtype=bool)
        if not np.array_equal(native_supported, shared_supported):
            raise ValueError("Stage 3 shared and native PICASO support masks differ")
        supported = native_supported
        unsupported_reasons: list[str | None] = [None] * len(contract["case_id"])
        unsupported_details: list[dict[str, Any] | None] = [None] * len(contract["case_id"])
    else:
        native_supported = np.asarray(
            native.get("native_spectrum_finite_case_mask", np.ones(len(contract["case_id"]))),
            dtype=bool,
        )
        shared_supported = np.asarray(
            shared["native_spectrum_finite_case_mask"], dtype=bool
        )
        expected_shape = (len(contract["case_id"]),)
        if native_supported.shape != expected_shape or shared_supported.shape != expected_shape:
            raise ValueError("Stage 2 finite masks do not match the frozen contract")
        if not np.all(native_supported):
            raise ValueError("Stage 2 frozen native PICASO spectra must remain finite")
        unsupported_reasons = list(shared["unsupported_reason_by_case"])
        unsupported_details = list(shared["unsupported_details_by_case"])
        if len(unsupported_reasons) != len(contract["case_id"]) or len(unsupported_details) != len(contract["case_id"]):
            raise ValueError("Stage 2 unsupported-case metadata does not match its contract")
        for index, (is_supported, reason) in enumerate(
            zip(shared_supported, unsupported_reasons, strict=True)
        ):
            detail = unsupported_details[index]
            if is_supported:
                if reason is not None or detail is not None:
                    raise ValueError(f"Stage 2 case {index} is supported but has unsupported metadata")
            else:
                if reason != STAGE2_ZERO_DEPTH_REASON:
                    raise ValueError(f"Stage 2 case {index} has an unknown unsupported condition")
                if (
                    not isinstance(detail, dict)
                    or detail.get("unsupported_reason") != reason
                    or not detail.get("affected_layer_indices")
                    or not detail.get("affected_sliced_spectral_indices")
                ):
                    raise ValueError(f"Stage 2 case {index} lacks exact-zero location details")
        supported = native_supported & shared_supported

    finite_binned = np.all(np.isfinite(native_binned), axis=1) & np.all(
        np.isfinite(shared_binned), axis=1
    )
    if np.any(supported & ~finite_binned):
        raise ValueError(f"Stage {stage} has non-finite binned spectra in a supported case")

    rows: list[dict[str, Any]] = []
    for index, case_id in enumerate(contract["case_id"]):
        record: dict[str, Any] = {
            "case_id": str(case_id),
            "supported": bool(supported[index]),
        }
        if stage == 2:
            record["unsupported_reason"] = unsupported_reasons[index]
            record["unsupported_details"] = unsupported_details[index]
        if supported[index]:
            record["native_vs_shared_source"] = diagnostics._difference(
                native_binned[index], shared_binned[index], common
            )
        else:
            record["native_vs_shared_source"] = None
        rows.append(record)
    return {
        "case_count": len(rows),
        "supported_case_count": int(np.sum(supported)),
        "unsupported_case_count": int(np.sum(~supported)),
        "native_wavelength_count": int(np.asarray(native["wavelength_micron"]).size),
        "shared_wavelength_count": int(np.asarray(shared["wavelength_micron"]).size),
        "raw_wavelength_grids_exact_equal": bool(
            np.array_equal(native["wavelength_micron"], shared["wavelength_micron"])
        ),
        "native_g_weights": np.asarray(native["g_weights"], dtype=float),
        "shared_g_weights": np.asarray(shared["g_weights"], dtype=float),
        "g_weight_max_abs_difference": (
            float(
                np.max(
                    np.abs(
                        np.asarray(native["g_weights"], dtype=float)
                        - np.asarray(shared["g_weights"], dtype=float)
                    )
                )
            )
            if np.asarray(native["g_weights"]).shape
            == np.asarray(shared["g_weights"]).shape
            else None
        ),
        "cases": rows,
        "binned_flux_native_w_m2_m": native_binned,
        "binned_flux_shared_w_m2_m": shared_binned,
    }


def _complete_bin_projection(common: Any, bundle: Any) -> tuple[Any, dict[str, Any]]:
    """Select only R100 bins fully covered by the exact shared line tables."""

    if bundle.wavenumber_edges_cm_inverse is None:
        raise ValueError("shared-opacity source has no exact wavenumber edges")
    target_edges = np.asarray(common.spectral.r100_edges_micron, dtype=float)
    source_edges = np.asarray(bundle.wavenumber_edges_cm_inverse, dtype=float)
    support_lower = 1.0e4 / float(np.max(source_edges))
    support_upper = 1.0e4 / float(np.min(source_edges))
    start = int(np.searchsorted(target_edges, support_lower, side="left"))
    stop = int(np.searchsorted(target_edges, support_upper, side="right")) - 1
    if not 0 <= start < stop < target_edges.size:
        raise ValueError("shared opacity tables do not cover complete R100 bins")
    selected_edges = target_edges[start : stop + 1]
    selected_star = np.asarray(
        common.stellar_surface_flux_r100_w_m2_m, dtype=float
    )[start:stop]
    if selected_star.shape != (stop - start,) or np.any(~np.isfinite(selected_star)):
        raise ValueError("stellar spectrum does not match the selected complete bins")
    projected = SimpleNamespace(
        spectral=SimpleNamespace(r100_edges_micron=selected_edges),
        stellar_surface_flux_r100_w_m2_m=selected_star,
        derived=common.derived,
    )
    return projected, {
        "source_wavelength_support_micron": [support_lower, support_upper],
        "r100_start_bin_index": start,
        "r100_stop_bin_index_exclusive": stop,
        "r100_complete_bin_count": stop - start,
        "r100_edges_micron": selected_edges.tolist(),
        "excluded_incomplete_bin_count": int(target_edges.size - 1 - (stop - start)),
    }


def _verify_existing_shared_database(database: Path, bundle: Any) -> dict[str, Any]:
    """Check cached HDF source hashes and exact axes without rewriting tables."""

    import h5py

    if not database.is_dir():
        raise FileNotFoundError(f"shared PICASO database does not exist: {database}")
    files: list[dict[str, Any]] = []
    for species in bundle.species:
        path = database / f"{species}_1460.hdf5"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"missing or empty shared PICASO table: {path}")
        table = bundle.tables[species]
        with h5py.File(path, "r") as handle:
            stored_sha = handle.attrs.get("robert_source_sha256", "")
            if isinstance(stored_sha, bytes):
                stored_sha = stored_sha.decode("utf-8")
            if str(stored_sha) != str(bundle.source_sha256[species]):
                raise ValueError(f"cached {species} source SHA does not match inputs")
            for name, expected in (
                ("pressures", bundle.pressure_bar),
                ("temperatures", bundle.temperature_K),
                ("wno", bundle.wavenumber_centers_cm_inverse),
                ("delta_wno", bundle.delta_wavenumber_cm_inverse),
                ("gauss_pts", bundle.g_samples),
                ("gauss_wts", bundle.g_weights),
            ):
                if name not in handle or not np.array_equal(
                    np.asarray(handle[name]), expected
                ):
                    raise ValueError(f"cached {species} table changed axis {name}")
            if "kcoeffs" not in handle or handle["kcoeffs"].shape != table.kcoeff.shape:
                raise ValueError(f"cached {species} coefficient dimensions changed")
        files.append(
            {
                "species": species,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "source_sha256": str(bundle.source_sha256[species]),
            }
        )
    return {
        "database_dir": str(database),
        "species": list(bundle.species),
        "common_axes_sha256": bundle.common_axes_sha256,
        "files": files,
        "reuse_existing_database": True,
        "reuse_validation": "embedded source SHA, exact axes, and coefficient shape",
    }


def _json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_clean(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_npz(path: Path, **arrays: Any) -> None:
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _run(
    args: argparse.Namespace,
    context: dict[str, Any],
    contracts: dict[int, dict[int, dict[str, np.ndarray]]],
    bundle: Any,
    cia: dict[str, Any] | None,
    input_manifest: dict[str, Any],
) -> None:
    if args.output is None:
        raise ValueError("--output is required with --run")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to replace existing matched-opacity output: {output}")
    if args.picaso_native_database is None or args.picaso_shared_database is None:
        raise ValueError("--run requires native and shared PICASO database paths")
    native_database = args.picaso_native_database.expanduser().resolve(strict=True)
    shared_database = args.picaso_shared_database.expanduser().resolve()
    if shared_database.exists() and not args.reuse_shared_database:
        raise FileExistsError(f"refusing to reuse a PICASO shared database: {shared_database}")
    if args.reuse_shared_database and not shared_database.is_dir():
        raise FileNotFoundError(
            f"--reuse-shared-database requires an existing directory: {shared_database}"
        )
    if 3 in contracts and args.common_cia_root is None:
        raise ValueError("Stage 3 requires --common-cia-root for the CIA factorial")

    if 3 in contracts and cia is None:
        raise RuntimeError("Stage 3 shared CIA inputs were not loaded")
    from picaso_shared_ktables import write_picaso_resortrebin_database

    output.mkdir(parents=True, exist_ok=False)
    (output / "contracts").mkdir()
    (output / "stage_2").mkdir()
    (output / "stage_3").mkdir()
    _configure_picaso_environment(output)
    if args.reuse_shared_database:
        database_manifest = _verify_existing_shared_database(shared_database, bundle)
    else:
        database_manifest = write_picaso_resortrebin_database(bundle, shared_database)

    picaso_version = importlib.metadata.version("picaso")
    comparison_common, bin_projection = _complete_bin_projection(
        context["common"], bundle
    )
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "status": "running",
        "purpose": "PICASO native-table baseline versus shared-source line/CIA controls",
        "frozen_source": str(context["frozen_source"]),
        "common_contract_path": str(context["common_path"]),
        "common_contract_sha256": _sha256(context["common_path"]),
        "frozen_contract_source_sha256": context["frozen_contract_source_sha256"],
        "picaso_version": picaso_version,
        "picaso_native_database": str(native_database),
        "picaso_shared_database": database_manifest,
        "picaso_shared_database_reused": bool(args.reuse_shared_database),
        "shared_inputs": input_manifest,
        "matched_r100_projection": bin_projection,
        "stages": {},
        "limitations": [
            "Stage 2 shared mode uses only the target molecular line table; the frozen native baseline also preloads H2. H2 and He remain in the atmospheric composition, and CIA/Rayleigh are off by contract.",
            "Stage 3 shared mode uses the four canonical molecular line tables; the frozen native baseline also preloads H2. H2 and He remain in the atmospheric composition, and selected CIA is supplied from the shared pRT inputs.",
            "Stage 3 H2-He-only CIA is marked unsupported because the frozen PICASO per-molecule exclusion API cannot isolate that pair.",
            "Shared-source spectra retain native PICASO mixing and SH4 transfer; H2 line opacity is omitted from shared mode, so this is not an identical-opacity-set or identical-optical-depth Track-A comparison.",
        ],
    }

    for stage_number in contracts:
        diagnostics = context[f"stage{stage_number}"]
        worker = context[f"stage{stage_number}_worker"]
        stage_report: dict[str, Any] = {}
        stage_root = output / f"stage_{stage_number}"
        for n_cells, contract in contracts[stage_number].items():
            contract_path = output / "contracts" / f"stage_{stage_number}_{n_cells}_cells.npz"
            _write_npz(contract_path, **contract)
            started = perf_counter()
            if stage_number == 2:
                native = context["stage2_worker"]._picaso(
                    contract, ck_directory=native_database
                )
                shared = _run_shared_stage2(
                    contract,
                    shared_database,
                    bundle,
                    worker,
                    comparison_band_edges_micron=comparison_common.spectral.r100_edges_micron,
                )
            else:
                native = context["stage3_worker"]._picaso(
                    contract, ck_directory=native_database
                )
                shared = _run_shared_stage3(
                    contract, shared_database, bundle, worker, cia["tables"]
                )
            metrics = _compare_stage(
                stage_number, contract, native, shared, comparison_common, diagnostics
            )
            elapsed = perf_counter() - started
            product_path = stage_root / f"{n_cells}_cells.npz"
            _write_npz(
                product_path,
                case_id=contract["case_id"],
                wavelength_native_micron=native["wavelength_micron"],
                wavelength_shared_micron=shared["wavelength_micron"],
                g_weights_native=native["g_weights"],
                g_weights_shared=shared["g_weights"],
                r100_edges_micron=comparison_common.spectral.r100_edges_micron,
                flux_native_w_m2_m=native["flux_w_m2_m"],
                flux_shared_w_m2_m=shared["flux_w_m2_m"],
                unsupported_reason_by_case=np.asarray(
                    [
                        reason or ""
                        for reason in shared.get(
                            "unsupported_reason_by_case",
                            [None] * len(contract["case_id"]),
                        )
                    ],
                    dtype=str,
                ),
                unsupported_details_json=np.asarray(
                    [
                        json.dumps(item, sort_keys=True) if item is not None else ""
                        for item in shared.get(
                            "unsupported_details_by_case",
                            [None] * len(contract["case_id"]),
                        )
                    ],
                    dtype=str,
                ),
                binned_flux_native_w_m2_m=metrics.pop("binned_flux_native_w_m2_m"),
                binned_flux_shared_w_m2_m=metrics.pop("binned_flux_shared_w_m2_m"),
                supported=np.asarray([row["supported"] for row in metrics["cases"]]),
            )
            stage_report[f"{n_cells}_cells"] = {
                "contract_path": str(contract_path),
                "contract_sha256": _sha256(contract_path),
                "product_path": str(product_path),
                "product_sha256": _sha256(product_path),
                "elapsed_seconds": elapsed,
                **metrics,
            }
        if stage_number == 2 and not any(
            int(value["supported_case_count"]) > 0 for value in stage_report.values()
        ):
            raise ValueError("Stage 2 run has no supported shared-opacity cases")
        report["stages"][f"stage_{stage_number}"] = stage_report
    report["status"] = "complete"
    report_path = output / "matched_stage2_to_3_picaso.json"
    report_path.write_text(json.dumps(_json_clean(report), indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "status": report["status"]}, sort_keys=True))


def _configure_picaso_environment(output_root: Path | None) -> None:
    reference = Path(os.environ.get("picaso_refdata", os.environ.get("PICASO_REFERENCE", "")))
    if not reference.is_dir():
        raise RuntimeError("set picaso_refdata or PICASO_REFERENCE to the official PICASO data")
    os.environ["picaso_refdata"] = str(reference.resolve())
    cache_root = (output_root or Path.cwd()) / ".picaso-cache"
    for variable, child in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
        path = Path(os.environ.get(variable, cache_root / child))
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path.resolve())


def _dry_run(
    context: dict[str, Any],
    contracts: dict[int, dict[int, dict[str, np.ndarray]]],
    bundle: Any | None,
    cia: dict[str, Any] | None,
    input_manifest: dict[str, Any] | None,
) -> None:
    summary: dict[str, Any] = {
        "status": "dry_run_passed",
        "frozen_source": str(context["frozen_source"]),
        "common_contract_path": str(context["common_path"]),
        "common_contract_sha256": _sha256(context["common_path"]),
        "frozen_contract_source_sha256": context["frozen_contract_source_sha256"],
        "stages": {},
        "opacity_inputs_validated": bundle is not None,
        "cia_inputs_validated": cia is not None,
        "shared_inputs": input_manifest,
        "numerical_models_run": False,
    }
    for stage_number in contracts:
        summary["stages"][f"stage_{stage_number}"] = {
            f"{n_cells}_cells": {
                "case_count": int(contract["case_id"].size),
                "case_ids": [str(value) for value in contract["case_id"]],
                "pressure_cell_count": int(contract["pressure_centers_bar"].size),
                "frozen_r100_bin_count": int(context["common"].spectral.r100_centers_micron.size),
                "emission_angle_count": int(contract["emission_mu"].size),
                "cia_enabled_case_count": int(
                    np.sum(
                        contract["include_h2_h2_cia"]
                        | contract["include_h2_he_cia"]
                    )
                )
                if stage_number == 3
                else 0,
            }
            for n_cells, contract in contracts[stage_number].items()
        }
    print(json.dumps(_json_clean(summary), indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-source", type=Path, required=True)
    parser.add_argument("--common-contract", type=Path)
    parser.add_argument("--stages", type=int, choices=STAGES, nargs="+", default=STAGES)
    parser.add_argument("--resolutions", type=int, choices=RESOLUTIONS, nargs="+", default=RESOLUTIONS)
    parser.add_argument("--shared-paths", type=Path, help="JSON mapping four species to canonical pRT HDF files")
    parser.add_argument("--common-cia-root", type=Path, help="pRT input_data directory or its CIA subdirectory")
    parser.add_argument("--picaso-native-database", type=Path)
    parser.add_argument("--picaso-shared-database", type=Path, help="destination or existing database with --reuse-shared-database")
    parser.add_argument(
        "--reuse-shared-database",
        action="store_true",
        help="reuse an existing PICASO database after embedded source-SHA and exact-axis checks",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="build frozen contracts and validate optional opacity inputs; do not run spectra")
    parser.add_argument("--run", action="store_true", help="run native and shared-source PICASO controls")
    args = parser.parse_args()
    if args.dry_run == args.run:
        parser.error("select exactly one of --dry-run or --run")
    selected_stages = tuple(dict.fromkeys(args.stages))
    selected_resolutions = tuple(dict.fromkeys(args.resolutions))

    context = _load_context(args.frozen_source, args.common_contract)
    contracts = _build_contracts(context, selected_stages, selected_resolutions)
    bundle = None
    cia = None
    manifest = None
    if args.shared_paths is not None:
        bundle, cia, manifest = _load_shared_inputs(args.shared_paths, args.common_cia_root)
    elif args.run:
        parser.error("--run requires --shared-paths")
    if args.run:
        if bundle is None:
            parser.error("--run requires validated --shared-paths")
        _run(args, context, contracts, bundle, cia, manifest)
    else:
        _dry_run(context, contracts, bundle, cia, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
