#!/usr/bin/env python3
"""Run frozen Stage 4–8 PICASO controls with shared line and CIA inputs.

The archived stage planner, contracts, and PICASO workers remain the source of
the atmospheric profiles, gas abundances, cloud cases, solver settings, and
diagnostics. This adapter changes only the PICASO opacity connection: it loads
the four checksum-verified shared line tables and the shared H2-H2/H2-He CIA
tables through the existing helpers.

Use ``--dry-run`` to build and record contracts without loading PICASO or
running a forward model. A normal run must use the PICASO 4.1 interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_STAGES = (4, 5, 6)
MOLECULAR_SPECIES = ("H2O", "CO", "CO2", "CH4")
REQUESTED_NATIVE_PRELOAD = (*MOLECULAR_SPECIES, "H2")


class MatchedControlError(RuntimeError):
    """Raised when an archived control or shared opacity input fails checks."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise MatchedControlError(f"cannot load module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _outside_roots(path: Path, roots: tuple[Path, ...]) -> Path:
    resolved = path.expanduser().resolve()
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        raise ValueError(f"output must be outside read-only source tree {root}: {resolved}")
    return resolved


def _stage_control_context(
    frozen_source: Path,
    data_root: Path,
    output_root: Path,
    stages: set[int],
    resolutions: set[int],
    cloud_contract: Path,
    cloud_output: Path,
) -> tuple[Any, list[Any]]:
    planner_path = frozen_source / "scripts/run_picaso41_stage_controls.py"
    if not planner_path.is_file():
        raise FileNotFoundError(f"frozen stage planner is missing: {planner_path}")
    if not (data_root / "common_contract.json").is_file():
        raise FileNotFoundError(f"frozen common contract is missing under {data_root}")
    planner = _load_module("matched_frozen_stage_control_planner", planner_path)
    common_module = importlib.import_module(
        "robert_exoplanets.diagnostics.emission_intercomparison_v2"
    )
    original_loader = common_module.load_version_2_common_contract

    def load_common_contract_with_precise_validation(*args: Any, **kwargs: Any) -> Any:
        # The frozen contract values are unchanged. Python 3.11's built-in sum
        # can round their saved six-species VMRs to 1.0000000000000002, just
        # outside the frozen 2e-16 validation tolerance. Use an accurate sum
        # only while the common contract object is constructed, then restore
        # the module namespace immediately.
        had_sum = "sum" in common_module.__dict__
        prior_sum = common_module.__dict__.get("sum")
        common_module.sum = math.fsum
        try:
            return original_loader(*args, **kwargs)
        finally:
            if had_sum:
                common_module.sum = prior_sum
            else:
                common_module.__dict__.pop("sum", None)

    common_module.load_version_2_common_contract = load_common_contract_with_precise_validation
    try:
        plans = planner._build_plans(
            stages=stages,
            data_root=data_root,
            output_root=output_root,
            cloud_contract_source=cloud_contract,
            cloud_output_source=cloud_output,
        )
    finally:
        common_module.load_version_2_common_contract = original_loader
    plans = [plan for plan in plans if plan.cells in resolutions]
    if not plans:
        raise MatchedControlError("selected stages and resolutions produced no plans")
    if {plan.stage for plan in plans} != stages:
        missing = sorted(stages - {plan.stage for plan in plans})
        raise MatchedControlError(f"the frozen planner produced no selected-stage plans: {missing}")
    return planner, plans


def _plan_record(planner: Any, plan: Any, *, dry_run: bool) -> dict[str, Any]:
    record = planner._plan_manifest_item(plan, dry_run=dry_run)
    record["contract_case_ids"] = [str(value) for value in plan.contract["case_id"]]
    if plan.stage in {7, 8}:
        record["cloud_context"] = plan.context or {}
    return record


def _base_manifest(
    planner: Any,
    plans: list[Any],
    *,
    frozen_source: Path,
    data_root: Path,
    output_root: Path,
    stages: set[int],
    resolutions: set[int],
    cloud_contract: Path,
    cloud_output: Path,
    dry_run: bool,
) -> dict[str, Any]:
    stage_summary: dict[str, Any] = {}
    for stage in sorted(stages):
        stage_plans = [plan for plan in plans if plan.stage == stage]
        stage_summary[str(stage)] = {
            "plan_count": len(stage_plans),
            "contract_count": len({plan.contract_path for plan in stage_plans}),
            "case_count": sum(int(plan.contract["case_id"].size) for plan in stage_plans),
            "status": "planned" if dry_run else "pending",
        }
    return {
        "schema_version": "1.0.0",
        "purpose": "matched_shared_opacity_picaso_stage_controls",
        "dry_run": dry_run,
        "created_by": str(Path(__file__).resolve()),
        "created_by_sha256": _sha256(Path(__file__).resolve()),
        "frozen_source": str(frozen_source),
        "frozen_planner": str(frozen_source / "scripts/run_picaso41_stage_controls.py"),
        "frozen_planner_sha256": _sha256(
            frozen_source / "scripts/run_picaso41_stage_controls.py"
        ),
        "data_root": str(data_root),
        "common_contract_sha256": _sha256(data_root / "common_contract.json"),
        "common_contract_numeric_validation": (
            "math.fsum is bound only during frozen common-contract construction to avoid a Python 3.11 summation-roundoff rejection; all frozen VMR values and their order are unchanged"
        ),
        "output_root": str(output_root),
        "selected_stages": sorted(stages),
        "selected_resolutions_cells": sorted(resolutions),
        "stage7_cloud_inputs": {
            "contract": str(cloud_contract) if stages & {7, 8} else None,
            "contract_sha256": _sha256(cloud_contract)
            if stages & {7, 8} and cloud_contract.is_file()
            else None,
            "output": str(cloud_output) if stages & {7, 8} else None,
            "output_sha256": _sha256(cloud_output)
            if stages & {7, 8} and cloud_output.is_file()
            else None,
        },
        "worker_hashes": {
            str(plan.worker): planner._sha256(plan.worker)
            for plan in plans
        },
        "adapter_hashes": {
            str(REPOSITORY / relative): _sha256(REPOSITORY / relative)
            for relative in (
                Path("examples/benchmarks/shared_ktables.py"),
                Path("examples/benchmarks/picaso_shared_ktables.py"),
                Path("examples/benchmarks/shared_cia.py"),
            )
        },
        "builder_hashes": {
            str(frozen_source / "examples"
                / f"benchmark_emission_intercomparison_v2_stage_{stage}.py"):
                _sha256(
                    frozen_source / "examples"
                    / f"benchmark_emission_intercomparison_v2_stage_{stage}.py"
                )
            for stage in sorted(stages)
        },
        "runs": [_plan_record(planner, plan, dry_run=dry_run) for plan in plans],
        "stage_summary": stage_summary,
        "opacity_connection": {
            "line_species": list(MOLECULAR_SPECIES),
            "cia_pairs": ["H2-H2", "H2-He"],
            "worker_preload_translation": {
                "requested_by_frozen_worker": list(REQUESTED_NATIVE_PRELOAD),
                "loaded_from_shared_database": list(MOLECULAR_SPECIES),
                "reason": "The comparison uses only the four matched molecular line sources; atmospheric H2/He and CIA remain active.",
            },
            "solver_and_diagnostics": "frozen stage workers, unchanged",
        },
    }


def _load_shared_inputs(
    shared_paths_json: Path, cia_root: Path
) -> tuple[Any, dict[str, Any], dict[str, str], dict[str, dict[str, Any]]]:
    sys.path.insert(0, str(REPOSITORY / "examples/benchmarks"))
    if str(SCRIPT_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIRECTORY))
    from picaso_shared_ktables import _bundle_data
    from run_shared_ktable_emission import CANONICAL_SHA256
    from shared_cia import load_common_cia
    from shared_ktables import load_shared_ktables

    try:
        raw_paths = json.loads(shared_paths_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MatchedControlError(f"cannot read shared table map {shared_paths_json}: {exc}") from exc
    if not isinstance(raw_paths, dict) or set(raw_paths) != set(CANONICAL_SHA256):
        raise MatchedControlError(
            "shared_paths must map exactly H2O, CO, CO2, and CH4 to the verified table files"
        )
    paths = {species: Path(value).expanduser().resolve(strict=True) for species, value in raw_paths.items()}
    bundle = load_shared_ktables(paths)
    if tuple(bundle.species) != MOLECULAR_SPECIES:
        raise MatchedControlError(f"shared table species order changed: {bundle.species}")
    source_hashes = dict(bundle.source_sha256)
    if source_hashes != CANONICAL_SHA256:
        raise MatchedControlError("shared molecular tables do not match the frozen checksums")
    axes = _bundle_data(bundle)
    if axes["wavenumber_edges_cm_inverse"] is None:
        raise MatchedControlError("shared molecular tables do not declare exact spectral edges")

    cia = load_common_cia(cia_root)
    cia_tables = cia["tables"]
    cia_identifiers = cia["identifiers"]
    if set(cia_tables) != {"H2-H2", "H2-He"}:
        raise MatchedControlError("the shared CIA input must contain H2-H2 and H2-He only")
    cia_hashes = {
        pair: str(item["sha256"]) for pair, item in cia_identifiers.items()
    }
    if set(cia_hashes) != {"H2-H2", "H2-He"}:
        raise MatchedControlError("shared CIA source identifiers are incomplete")

    low = 1.0e4 / float(np.max(axes["wavenumber_edges_cm_inverse"]))
    high = 1.0e4 / float(np.min(axes["wavenumber_edges_cm_inverse"]))
    input_record = {
        "line_tables": {
            species: {"path": str(paths[species]), "sha256": source_hashes[species]}
            for species in MOLECULAR_SPECIES
        },
        "line_table_grid": {
            "species": list(bundle.species),
            "pressure_count": int(np.asarray(bundle.pressure_bar).size),
            "temperature_count": int(np.asarray(bundle.temperature_K).size),
            "wavenumber_count": int(np.asarray(bundle.wavenumber_centers_cm_inverse).size),
            "g_count": int(np.asarray(bundle.g_samples).size),
            "wavelength_edge_support_micron": [low, high],
            "wavelength_center_support_micron": [
                float(np.min(1.0e4 / np.asarray(bundle.wavenumber_centers_cm_inverse))),
                float(np.max(1.0e4 / np.asarray(bundle.wavenumber_centers_cm_inverse))),
            ],
            "science_interval_micron": [0.6, 12.0],
            "coverage_note": (
                "The short edge is above 0.3 micron; the first historical bin beginning at 0.3 micron is not covered. "
                "Native output bins are retained."
            ),
        },
        "cia_tables": cia_identifiers,
    }
    return bundle, {"tables": cia_tables, "identifiers": cia_identifiers}, source_hashes, input_record


def _install_opacity_router(
    jdi: Any,
    *,
    database_dir: Path,
    bundle: Any,
    cia: Mapping[str, Any],
) -> tuple[Any, list[dict[str, Any]]]:
    from picaso_shared_ktables import _bundle_data, _install_line_mixer
    from shared_cia import install_picaso_cia

    data = _bundle_data(bundle)
    original = jdi.opannection
    connections: list[dict[str, Any]] = []

    def routed_opannection(*args: Any, **kwargs: Any) -> Any:
        requested = dict(kwargs)
        method = requested.get("method")
        preload = tuple(requested.get("preload_gases", ()))
        requested_wave_range = requested.get("wave_range")
        if method != "resortrebin":
            raise MatchedControlError(f"frozen worker requested unexpected PICASO method {method!r}")
        if preload != REQUESTED_NATIVE_PRELOAD:
            raise MatchedControlError(
                f"frozen worker requested unexpected preload species: {preload!r}"
            )
        if requested_wave_range is not None and not np.array_equal(
            np.asarray(requested_wave_range, dtype=float), np.array([0.3, 12.0])
        ):
            raise MatchedControlError(
                f"frozen worker requested an unexpected wavelength range: {requested_wave_range!r}"
            )
        kwargs = dict(requested)
        kwargs["ck_db"] = str(database_dir)
        kwargs["preload_gases"] = list(MOLECULAR_SPECIES)
        kwargs.pop("wave_range", None)
        opacity = original(*args, **kwargs)
        if set(str(item) for item in opacity.molecules) != set(MOLECULAR_SPECIES):
            raise MatchedControlError(
                "PICASO loaded line species outside the four shared molecular tables"
            )
        for attribute, expected in (
            ("pressures", data["pressure_bar"]),
            ("temps", data["temperature_K"]),
            ("wno", data["wavenumber_cm_inverse"]),
            ("delta_wno", data["delta_wavenumber_cm_inverse"]),
            ("gauss_pts", data["g_samples"]),
            ("gauss_wts", data["g_weights"]),
        ):
            if not np.array_equal(np.asarray(getattr(opacity, attribute)), expected):
                raise MatchedControlError(
                    f"PICASO changed shared opacity axis {attribute}"
                )
        _install_line_mixer(opacity, MOLECULAR_SPECIES)
        holder = SimpleNamespace(opacity=opacity)
        cia_installation = install_picaso_cia(holder, cia)
        connections.append(
            {
                "requested_ck_db": str(requested.get("ck_db", "")),
                "shared_ck_db": str(database_dir),
                "requested_preload_gases": list(preload),
                "requested_wave_range_micron": requested_wave_range,
                "loader_wave_range_override": "none; full shared-table axis is loaded",
                "loaded_line_species": list(MOLECULAR_SPECIES),
                "mixer": "shared rectangular P/T brackets; exact-zero log blend; absolute summed line-gas VMR scaling",
                "molecular_axes_checked_exactly": True,
                "shared_cia_installation": cia_installation,
            }
        )
        return opacity

    jdi.opannection = routed_opannection
    return original, connections


def _validate_existing_database(
    database_dir: Path,
    bundle: Any,
    expected_source_hashes: Mapping[str, str],
) -> dict[str, Any]:
    """Check source attributes and compact axes without rescanning large k arrays."""
    import h5py

    from picaso_shared_ktables import _bundle_data

    data = _bundle_data(bundle)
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
    files = []
    for species in MOLECULAR_SPECIES:
        path = database_dir / f"{species}_1460.hdf5"
        if not path.is_file() or path.stat().st_size <= 0:
            raise MatchedControlError(f"shared PICASO table is missing or empty: {path}")
        with h5py.File(path, "r") as handle:
            source_hash = handle.attrs.get("robert_source_sha256", "")
            if isinstance(source_hash, bytes):
                source_hash = source_hash.decode("ascii")
            if str(source_hash) != expected_source_hashes[species]:
                raise MatchedControlError(
                    f"{species} converted table has a different source hash attribute"
                )
            unit = handle.attrs.get("robert_coefficient_unit", "")
            if isinstance(unit, bytes):
                unit = unit.decode("utf-8")
            if str(unit) != "cm^2/molecule":
                raise MatchedControlError(f"{species} converted table has an invalid unit")
            missing = set((*expected_axes, "kcoeffs")) - set(handle.keys())
            if missing:
                raise MatchedControlError(
                    f"{species} converted table is missing datasets {sorted(missing)}"
                )
            for name, expected in expected_axes.items():
                if not np.array_equal(np.asarray(handle[name]), expected):
                    raise MatchedControlError(
                        f"{species} converted table axis {name} differs from the shared bundle"
                    )
            coefficient_shape = tuple(int(value) for value in handle["kcoeffs"].shape)
            if coefficient_shape != tuple(data["tables"][species].kcoeff.shape):
                raise MatchedControlError(f"{species} converted coefficient shape changed")
            storage = handle.attrs.get("picaso_kcoeffs_storage", "")
            if isinstance(storage, bytes):
                storage = storage.decode("utf-8")
            if str(storage) != "natural logarithm; exact zero is -inf":
                raise MatchedControlError(f"{species} converted table has an unknown k storage")
        files.append(
            {
                "species": species,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "source_sha256_attribute": str(source_hash),
                "coefficient_shape": list(coefficient_shape),
                "compact_axes_readback_exact": True,
            }
        )
    return {
        "database_dir": str(database_dir),
        "species": list(MOLECULAR_SPECIES),
        "pressure_count": int(data["pressure_bar"].size),
        "temperature_count": int(data["temperature_K"].size),
        "wavenumber_count": int(data["wavenumber_cm_inverse"].size),
        "g_count": int(data["g_samples"].size),
        "files": files,
        "reused_existing_database": True,
        "verification_scope": "source hash attributes, coefficient units, native axes, and k-array shapes; coefficient payloads were not rescanned",
    }


def _worker_arguments(plan: Any, contract_path: Path, database_dir: Path) -> list[str]:
    arguments = [*plan.leading_args, str(contract_path), str(plan.output_path)]
    if plan.stage <= 7:
        arguments.extend(("--picaso-ck-directory", str(database_dir)))
    arguments.extend(plan.trailing_args)
    return arguments


def _invoke_worker(plan: Any, contract_path: Path, database_dir: Path) -> None:
    module = _load_module(
        f"matched_stage_{plan.stage}_worker_{plan.key.replace('-', '_')}",
        plan.worker,
    )
    prior_argv = sys.argv
    try:
        sys.argv = [str(plan.worker), *_worker_arguments(plan, contract_path, database_dir)]
        module.main()
    finally:
        sys.argv = prior_argv


def _check_artifact_collisions(
    plans: list[Any],
    manifest_path: Path,
    database_dir: Path,
) -> None:
    artifacts = [plan.output_path for plan in plans]
    artifacts.extend(plan.contract_path for plan in plans)
    artifacts.append(manifest_path)
    if not database_dir.exists():
        artifacts.append(database_dir)
    collisions = [path for path in artifacts if path.exists()]
    if collisions:
        raise FileExistsError(
            "refusing to overwrite existing run artifacts: "
            + ", ".join(str(path) for path in collisions[:10])
        )


def _write_contracts(planner: Any, plans: list[Any]) -> dict[Path, str]:
    records: dict[Path, dict[str, np.ndarray]] = {}
    for plan in plans:
        prior = records.get(plan.contract_path)
        if prior is not None:
            if prior.keys() != plan.contract.keys() or any(
                not np.array_equal(prior[name], plan.contract[name], equal_nan=True)
                for name in prior
            ):
                raise MatchedControlError(f"conflicting contract at {plan.contract_path}")
        else:
            records[plan.contract_path] = plan.contract
    hashes: dict[Path, str] = {}
    for path, contract in records.items():
        planner._write_contract(path, contract)
        hashes[path] = _sha256(path)
    return hashes


def _set_worker_environment(
    *, reference: Path, database_dir: Path, output_root: Path
) -> None:
    cache_root = output_root / "runtime-cache"
    numba = cache_root / "numba"
    matplotlib = cache_root / "matplotlib"
    numba.mkdir(parents=True, exist_ok=True)
    matplotlib.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        {
            "PICASO_EXPECTED_PYTHON": str(Path(sys.executable).resolve()),
            "PICASO_CK_DIRECTORY": str(database_dir),
            "picaso_refdata": str(reference),
            "PICASO_REFERENCE": str(reference),
            "NUMBA_CACHE_DIR": str(numba),
            "MPLCONFIGDIR": str(matplotlib),
            "OMPI_MCA_btl": "self",
        }
    )


def _record_run_result(
    planner: Any, plan: Any, *, output_root: Path
) -> dict[str, Any]:
    if not plan.output_path.is_file():
        raise MatchedControlError(f"worker returned without output: {plan.output_path}")
    with np.load(plan.output_path, allow_pickle=False) as result:
        actual_version = planner._worker_metadata_version(result)
        finite_cases = planner._finite_case_count(result)
        metadata = json.loads(str(result["metadata_json"]))
    if not planner._metadata_version_matches(actual_version, "4.1"):
        raise MatchedControlError(f"worker recorded PICASO {actual_version!r}, expected 4.1")
    return {
        "status": "complete",
        "output_sha256": _sha256(plan.output_path),
        "picaso_actual_version": actual_version,
        "finite_case_count": finite_cases,
        "worker_metadata": {
            key: metadata[key]
            for key in ("mode", "implementation", "path", "cloud_state", "finite_spectrum")
            if key in metadata
        },
        "output_path_relative": str(plan.output_path.relative_to(output_root)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--stages", nargs="+", type=int, choices=(4, 5, 6, 7, 8), default=DEFAULT_STAGES)
    parser.add_argument("--resolutions", nargs="+", type=int, choices=(40, 80, 160))
    parser.add_argument("--stage7-cloud-contract", type=Path)
    parser.add_argument("--stage7-cloud-output", type=Path)
    parser.add_argument("--shared-paths", type=Path)
    parser.add_argument("--cia-root", type=Path)
    parser.add_argument("--picaso-database", type=Path)
    parser.add_argument("--picaso-reference", type=Path)
    parser.add_argument("--expected-picaso-version", default="4.1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    frozen_source = args.frozen_source.expanduser().resolve(strict=True)
    data_root = (args.data_root or frozen_source / "docs/data/emission_intercomparison/version_2").expanduser().resolve(strict=True)
    output_root = _outside_roots(
        args.output_root,
        (REPOSITORY, frozen_source),
    )
    cloud_contract = (
        args.stage7_cloud_contract.expanduser().resolve()
        if args.stage7_cloud_contract is not None
        else frozen_source / "data/validation/end_to_end_cloud_parity/shared_physical_contract.npz"
    )
    cloud_output = (
        args.stage7_cloud_output.expanduser().resolve()
        if args.stage7_cloud_output is not None
        else frozen_source / "data/validation/end_to_end_cloud_parity/picaso_virga_independent_output.npz"
    )
    stages = set(args.stages)
    resolutions = set(args.resolutions or (40, 80, 160))
    if stages & {7, 8}:
        for path in (cloud_contract, cloud_output):
            if not path.is_file():
                raise FileNotFoundError(f"Stage 7/8 frozen cloud input is missing: {path}")

    planner, plans = _stage_control_context(
        frozen_source,
        data_root,
        output_root,
        stages,
        resolutions,
        cloud_contract,
        cloud_output,
    )
    manifest_path = output_root / "run_manifest.json"
    database_dir = (
        args.picaso_database.expanduser().resolve()
        if args.picaso_database is not None
        else output_root / "shared-inputs/picaso-resortrebin"
    )
    database_manifest_path = output_root / "shared-inputs/picaso_database_manifest.json"
    if database_manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {database_manifest_path}")
    _check_artifact_collisions(plans, manifest_path, database_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    contract_hashes = _write_contracts(planner, plans)

    manifest = _base_manifest(
        planner,
        plans,
        frozen_source=frozen_source,
        data_root=data_root,
        output_root=output_root,
        stages=stages,
        resolutions=resolutions,
        cloud_contract=cloud_contract,
        cloud_output=cloud_output,
        dry_run=args.dry_run,
    )
    for run in manifest["runs"]:
        contract_path = Path(run["contract"])
        run["contract_sha256"] = contract_hashes[contract_path]
    manifest["dry_run"] = bool(args.dry_run)

    if args.dry_run:
        manifest["shared_inputs_status"] = "not_loaded_dry_run"
        manifest["worker_execution_status"] = "not_started"
        _json_write(manifest_path, manifest)
        print(
            json.dumps(
                {"manifest": str(manifest_path), "stage_summary": manifest["stage_summary"]},
                indent=2,
            )
        )
        return

    if not args.shared_paths:
        parser.error("normal runs require --shared-paths JSON mapping the four HDF5 line tables")
    cia_root = args.cia_root or (
        Path(os.environ["STAGE9_PRT_INPUT_DATA"])
        if os.environ.get("STAGE9_PRT_INPUT_DATA")
        else None
    )
    if cia_root is None:
        parser.error("normal runs require --cia-root or STAGE9_PRT_INPUT_DATA")
    cia_root = cia_root.expanduser().resolve(strict=True)
    reference = args.picaso_reference or (
        Path(os.environ["picaso_refdata"]) if os.environ.get("picaso_refdata") else None
    )
    if reference is None:
        parser.error("normal runs require --picaso-reference or picaso_refdata")
    reference = reference.expanduser().resolve(strict=True)
    if not reference.is_dir():
        raise NotADirectoryError(reference)
    if args.expected_picaso_version != "4.1":
        raise ValueError("the frozen workers support only PICASO 4.1")

    bundle, cia, line_hashes, shared_input_record = _load_shared_inputs(
        args.shared_paths.expanduser().resolve(strict=True), cia_root
    )
    if importlib.metadata.version("picaso") != args.expected_picaso_version:
        raise MatchedControlError(
            f"PICASO version is {importlib.metadata.version('picaso')}, expected 4.1"
        )
    sys.path.insert(0, str(REPOSITORY / "examples/benchmarks"))
    from picaso_shared_ktables import write_picaso_resortrebin_database

    if database_dir.exists():
        database_manifest = _validate_existing_database(
            database_dir,
            bundle,
            line_hashes,
        )
    else:
        database_manifest = write_picaso_resortrebin_database(bundle, database_dir)
        for product in database_manifest["files"]:
            path = Path(product["path"])
            product["output_sha256"] = _sha256(path)
        database_manifest["reused_existing_database"] = False
    _json_write(database_manifest_path, database_manifest)
    shared_input_record["picaso_database_manifest"] = {
        "path": str(database_manifest_path),
        "sha256": _sha256(database_manifest_path),
        "database_dir": str(database_dir),
    }
    manifest["shared_inputs"] = shared_input_record
    manifest["shared_line_opacity_sha256"] = line_hashes
    manifest["shared_cia_sha256"] = {
        pair: source["sha256"] for pair, source in cia["identifiers"].items()
    }
    manifest["shared_inputs_status"] = "prepared_and_verified"
    manifest["picaso"] = {
        "version": importlib.metadata.version("picaso"),
        "python": str(Path(sys.executable).resolve()),
        "reference": str(reference),
        "opacity_connection": "PICASO resortrebin loader, redirected to the converted shared database",
        "cia_connection": "shared_cia.install_picaso_cia; PICASO native atmosphere and optical-depth accumulation retained",
        "worker_python_calls": "in-process frozen worker main functions; no archive files are written",
    }
    _set_worker_environment(
        reference=reference,
        database_dir=database_dir,
        output_root=output_root,
    )

    from picaso import justdoit as jdi

    original_opannection, connections = _install_opacity_router(
        jdi,
        database_dir=database_dir,
        bundle=bundle,
        cia=cia,
    )
    _json_write(manifest_path, manifest)
    try:
        for index, plan in enumerate(plans):
            run_record = manifest["runs"][index]
            connection_count_before = len(connections)
            try:
                _invoke_worker(plan, plan.contract_path, database_dir)
                if len(connections) != connection_count_before + 1:
                    raise MatchedControlError(
                        f"Stage {plan.stage} did not make exactly one shared opacity connection"
                    )
                run_record.update(
                    _record_run_result(planner, plan, output_root=output_root)
                )
                run_record["opacity_connection"] = connections[-1]
                stage_runs = [item for item in manifest["runs"] if item["stage"] == plan.stage]
                if all(item["status"] == "complete" for item in stage_runs):
                    manifest["stage_summary"][str(plan.stage)]["status"] = "complete"
            except Exception as exc:
                run_record["status"] = "failed"
                run_record["error"] = f"{type(exc).__name__}: {exc}"
                manifest["stage_summary"][str(plan.stage)]["status"] = "failed"
                manifest["opacity_connections"] = connections
                _json_write(manifest_path, manifest)
                raise
            manifest["opacity_connections"] = connections
            _json_write(manifest_path, manifest)
    finally:
        jdi.opannection = original_opannection

    manifest["worker_execution_status"] = "complete"
    _json_write(manifest_path, manifest)
    print(
        json.dumps(
            {"manifest": str(manifest_path), "stage_summary": manifest["stage_summary"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
