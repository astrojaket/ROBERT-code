#!/usr/bin/env python3
"""Replay frozen Stage 2 or 3 ROBERT controls with shared canonical pRT tables.

This runner keeps the archived Stage-2/3 atmosphere contracts and native
ROBERT forward routines. It replaces only their molecular-table loader with
the verified four-table pRT HDF bundle. Stage 3 also uses the two shared pRT
CIA files and keeps the frozen H2-H2/H2-He factorial selection.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from run_shared_ktable_emission import CANONICAL_SHA256
from run_stage9_replay import COMMON_CONTRACT_HASH, sha256

REPOSITORY = Path(__file__).resolve().parents[2]
FROZEN_STAGE_FILES = {
    "stage2": Path("examples/benchmark_emission_intercomparison_v2_stage_2.py"),
    "stage3": Path("examples/benchmark_emission_intercomparison_v2_stage_3.py"),
}
MOLECULAR_SPECIES = ("H2O", "CO", "CO2", "CH4")
LINE_LISTS = {
    "H2O": "1H2-16O__POKAZATEL",
    "CO": "12C-16O__Li2015",
    "CO2": "12C-16O2__UCL-4000",
    "CH4": "12C-1H4__YT34to10",
}


def _load_stage_module(frozen_source: Path, stage: str) -> Any:
    examples = frozen_source / "examples"
    source = examples / FROZEN_STAGE_FILES[stage].name
    if not source.is_file():
        raise FileNotFoundError(source)
    if str(examples) not in sys.path:
        sys.path.insert(0, str(examples))
    name = f"frozen_{stage}_benchmark"
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load frozen Stage {stage[-1]} module: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _register_frozen_contract_module(frozen_source: Path) -> None:
    """Load the archived contract module without replacing ROBERT's package."""

    import robert_exoplanets.diagnostics as diagnostics_package

    name = "robert_exoplanets.diagnostics.emission_intercomparison_v2"
    if name in sys.modules:
        return
    source = (
        frozen_source
        / "src/robert_exoplanets/diagnostics/emission_intercomparison_v2.py"
    )
    if not source.is_file():
        raise FileNotFoundError(source)
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load frozen contract module: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    setattr(diagnostics_package, "emission_intercomparison_v2", module)


def _load_shared_bundle(table_paths_json: Path) -> tuple[Any, dict[str, Any]]:
    from shared_ktables import load_shared_ktables

    payload = json.loads(table_paths_json.read_text())
    if not isinstance(payload, dict):
        raise ValueError("the shared-table JSON must map species names to HDF paths")
    paths = {str(name): Path(value).expanduser() for name, value in payload.items()}
    if set(paths) != set(MOLECULAR_SPECIES):
        raise ValueError(
            "shared-table JSON keys must be exactly " + ", ".join(MOLECULAR_SPECIES)
        )
    bundle = load_shared_ktables(paths, species=MOLECULAR_SPECIES)
    if dict(bundle.source_sha256) != CANONICAL_SHA256:
        raise ValueError("pRT HDF bytes differ from the four canonical tables")
    sources = {
        species: {
            "path": str(bundle.source_paths[species]),
            "sha256": str(bundle.source_sha256[species]),
            "source_format": "petitRADTRANS correlated-k HDF5",
            "line_list": LINE_LISTS[species],
            "kcoeff_unit": bundle.tables[species].unit,
            "pressure_bar": [
                float(bundle.tables[species].pressure_bar.min()),
                float(bundle.tables[species].pressure_bar.max()),
            ],
            "temperature_K": [
                float(bundle.tables[species].temperature_K.min()),
                float(bundle.tables[species].temperature_K.max()),
            ],
            "wavenumber_cm_inverse": [
                float(bundle.tables[species].wavenumber_cm_inverse.min()),
                float(bundle.tables[species].wavenumber_cm_inverse.max()),
            ],
            "g_ordinates": int(bundle.tables[species].g_weights.size),
        }
        for species in MOLECULAR_SPECIES
    }
    return bundle, sources


def _bind_shared_loader(
    module: Any, bundle: Any, source_metadata: dict[str, Any]
) -> None:
    def load_shared_molecular_tables(
        species_or_paths: Any, *, name: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        requested = tuple(str(value) for value in species_or_paths)
        if set(requested) != set(MOLECULAR_SPECIES):
            raise ValueError(
                f"{name} requested {requested!r}; expected the exact shared four-gas set"
            )
        return dict(bundle.tables), source_metadata

    module.load_molecular_tables = load_shared_molecular_tables


def _build_contract(module: Any, stage: str, n_cells: int) -> dict[str, np.ndarray]:
    if sha256(Path(module.COMMON_CONTRACT)) != COMMON_CONTRACT_HASH:
        raise ValueError("The Stage 2–3 common contract differs from the archive")
    common = module.load_version_2_common_contract(module.COMMON_CONTRACT)
    if stage == "stage2":
        contract = module.build_stage_2_contract(common, n_cells)
        if int(contract["stage"]) != 2:
            raise ValueError("frozen Stage-2 contract reported a different stage")
    else:
        contract = module.build_stage_3_contract(common, n_cells)
        if int(contract["stage"]) != 3:
            raise ValueError("frozen Stage-3 contract reported a different stage")
        expected = {(False, False), (True, False), (False, True), (True, True)}
        for profile in np.unique(contract["profile_name"]):
            selected = contract["profile_name"] == profile
            pairs = set(
                zip(
                    contract["include_h2_h2_cia"][selected].tolist(),
                    contract["include_h2_he_cia"][selected].tolist(),
                    strict=True,
                )
            )
            if pairs != expected:
                raise ValueError(
                    f"frozen Stage-3 CIA selection changed for {profile}: {pairs}"
                )
    return contract


def _rewrite_source_metadata(result: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if "metadata_json" not in result:
        raise ValueError("frozen ROBERT forward result has no metadata_json diagnostic")
    metadata = json.loads(str(result["metadata_json"]))
    metadata["opacity_source"] = (
        "canonical shared petitRADTRANS correlated-k HDF tables"
    )
    metadata["shared_hdf_sources"] = metadata.pop("exomol_kta_sources", {})
    result = dict(result)
    result["metadata_json"] = np.array(json.dumps(metadata, sort_keys=True))
    return result


def _run_stage(
    stage: str,
    module: Any,
    contract: dict[str, np.ndarray],
    bundle: Any,
    source_metadata: dict[str, Any],
    cia_payload: dict[str, Any] | None,
) -> dict[str, np.ndarray]:
    import robert_exoplanets

    if stage == "stage3" and cia_payload is None:
        raise ValueError("Stage 3 requires the shared H2-H2 and H2-He CIA tables")
    native_loader = module.load_molecular_tables
    _bind_shared_loader(module, bundle, source_metadata)
    native_provider = robert_exoplanets.CorrelatedKOpacityProvider

    def provider(tables, *, name, interpolation):
        if interpolation != "log_pressure_temperature_log_k":
            raise ValueError("Unexpected frozen ROBERT opacity interpolation")
        return native_provider(
            tables, name=name, interpolation="log_pressure_temperature_log_k_clip"
        )

    robert_exoplanets.CorrelatedKOpacityProvider = provider
    try:
        if stage == "stage2":
            result = module._run_robert_native(contract, dict(bundle.source_paths))
        else:
            cia_paths = {
                pair: Path(cia_payload["identifiers"][pair]["path"])
                for pair in ("H2-H2", "H2-He")
            }
            result = module._run_robert_native(contract, cia_paths)
    finally:
        robert_exoplanets.CorrelatedKOpacityProvider = native_provider
        module.load_molecular_tables = native_loader
    rewritten = _rewrite_source_metadata(result)
    metadata = json.loads(str(rewritten["metadata_json"]))
    metadata["shared_table_axes_sha256"] = str(bundle.common_axes_sha256)
    metadata["molecular_opacity_lookup"] = "endpoint hold in pressure and temperature"
    if cia_payload is not None and stage == "stage3":
        metadata["shared_cia_sources"] = cia_payload["identifiers"]
    rewritten["metadata_json"] = np.array(json.dumps(metadata, sort_keys=True))
    return rewritten


def _save_stage(
    output_dir: Path,
    stage: str,
    n_cells: int,
    contract: dict[str, np.ndarray],
    result: dict[str, np.ndarray],
    module: Any,
    bundle: Any,
    cia_payload: dict[str, Any] | None,
) -> Path:
    destination = output_dir / f"{stage}_{n_cells}_cells"
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    contract_path = destination / "contract.npz"
    result_path = destination / "robert_forward.npz"
    np.savez_compressed(contract_path, **contract)
    np.savez_compressed(result_path, **result)
    common_path = Path(module.COMMON_CONTRACT).resolve(strict=True)
    manifest = {
        "stage": int(contract["stage"]),
        "pressure_cells": n_cells,
        "case_ids": [str(value) for value in contract["case_id"]],
        "frozen_common_contract": {
            "path": str(common_path),
            "sha256": sha256(common_path),
        },
        "shared_molecular_tables": bundle.provenance(),
        "cia": None if cia_payload is None else cia_payload["identifiers"],
        "contract_file": contract_path.name,
        "contract_sha256": sha256(contract_path),
        "forward_file": result_path.name,
        "forward_sha256": sha256(result_path),
        "forward_diagnostics": sorted(result),
        "native_forward_mode": (
            "independent_molecule_correlated_k"
            if stage == "stage2"
            else "four_species_random_overlap_correlated_k_plus_selected_cia"
        ),
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-source", type=Path, required=True)
    parser.add_argument("--stage", choices=("stage2", "stage3", "both"), default="both")
    parser.add_argument("--cells", type=int, choices=(40, 80, 160), default=40)
    parser.add_argument(
        "--shared-tables-json",
        type=Path,
        help="JSON map in H2O, CO, CO2, CH4 order; values are canonical pRT HDF paths",
    )
    parser.add_argument(
        "--cia-root",
        type=Path,
        help="pRT input_data root for shared H2-H2 and H2-He CIA; required for Stage 3 runs",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build frozen contracts and validate selections without opacity evaluation or RT",
    )
    args = parser.parse_args()
    frozen_source = args.frozen_source.expanduser().resolve(strict=True)
    if not frozen_source.is_dir():
        raise NotADirectoryError(frozen_source)

    source_root = REPOSITORY / "examples/benchmarks"
    if str(REPOSITORY / "src") not in sys.path:
        sys.path.insert(0, str(REPOSITORY / "src"))
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

    _register_frozen_contract_module(frozen_source)
    stages = ("stage2", "stage3") if args.stage == "both" else (args.stage,)
    modules = {stage: _load_stage_module(frozen_source, stage) for stage in stages}
    contracts = {
        stage: _build_contract(module, stage, args.cells)
        for stage, module in modules.items()
    }
    summary: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        "cells": args.cells,
        "stages": {},
    }
    for stage, contract in contracts.items():
        summary["stages"][stage] = {
            "case_count": int(contract["case_id"].size),
            "contract_stage": int(contract["stage"]),
            "common_contract_sha256": sha256(
                Path(modules[stage].COMMON_CONTRACT).resolve(strict=True)
            ),
            "case_ids": [str(value) for value in contract["case_id"]],
        }

    bundle = None
    source_metadata: dict[str, Any] = {}
    if args.shared_tables_json is not None:
        bundle, source_metadata = _load_shared_bundle(
            args.shared_tables_json.expanduser().resolve(strict=True)
        )
        summary["shared_table_provenance"] = bundle.provenance()
    elif not args.dry_run:
        parser.error("--shared-tables-json is required unless --dry-run is used")
    else:
        summary["shared_table_validation"] = "skipped: dry run without HDF paths"

    cia_payload: dict[str, Any] | None = None
    if "stage3" in stages and args.cia_root is not None:
        from shared_cia import load_common_cia

        cia_payload = load_common_cia(args.cia_root.expanduser().resolve(strict=True))
        summary["cia_sources"] = cia_payload["identifiers"]
    elif "stage3" in stages and not args.dry_run:
        parser.error("--cia-root is required for Stage 3 forward runs")
    else:
        summary["cia_validation"] = (
            "skipped: dry run without CIA root" if "stage3" in stages else "not used"
        )

    if args.dry_run:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if bundle is None:
        raise RuntimeError("shared opacity tables were not loaded")
    if args.output_dir is None:
        parser.error("--output-dir is required for forward runs")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for stage, module in modules.items():
        result = _run_stage(
            stage,
            module,
            contracts[stage],
            bundle,
            source_metadata,
            cia_payload,
        )
        saved = _save_stage(
            output_dir,
            stage,
            args.cells,
            contracts[stage],
            result,
            module,
            bundle,
            cia_payload if stage == "stage3" else None,
        )
        print(f"saved {stage} control: {saved}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
