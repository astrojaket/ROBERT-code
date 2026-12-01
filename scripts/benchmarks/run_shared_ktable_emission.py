#!/usr/bin/env python3
"""Compare native and shared line tables with fixed atmospheres and native solvers."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np

from replay_native_emission import SCENARIOS
from run_stage9_replay import (
    COMMON_CONTRACT_HASH,
    REPOSITORY,
    checkout_revision,
    load_frozen_support,
    sha256,
)


CANONICAL_SHA256 = {
    "H2O": "adf7aef2769ce4c652130d682e36d302e789df78da6ac96c2f55a5c204e47757",
    "CO": "02e2ce9366e65617f06abc53733a2f71991ef5397f004d2582d9299afaf58172",
    "CO2": "88f93904d3fd1fd4af4f6e5848371a850d212196f3ac0f550e06553f5970786d",
    "CH4": "5bfcfd23b94cb961f8ffd609a6c06f0508c6a1940e001787426da2914ec246d6",
}


def make_prt_forward(native, common, scenario, *, cia=False):
    """Keep the Stage 9 petitRADTRANS transfer and select the common CIA pairs."""
    from petitRADTRANS.radtrans import Radtrans

    forward = native.PetitRadtransNativeForward.__new__(
        native.PetitRadtransNativeForward
    )
    native.NativeForward.__init__(forward, common, scenario)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    root = Path(os.environ["STAGE9_PRT_INPUT_DATA"]).resolve(strict=True)
    forward.atmosphere = Radtrans(
        pressures=forward.pressure.centers,
        wavelength_boundaries=np.array([0.3, 12.1]),
        line_species=list(native.PRT_LINE_SPECIES.values()),
        gas_continuum_contributors=list(native.PRT_CIA_SPECIES.values()) if cia else [],
        rayleigh_species=[],
        cloud_species=[],
        scattering_in_emission=forward.scenario.cloud == "grey_isotropic_scattering",
        anisotropic_cloud_scattering=False,
        emission_angle_grid=np.vstack((0.5 * (nodes + 1.0), 0.5 * weights)),
        path_input_data=str(root),
    )
    forward.line_species_by_molecule = dict(native.PRT_LINE_SPECIES)
    return forward


def common_complete_bins(spectral, shared_edges):
    """Select entire archived R=100 bins inside the shared opacity support."""
    if shared_edges is None:
        raise ValueError("Shared tables must declare spectral-bin boundaries")
    target_edges = np.asarray(spectral["r100_edges_micron"], dtype=float)
    lower = 1.0e4 / np.max(shared_edges)
    upper = 1.0e4 / np.min(shared_edges)
    start = int(np.searchsorted(target_edges, lower, side="left"))
    stop = int(np.searchsorted(target_edges, upper, side="right")) - 1
    if not 0 <= start < stop < target_edges.size:
        raise ValueError("Shared opacities do not cover complete comparison bins")
    return start, stop


def restrict_comparison_bins(forward, start, stop):
    """Use matching data, stellar flux and wavelength boundaries in every code."""
    forward.r100_centers = forward.r100_centers[start:stop]
    forward.r100_edges = forward.r100_edges[start : stop + 1]
    forward.stellar_r100 = forward.stellar_r100[start:stop]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_source", type=Path)
    parser.add_argument("stage9_archive", type=Path)
    parser.add_argument("framework", choices=("robert", "picaso", "petitradtrans"))
    parser.add_argument(
        "shared_paths",
        type=Path,
        help="JSON object mapping the four gases to HDF paths",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--picaso-shared-database", type=Path)
    parser.add_argument(
        "--reuse-picaso-database",
        action="store_true",
        help="Use an already verified converted database for a retry",
    )
    parser.add_argument(
        "--common-cia",
        action="store_true",
        help="Use the shared H2-H2 and H2-He CIA files in every code",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    archive = args.stage9_archive.resolve(strict=True)
    if output.is_relative_to(archive.parent):
        raise ValueError("The October archive is read-only")
    common_path = archive / "contracts/common_contract.json"
    if sha256(common_path) != COMMON_CONTRACT_HASH:
        raise ValueError("The benchmark common contract differs from October")

    load_frozen_support(args.frozen_source.resolve(strict=True))
    sys.path.insert(0, str(REPOSITORY / "examples/benchmarks"))
    import emission_intercomparison_v2_stage_9_native as native
    from shared_ktables import load_shared_ktables, make_robert_native_forward

    common = native.load_common_contract(common_path)
    paths = {
        name: Path(path).resolve(strict=True)
        for name, path in json.loads(args.shared_paths.read_text()).items()
    }
    bundle = load_shared_ktables(paths)
    if dict(bundle.source_sha256) != CANONICAL_SHA256:
        raise ValueError(
            "Shared opacity bytes differ from the October ExoMol pRT tables"
        )
    bin_range = common_complete_bins(
        common["spectral_contract"], bundle.wavenumber_edges_cm_inverse
    )
    cia_tables, cia_sources = {}, {}
    if args.common_cia:
        from shared_cia import load_common_cia

        cia_input = load_common_cia(Path(os.environ["STAGE9_PRT_INPUT_DATA"]))
        cia_tables, cia_sources = cia_input["tables"], cia_input["identifiers"]
    report = {
        "framework": args.framework,
        "framework_version": importlib.metadata.version(args.framework)
        if args.framework != "robert"
        else None,
        "robert_git_commit": checkout_revision(),
        "shared_line_opacity_sha256": dict(bundle.source_sha256),
        "shared_opacity_axes_sha256": bundle.common_axes_sha256,
        "common_bin_range": list(bin_range),
        "cia": args.common_cia,
        "shared_cia_sha256": {
            pair: source["sha256"] for pair, source in cia_sources.items()
        },
        "shared_cia_sources": cia_sources,
        "gas_rayleigh": False,
        "co_perturbation": "uniform across all cells, +/-0.1 dex",
        "scenarios": {},
    }
    expected_versions = {"picaso": "4.1", "petitradtrans": "3.4.0"}
    if (
        args.framework in expected_versions
        and report["framework_version"] != expected_versions[args.framework]
    ):
        raise RuntimeError(
            f"Unexpected {args.framework} version {report['framework_version']}"
        )
    if args.framework == "picaso":
        from picaso_shared_ktables import (
            make_picaso_native_line_only_forward,
            make_picaso_shared_forward,
            write_picaso_resortrebin_database,
        )

        if args.picaso_shared_database is None:
            parser.error("PICASO requires an isolated shared database directory")
        database = args.picaso_shared_database.resolve()
        if database.is_relative_to(archive.parent):
            raise ValueError("The shared database must be outside the October archive")
        if args.common_cia or args.reuse_picaso_database:
            if not database.is_dir():
                raise ValueError(
                    "Complete and verify the PICASO molecular database before reusing it"
                )
            import h5py

            for gas, expected in CANONICAL_SHA256.items():
                with h5py.File(database / f"{gas}_1460.hdf5", "r") as source:
                    if source.attrs["robert_source_sha256"] != expected:
                        raise ValueError(f"Converted PICASO source differs for {gas}")
        else:
            write_picaso_resortrebin_database(bundle, database)
    arrays = {}
    picaso_forwards = {}
    for scenario in SCENARIOS:
        truth = native.truth_parameters(common, scenario)
        perturbed_low = {**truth, "log10_vmr_CO": truth["log10_vmr_CO"] - 0.1}
        perturbed_high = {**truth, "log10_vmr_CO": truth["log10_vmr_CO"] + 0.1}
        report["scenarios"][scenario] = {}
        for mode in ("shared",) if args.common_cia else ("native", "shared"):
            if (
                args.framework == "petitradtrans"
                and mode == "shared"
                and not args.common_cia
            ):
                for key in ("depth", "co_response"):
                    arrays[f"shared_{scenario}_{key}"] = arrays[
                        f"native_{scenario}_{key}"
                    ]
                report["scenarios"][scenario][mode] = report["scenarios"][scenario][
                    "native"
                ].copy()
                continue
            if args.framework == "petitradtrans":
                forward = make_prt_forward(
                    native, common, scenario, cia=args.common_cia
                )
            elif args.framework == "picaso":
                if mode not in picaso_forwards:
                    forward = (
                        make_picaso_native_line_only_forward(
                            common,
                            scenario,
                            Path(os.environ["STAGE9_PICASO_CK_DIRECTORY"]),
                        )
                        if mode == "native"
                        else make_picaso_shared_forward(
                            common, scenario, bundle, database
                        )
                    )
                    if args.common_cia:
                        from shared_cia import install_picaso_cia

                        install_picaso_cia(forward, cia_tables)
                    picaso_forwards[mode] = forward
                else:
                    # These cases share the pressure and opacity grids. Reuse the
                    # loaded database and let native_flux build each atmosphere.
                    forward = picaso_forwards[mode]
                    forward.scenario = native.scenario_by_name(scenario)
            elif mode == "shared":
                forward = make_robert_native_forward(
                    common, scenario, bundle, cia_tables=cia_tables
                )
            else:
                forward = native.RobertNativeForward(common, scenario)
                forward.cia_tables.clear()
            if forward.r100_centers.size == len(
                common["spectral_contract"]["r100_centers_micron"]
            ):
                restrict_comparison_bins(forward, *bin_range)
            low = forward.eclipse_depth(perturbed_low)
            high = forward.eclipse_depth(perturbed_high)
            depth = forward.eclipse_depth(truth)
            selection = (forward.r100_centers >= 0.6) & (forward.r100_centers <= 12.0)
            if not np.all(np.isfinite((low, high, depth))) or np.any(
                depth[selection] < 0
            ):
                raise RuntimeError(
                    f"{args.framework} {scenario} {mode} returned unphysical eclipse depths"
                )
            arrays["wavelength_micron"] = forward.r100_centers
            arrays["bin_edges_micron"] = forward.r100_edges
            arrays[f"{mode}_{scenario}_depth"] = depth
            arrays[f"{mode}_{scenario}_co_response"] = (high - low) / 0.2
            report["scenarios"][scenario][mode] = {
                "binning": forward.native_binning_method,
                "comparison_bins": int(np.count_nonzero(selection)),
            }
            print(
                f"{args.framework} {scenario} {mode}: {report['scenarios'][scenario][mode]}",
                flush=True,
            )
            del forward
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
