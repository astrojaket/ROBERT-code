#!/usr/bin/env python3
"""Run a Stage 9 retrieval with the matched molecular-opacity forward contracts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np

from run_shared_ktable_emission import (
    CANONICAL_SHA256,
    make_prt_forward,
    restrict_comparison_bins,
)
from run_stage9_replay import (
    COMMON_CONTRACT_HASH,
    REPOSITORY,
    RUNNER,
    checkout_revision,
    load_frozen_support,
    sha256,
)

PRIORITY_RUN = "clear_inverted__inj-picaso__ret-robert__030ppm__mean"


def forward_product(directory, framework, scenario, mode, wavelength, *, cia):
    path = directory / f"{framework}.npz"
    metadata = json.loads(path.with_suffix(".json").read_text())
    if (
        metadata["framework"] != framework
        or metadata["cia"] != cia
        or metadata["gas_rayleigh"]
    ):
        raise ValueError(f"Unexpected forward setup in {path}")
    if metadata["shared_line_opacity_sha256"] != CANONICAL_SHA256:
        raise ValueError(f"Unexpected ExoMol source files in {path}")
    if mode not in metadata["scenarios"][scenario]:
        raise ValueError(f"No verified {mode} {scenario} output in {path}")
    start, stop = metadata["common_bin_range"]
    if not 0 <= start < stop <= wavelength.size:
        raise ValueError(f"Invalid comparison bin range in {path}")
    wavelength = wavelength[start:stop]
    with np.load(path, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(wavelength, arrays["wavelength_micron"])
        depth = arrays[f"{mode}_{scenario}_depth"]
    if depth.shape != wavelength.shape or not np.all(np.isfinite(depth)):
        raise ValueError(f"Invalid injection in {path}")
    if np.any(depth[(wavelength >= 0.6) & (wavelength <= 12.0)] < 0.0):
        raise ValueError(f"Negative eclipse depth in the benchmark range: {path}")
    return depth, sha256(path), metadata


def make_forward(
    native, retriever, common, scenario, mode, shared_paths, picaso_database, cia_tables
):
    if retriever == "petitradtrans":
        line_root = (
            Path(os.environ["STAGE9_PRT_INPUT_DATA"]) / "opacities/lines/correlated_k"
        )
        for gas, source in shared_paths.items():
            actual = sorted((line_root / gas).glob("*/*.h5"))
            if len(actual) != 1 or actual[0].resolve() != source:
                raise ValueError(
                    f"petitRADTRANS could select a different file for {gas}"
                )
        return make_prt_forward(native, common, scenario, cia=bool(cia_tables))
    if mode == "native":
        forward = native.RobertNativeForward(common, scenario)
        forward.cia_tables.clear()
        from dataclasses import replace

        pressure = forward.pressure
        for name, provider in forward.providers.items():
            updated = replace(
                provider, interpolation="log_pressure_temperature_log_k_clip"
            )
            forward.providers[name] = updated
            forward.prepared_species[name] = updated.prepare(
                forward.prepared.spectral_grid, pressure, species=(name,)
            )
        return forward
    from shared_ktables import load_shared_ktables, make_robert_native_forward

    bundle = load_shared_ktables(shared_paths)
    if dict(bundle.source_sha256) != CANONICAL_SHA256:
        raise ValueError("Shared retrieval tables differ from the forward benchmark")
    if retriever == "robert":
        return make_robert_native_forward(
            common, scenario, bundle, cia_tables=cia_tables
        )

    from picaso_shared_ktables import make_picaso_shared_forward

    forward = make_picaso_shared_forward(common, scenario, bundle, picaso_database)
    if cia_tables:
        from shared_cia import install_picaso_cia

        install_picaso_cia(forward, cia_tables)
    return forward


def write_predictive(path, **arrays):
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_source", type=Path)
    parser.add_argument("archived_run", type=Path)
    parser.add_argument("forward_products", type=Path)
    parser.add_argument("shared_paths", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", required=True, choices=("native", "shared"))
    parser.add_argument("--common-cia", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    frozen = args.frozen_source.resolve(strict=True)
    output = args.output.resolve()
    if output.is_relative_to(frozen.parent.parent):
        raise ValueError("Write the retrieval into a new, isolated project")
    load_frozen_support(frozen)
    sys.path.insert(0, str(REPOSITORY / "examples/benchmarks"))
    import emission_intercomparison_v2_stage_9_native as native

    archived_worker = runpy.run_path(str(frozen / RUNNER))
    run = json.loads(args.archived_run.read_text())
    archived_worker["_validate_run"](run)
    if args.mode == "native" and run["run_id"] != PRIORITY_RUN:
        parser.error(
            "The native line-only control is defined for the priority 30 ppm case"
        )
    if args.mode == "native" and args.common_cia:
        parser.error("Use the line-only controls for the native-table comparison")
    common_path = Path(run["common_contract"])
    if sha256(common_path) != COMMON_CONTRACT_HASH:
        raise ValueError("The common atmosphere contract differs from the benchmark")
    common = native.load_common_contract(common_path)
    spectral = common["spectral_contract"]
    wavelength = np.asarray(spectral["r100_centers_micron"], dtype=float)
    injector = run["injector"]
    retriever = run["retriever"]
    scenario = run["scenario"]
    products = args.forward_products.resolve(strict=True)
    depth, injection_hash, injection_metadata = forward_product(
        products, injector, scenario, args.mode, wavelength, cia=args.common_cia
    )
    # Require the corresponding forward check for the retriever as well.
    _, _, retrieval_metadata = forward_product(
        products, retriever, scenario, args.mode, wavelength, cia=args.common_cia
    )
    for key in (
        "robert_git_commit",
        "shared_line_opacity_sha256",
        "shared_cia_sha256",
        "common_bin_range",
    ):
        if injection_metadata.get(key) != retrieval_metadata.get(key):
            raise ValueError(
                f"The injector and retriever forward runs disagree on {key}"
            )
    forward_revision = injection_metadata["robert_git_commit"]
    start, stop = injection_metadata["common_bin_range"]
    wavelength = wavelength[start:stop]
    paths = {
        gas: Path(path).resolve(strict=True)
        for gas, path in json.loads(args.shared_paths.read_text()).items()
    }
    if set(paths) != set(CANONICAL_SHA256):
        raise ValueError("The same four molecular tables are required")
    picaso_database = products.parent / "line-only/picaso-shared-database"
    if not picaso_database.is_dir():
        raise ValueError(
            "The matched PICASO forward run did not produce its ExoMol database"
        )
    settings = {
        name: value for name, value in run["sampler"].items() if name != "engine"
    }
    if settings["max_iter"] != 0:
        raise ValueError("Stage 9 runs must use MultiNest convergence")
    revision = checkout_revision()
    if args.validate_only:
        print(f"Verified {run['run_id']} {args.mode} at {revision}", flush=True)
        return

    from mpi4py import MPI
    from robert_exoplanets import Observation
    from robert_exoplanets.retrieval import (
        RetrievalParameter,
        RetrievalParameterSet,
        RetrievalProblem,
        UniformPrior,
        run_retrieval,
    )

    communicator = MPI.COMM_WORLD
    rank = communicator.Get_rank()
    if communicator.Get_size() != settings["mpi_nprocs"]:
        raise RuntimeError("Launch the full Stage 9 communicator")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            raise RuntimeError(f"Set {variable}=1 for every rank")
    if rank == 0:
        print(f"Starting {run['run_id']} {args.mode} at {revision}", flush=True)
    indices_path = output / "matched_posterior.npz"
    if indices_path.exists():
        if rank == 0:
            print(f"Completed posterior already available: {indices_path}", flush=True)
        return

    uncertainty = np.full_like(depth, run["noise_ppm"] * 1e-6)
    observation = Observation.from_arrays(
        wavelength,
        depth,
        uncertainty,
        wavelength_unit="micron",
        flux_unit="eclipse_depth",
        observable="eclipse_depth",
        instrument="stage9-r100",
    )
    definitions = archived_worker["parameter_definitions"](scenario)
    cia_tables, cia_hashes = {}, {}
    if args.common_cia:
        from shared_cia import load_common_cia

        cia_input = load_common_cia(Path(os.environ["STAGE9_PRT_INPUT_DATA"]))
        cia_tables = cia_input["tables"]
        cia_hashes = {
            pair: source["sha256"] for pair, source in cia_input["identifiers"].items()
        }
        if cia_hashes != injection_metadata.get("shared_cia_sha256"):
            raise ValueError(
                "CIA in the retrieval differs from the shared forward model"
            )
    forward = make_forward(
        native,
        retriever,
        common,
        scenario,
        args.mode,
        paths,
        picaso_database,
        cia_tables,
    )
    restrict_comparison_bins(forward, start, stop)
    opacity_inputs = (
        CANONICAL_SHA256
        if args.mode == "shared"
        else {gas: item["sha256"] for gas, item in forward.line_source_metadata.items()}
    )
    problem = RetrievalProblem(
        name=f"{run['run_id']}__{args.mode}_{'common_cia' if cia_tables else 'line_only'}",
        observation=observation,
        parameters=RetrievalParameterSet(
            tuple(
                RetrievalParameter(
                    item.name,
                    UniformPrior(item.lower, item.upper),
                    label=item.label,
                    unit=item.unit,
                )
                for item in definitions
            )
        ),
        forward_model=forward.spectrum,
        invalid_loglike=-1e100,
        metadata={
            "source_commit": revision,
            "forward_commit": forward_revision,
            "opacity_mode": args.mode,
            "injection_products_sha256": injection_hash,
            "collision_induced_absorption": "shared" if cia_tables else "disabled",
            "gas_rayleigh": "disabled",
            "likelihood_uncertainty_ppm": str(run["noise_ppm"]),
        },
        opacity_identifiers={**opacity_inputs, **cia_hashes},
    )
    result = run_retrieval(
        problem,
        method="multinest",
        output_dir=output,
        seed=run["sampler_seed"],
        **settings,
    )
    if not result.converged:
        raise RuntimeError("MultiNest did not report convergence")
    names = tuple(result.parameter_names)
    if rank == 0:
        with np.load(output / "result_arrays.npz", allow_pickle=False) as saved:
            samples = np.asarray(saved["samples"], dtype=float)
            weights = np.asarray(saved["weights"], dtype=float)
        generator = np.random.default_rng(run["sampler_seed"] + 1)
        draw_indices = generator.choice(
            len(samples), size=100, replace=True, p=weights / weights.sum()
        )
        selected = samples[draw_indices]
    else:
        selected, draw_indices = None, None
    selected = communicator.bcast(selected, root=0)
    spectra = archived_worker["_distributed_posterior_spectra"](
        names, selected, forward, communicator
    )
    temperatures = archived_worker["_distributed_posterior_temperatures"](
        names, selected, common, scenario, communicator
    )
    if rank == 0:
        if spectra is None or not np.all(np.isfinite(spectra)):
            raise RuntimeError("Posterior spectral draws contain non-finite values")
        if temperatures is None:
            raise RuntimeError("Posterior temperature draws are missing")
        gas_names, chemistry = archived_worker["_posterior_chemistry"](names, selected)
        truth = {item.name: item.truth for item in definitions}
        pressure = np.asarray(forward.pressure.centers)
        cloud_tau = []
        for row in selected:
            state = native.atmospheric_state(
                common, scenario, dict(zip(names, row, strict=True))
            )
            tau = native.power_law_cloud_tau(
                forward.pressure.edges,
                np.array([5.0]),
                optical_depth_at_reference=state.cloud_tau_5um,
                cloud_top_pressure_bar=state.cloud_top_pressure_bar,
                extinction_slope=0.0,
            )
            cloud_tau.append(np.cumsum(tau[:, 0]))
        write_predictive(
            indices_path,
            wavelength_micron=wavelength,
            observed_depth=depth,
            uncertainty=uncertainty,
            spectral_draws=spectra,
            parameter_draws=selected,
            parameter_names=np.asarray(names),
            truth=np.asarray([truth[name] for name in names]),
            draw_indices=draw_indices,
            temperature_draws=temperatures,
            pressure_bar=pressure,
            gas_names=np.asarray(gas_names),
            vmr_draws=chemistry,
            cloud_cumulative_tau_5um_draws=np.asarray(cloud_tau),
        )
        print(
            f"Converged. Saved 100 matched posterior draws in {indices_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
