#!/usr/bin/env python3
"""Replay the four benchmark spectra from native correlated-k inputs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage9_replay import (
    COMMON_CONTRACT_HASH,
    checkout_revision,
    load_frozen_support,
    sha256,
)


SCENARIOS = (
    "clear_non_inverted",
    "clear_inverted",
    "grey_absorbing_non_inverted",
    "grey_scattering_non_inverted",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_source", type=Path)
    parser.add_argument("stage9_archive", type=Path)
    parser.add_argument("framework", choices=("robert", "picaso", "petitradtrans"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    archive = args.stage9_archive.resolve(strict=True)
    output = args.output.resolve()
    if output.is_relative_to(archive.parent):
        raise ValueError("The October archive is read-only for this replay")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    common_path = archive / "contracts/common_contract.json"
    if sha256(common_path) != COMMON_CONTRACT_HASH:
        raise ValueError("The replay common contract differs from October")
    load_frozen_support(args.frozen_source.resolve(strict=True))
    from emission_intercomparison_v2_stage_9_native import (
        build_native_forward,
        load_common_contract,
        truth_parameters,
    )

    version = (
        importlib.metadata.version(args.framework)
        if args.framework != "robert"
        else None
    )
    expected = {"picaso": "4.1", "petitradtrans": "3.4.0"}.get(args.framework)
    if expected and version != expected:
        raise RuntimeError(f"Expected {args.framework} {expected}, found {version}")
    revision = checkout_revision()
    report = {
        "framework": args.framework,
        "framework_version": version,
        "robert_git_commit": revision,
        "common_contract_sha256": COMMON_CONTRACT_HASH,
        "opacity_mode": "archived_native",
        "scenarios": {},
    }
    arrays = {}
    common = load_common_contract(common_path)
    for scenario in SCENARIOS:
        start = perf_counter()
        forward = build_native_forward(args.framework, common, scenario)
        truth = truth_parameters(common, scenario)
        depth = forward.eclipse_depth(truth)
        if depth.shape != forward.r100_centers.shape or not np.all(np.isfinite(depth)):
            raise RuntimeError(f"Invalid {args.framework} spectrum for {scenario}")
        reference_path = (
            archive / "injections" / args.framework / scenario / "native_mean.npz"
        )
        with np.load(reference_path, allow_pickle=False) as reference:
            np.testing.assert_array_equal(
                reference["wavelength_micron"], forward.r100_centers
            )
            archived_depth = reference["eclipse_depth"]
        mask = (forward.r100_centers >= 0.6) & (forward.r100_centers <= 12.0)
        if np.any(depth[mask] < 0):
            raise RuntimeError(
                f"Negative {args.framework} eclipse depth within the comparison range"
            )
        difference = (depth[mask] - archived_depth[mask]) * 1e6
        arrays["wavelength_micron"] = forward.r100_centers
        arrays[f"{scenario}_eclipse_depth"] = depth
        arrays[f"{scenario}_archive_depth"] = archived_depth
        arrays[f"{scenario}_native_wavelength_micron"] = forward.last_native_wavelength
        arrays[f"{scenario}_native_flux_w_m2_m"] = forward.last_native_flux
        report["scenarios"][scenario] = {
            "archive_injection_sha256": sha256(reference_path),
            "native_binning_method": forward.native_binning_method,
            "comparison_bins": int(mask.sum()),
            "rms_ppm": float(np.sqrt(np.mean(difference**2))),
            "max_abs_ppm": float(np.max(np.abs(difference))),
            "seconds": perf_counter() - start,
        }
        print(scenario, report["scenarios"][scenario], flush=True)
        del forward
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
