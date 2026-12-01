#!/usr/bin/env python3
"""Prepare or verify isolated copies of two frozen Stage 9 retrieval configs.

This tool prepares files only. It does not submit jobs or start retrievals.
The source archive remains read-only. Each generated job wrapper starts the
current replay worker through the archived Stage 9 Hydra MPI launcher.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import tempfile
from typing import Any


RUN_SPECS = (
    {
        "run_id": "clear_inverted__inj-picaso__ret-robert__030ppm__mean",
        "injector": "picaso",
    },
    {
        "run_id": "clear_inverted__inj-petitradtrans__ret-robert__030ppm__mean",
        "injector": "petitradtrans",
    },
)
RUN_SUBDIR = Path("runs") / "robert" / "clear_inverted"
HYDRA_LAUNCHER_RELATIVE = Path(
    "scripts/launch_emission_intercomparison_v2_stage_9_mpi.sh"
)
WORKER_RELATIVE = Path("scripts/benchmarks/run_stage9_replay.py")
THREAD_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "HDF5_USE_FILE_LOCKING": "FALSE",
}
PASSTHROUGH_ENVIRONMENT = (
    "STAGE9_ENVIRONMENT_PARENT",
    "STAGE9_PICASO_REFDATA",
    "STAGE9_PICASO_CK_DIRECTORY",
    "STAGE9_PRT_INPUT_DATA",
    "STAGE9_CIA_INPUT_DATA",
    "ROBERT_CIA_INPUT_DATA",
    "ROBERT_EXOMOL_KTA_DIR",
    "STAGE9_PRT_PYTHON",
)


class ReplayPreparationError(RuntimeError):
    """Raised when the frozen inputs or isolated output path fail validation."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayPreparationError(f"cannot read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReplayPreparationError(f"expected a JSON object in {path}")
    return value


def _path_from_archive_reference(reference: str, marker: str, archive_root: Path) -> Path:
    """Map a frozen cluster path to the matching file in the local archive."""
    parts = PurePosixPath(reference).parts
    try:
        marker_index = parts.index(marker)
    except ValueError as exc:
        raise ReplayPreparationError(
            f"archive reference does not contain expected {marker!r} segment: {reference}"
        ) from exc
    relative = Path(*parts[marker_index:])
    if ".." in relative.parts:
        raise ReplayPreparationError(f"unsafe archive reference: {reference}")
    return archive_root / relative


def _parse_exports(path: Path) -> dict[str, str]:
    """Read literal ``export KEY=value`` lines without executing the script."""
    values: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped.startswith("export "):
            continue
        try:
            tokens = shlex.split(stripped, comments=False, posix=True)
        except ValueError as exc:
            raise ReplayPreparationError(
                f"cannot parse export in {path}:{line_number}: {exc}"
            ) from exc
        if len(tokens) != 2 or "=" not in tokens[1]:
            raise ReplayPreparationError(
                f"expected one literal export assignment in {path}:{line_number}"
            )
        key, value = tokens[1].split("=", 1)
        if key in values:
            raise ReplayPreparationError(f"duplicate export {key} in {path}")
        values[key] = value
    return values


def _require_expected_run(source: dict[str, Any], spec: dict[str, str], contract: dict[str, Any]) -> None:
    expected_fields = {
        "run_id": spec["run_id"],
        "scenario": "clear_inverted",
        "injector": spec["injector"],
        "retriever": "robert",
        "noise_id": "mean",
        "noise_ppm": 30,
        "control": "directed_cross_framework",
        "mpi_ranks": 12,
        "threads_per_rank": 1,
        "track": "track_b_native_retrieval",
    }
    for key, expected in expected_fields.items():
        if source.get(key) != expected:
            raise ReplayPreparationError(
                f"{spec['run_id']} has {key}={source.get(key)!r}; expected {expected!r}"
            )

    sampler = source.get("sampler")
    contract_sampler = contract.get("sampler")
    if not isinstance(sampler, dict) or not isinstance(contract_sampler, dict):
        raise ReplayPreparationError(f"{spec['run_id']} is missing sampler metadata")
    sampler_keys = (
        "engine",
        "evidence_tolerance",
        "importance_nested_sampling",
        "max_iter",
        "mpi_nprocs",
        "multimodal",
        "n_iter_before_update",
        "n_live_points",
        "resume",
        "sampling_efficiency",
        "verbose",
    )
    for key in sampler_keys:
        if sampler.get(key) != contract_sampler.get(key):
            raise ReplayPreparationError(
                f"{spec['run_id']} sampler.{key} differs from the frozen contract"
            )
    if sampler.get("n_live_points") != 400 or sampler.get("mpi_nprocs") != 12:
        raise ReplayPreparationError(f"{spec['run_id']} is not a 400-live, 12-rank row")
    if source.get("sampler_seed") is None:
        raise ReplayPreparationError(f"{spec['run_id']} has no frozen sampler seed")

    expected_parameters = contract.get("parameters_by_scenario", {}).get("clear_inverted")
    if not isinstance(expected_parameters, list) or source.get("parameters") != expected_parameters:
        raise ReplayPreparationError(
            f"{spec['run_id']} parameters do not match the frozen clear-inverted contract"
        )


def _load_source_case(
    archive_root: Path,
    spec: dict[str, str],
    stage_contract: dict[str, Any],
    common_contract_sha256: str,
) -> tuple[dict[str, Any], dict[str, str], Path, Path]:
    source_directory = archive_root / RUN_SUBDIR / spec["run_id"]
    source_config_path = source_directory / "run.json"
    source_launcher_path = source_directory / "slurm-launch.sh"
    source_config = _json(source_config_path)
    _require_expected_run(source_config, spec, stage_contract)

    contract_reference = source_config.get("frozen_contract")
    common_reference = source_config.get("common_contract")
    injection_reference = source_config.get("injection_product")
    if not all(isinstance(item, str) for item in (contract_reference, common_reference, injection_reference)):
        raise ReplayPreparationError(f"{spec['run_id']} has incomplete archive references")
    local_contract = _path_from_archive_reference(
        contract_reference, "contracts", archive_root
    )
    local_common = _path_from_archive_reference(common_reference, "contracts", archive_root)
    local_injection = _path_from_archive_reference(
        injection_reference, "injections", archive_root
    )
    expected_injection = Path("injections") / spec["injector"] / "clear_inverted" / "native_mean.npz"
    if local_injection != archive_root / expected_injection:
        raise ReplayPreparationError(
            f"{spec['run_id']} injection reference does not match {expected_injection}"
        )
    for input_path in (local_contract, local_common, local_injection):
        if not input_path.is_file():
            raise ReplayPreparationError(f"required frozen input is missing: {input_path}")
    if local_common.name != "common_contract.json" or local_contract.name != "stage_9_retrieval_contract.json":
        raise ReplayPreparationError(f"{spec['run_id']} contract references are unexpected")
    if _sha256(local_common) != common_contract_sha256:
        raise ReplayPreparationError("local common contract hash differs from the frozen Stage 9 contract")
    sidecar = local_injection.with_suffix(".sha256")
    if not sidecar.is_file():
        raise ReplayPreparationError(f"injection checksum sidecar is missing: {sidecar}")
    expected_hash = sidecar.read_text(encoding="ascii").strip().split()[0]
    if _sha256(local_injection) != expected_hash:
        raise ReplayPreparationError(f"injection checksum mismatch: {local_injection}")

    if not source_launcher_path.is_file():
        raise ReplayPreparationError(f"source launcher is missing: {source_launcher_path}")
    exports = _parse_exports(source_launcher_path)
    required_exports = {
        "STAGE9_RUN_CONFIG",
        "STAGE9_PROJECT_ROOT",
        "STAGE9_REPOSITORY",
        *PASSTHROUGH_ENVIRONMENT,
    }
    missing = sorted(required_exports - exports.keys())
    if missing:
        raise ReplayPreparationError(
            f"{source_launcher_path} is missing exports: {', '.join(missing)}"
        )
    if not exports["STAGE9_RUN_CONFIG"].endswith(f"/runs/robert/clear_inverted/{spec['run_id']}/run.json"):
        raise ReplayPreparationError(f"{spec['run_id']} launcher points to another run config")
    return source_config, exports, source_config_path, source_launcher_path


def _literal_export(key: str, value: str) -> str:
    return f"export {key}={shlex.quote(value)}"


def _launcher_text(
    *,
    run_config_path: Path,
    output_root: Path,
    replay_repository: Path,
    frozen_source_runtime: str,
    archived_exports: dict[str, str],
) -> str:
    environment: dict[str, str] = {
        "STAGE9_RUN_CONFIG": str(run_config_path),
        "STAGE9_PROJECT_ROOT": str(output_root),
        "STAGE9_REPOSITORY": str(replay_repository),
        "STAGE9_FROZEN_SOURCE": frozen_source_runtime,
        "STAGE9_REPLAY_REPOSITORY": str(replay_repository),
        "STAGE9_REPLAY_WORKER": str(replay_repository / WORKER_RELATIVE),
    }
    for key in PASSTHROUGH_ENVIRONMENT:
        environment[key] = archived_exports[key]

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
    ]
    lines.extend(_literal_export(key, value) for key, value in environment.items())
    lines.extend(
        (
            _literal_export("STAGE9_CLUSTER", "glamdring"),
            _literal_export("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
        )
    )
    lines.extend(
        _literal_export(key, value) for key, value in THREAD_ENVIRONMENT.items()
    )
    lines.extend(
        (
            'export PYTHONPATH="${STAGE9_REPLAY_REPOSITORY}/src${PYTHONPATH:+:${PYTHONPATH}}"',
            'export MPLCONFIGDIR="${STAGE9_PROJECT_ROOT}/cache/picaso/matplotlib"',
            'export NUMBA_CACHE_DIR="${STAGE9_PROJECT_ROOT}/cache/picaso/numba"',
            'export picaso_refdata="${STAGE9_PICASO_REFDATA}"',
            'mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"',
            'environment_prefix="${STAGE9_ENVIRONMENT_PARENT}/robert-stage9"',
            'hydra_launcher="${STAGE9_FROZEN_SOURCE}/scripts/launch_emission_intercomparison_v2_stage_9_mpi.sh"',
            'exec "$hydra_launcher" "$environment_prefix" 12 "$environment_prefix/bin/python" \\',
            '  "$STAGE9_REPLAY_WORKER" "$STAGE9_FROZEN_SOURCE" "$STAGE9_RUN_CONFIG"',
            "",
        )
    )
    return "\n".join(lines)


def _expected_prepared_config(
    source: dict[str, Any], output_root: Path, run_id: str
) -> dict[str, Any]:
    expected = json.loads(json.dumps(source))
    expected["project_root"] = str(output_root)
    expected["run_directory"] = str(output_root / RUN_SUBDIR / run_id)
    return expected


def _archive_inputs(
    archive_root: Path,
) -> tuple[dict[str, Any], str]:
    contract_path = archive_root / "contracts/stage_9_retrieval_contract.json"
    common_path = archive_root / "contracts/common_contract.json"
    if not contract_path.is_file() or not common_path.is_file():
        raise ReplayPreparationError(
            f"archive must contain contracts: {contract_path} and {common_path}"
        )
    stage_contract = _json(contract_path)
    common_hash = _sha256(common_path)
    if stage_contract.get("common_contract_sha256") != common_hash:
        raise ReplayPreparationError("common contract hash does not match Stage 9 contract")
    if stage_contract.get("stage") != 9 or stage_contract.get("matrix", {}).get("retrieval_count") != 72:
        raise ReplayPreparationError("archive contract is not the frozen 72-run Stage 9 matrix")
    if stage_contract.get("matrix", {}).get("self_controls") != []:
        raise ReplayPreparationError("expected Stage 9 directed cross-framework matrix without self controls")
    return stage_contract, common_hash


def _resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path, Path, str]:
    if not args.archive_root.is_absolute() or not args.output_root.is_absolute():
        raise ReplayPreparationError("archive and output roots must be absolute paths")
    if not args.replay_repository.is_absolute():
        raise ReplayPreparationError("replay repository must be an absolute path")
    if args.frozen_source is not None and not args.frozen_source.is_absolute():
        raise ReplayPreparationError("frozen source must be an absolute path")
    archive_root = args.archive_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    replay_repository = args.replay_repository.expanduser().resolve()
    if not archive_root.is_dir():
        raise ReplayPreparationError(f"archive root is not a directory: {archive_root}")
    if not output_root.is_absolute() or not replay_repository.is_absolute():
        raise ReplayPreparationError("output and replay repository paths must be absolute")
    if output_root == archive_root or output_root in archive_root.parents or archive_root in output_root.parents:
        raise ReplayPreparationError("output root and frozen archive must be separate trees")
    _contract, _hash = _archive_inputs(archive_root)
    first_launcher = archive_root / RUN_SUBDIR / RUN_SPECS[0]["run_id"] / "slurm-launch.sh"
    original_exports = _parse_exports(first_launcher)
    if args.frozen_source is not None:
        frozen_source_path = args.frozen_source.expanduser().resolve()
    else:
        archived_runtime_source = Path(original_exports["STAGE9_REPOSITORY"])
        local_source_mirror = archive_root / "frozen-source"
        if (archived_runtime_source / HYDRA_LAUNCHER_RELATIVE).is_file():
            frozen_source_path = archived_runtime_source
        elif (local_source_mirror / HYDRA_LAUNCHER_RELATIVE).is_file():
            frozen_source_path = local_source_mirror.resolve()
        else:
            raise ReplayPreparationError(
                "cannot find the archived Hydra launcher at the original runtime path "
                f"or local mirror: {archived_runtime_source}"
            )
    if not frozen_source_path.is_absolute():
        raise ReplayPreparationError("frozen source path must be absolute")
    if not (frozen_source_path / HYDRA_LAUNCHER_RELATIVE).is_file():
        raise ReplayPreparationError(
            f"archived Hydra launcher is missing: {frozen_source_path / HYDRA_LAUNCHER_RELATIVE}"
        )
    return archive_root, output_root, replay_repository, str(frozen_source_path)


def prepare(args: argparse.Namespace) -> None:
    archive_root, output_root, replay_repository, frozen_source_runtime = _resolve_inputs(args)
    stage_contract, common_hash = _archive_inputs(archive_root)
    if output_root.exists() and any(output_root.iterdir()):
        raise ReplayPreparationError(
            f"output root is not empty; choose a new tree: {output_root}"
        )

    source_cases: list[tuple[dict[str, Any], dict[str, str], dict[str, Any], Path]] = []
    for spec in RUN_SPECS:
        source, exports, _source_config_path, _source_launcher_path = _load_source_case(
            archive_root, spec, stage_contract, common_hash
        )
        expected = _expected_prepared_config(source, output_root, spec["run_id"])
        source_cases.append((spec, exports, expected, Path(source["run_directory"])))

    output_root.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".stage9-replay-stage-", dir=output_root))
    staged_directories: list[tuple[Path, Path]] = []
    try:
        for spec, exports, prepared, _original_run_path in source_cases:
            staged_run = stage_dir / RUN_SUBDIR / spec["run_id"]
            staged_run.mkdir(parents=True)
            config_path = output_root / RUN_SUBDIR / spec["run_id"] / "run.json"
            target_launcher = _launcher_text(
                run_config_path=config_path,
                output_root=output_root,
                replay_repository=replay_repository,
                frozen_source_runtime=frozen_source_runtime,
                archived_exports=exports,
            )
            (staged_run / "run.json").write_text(
                json.dumps(prepared, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            launcher_path = staged_run / "replay-launch.sh"
            launcher_path.write_text(target_launcher, encoding="utf-8")
            launcher_path.chmod(0o750)
            final_run = output_root / RUN_SUBDIR / spec["run_id"]
            staged_directories.append((staged_run, final_run))

        conflicts = [str(final) for _, final in staged_directories if final.exists()]
        if conflicts:
            raise ReplayPreparationError(
                "refusing to replace existing run directories: " + ", ".join(conflicts)
            )
        for _, final in staged_directories:
            final.parent.mkdir(parents=True, exist_ok=True)
        for staged, final in staged_directories:
            os.replace(staged, final)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    verify(args)
    for spec in RUN_SPECS:
        path = output_root / RUN_SUBDIR / spec["run_id"]
        print(f"prepared: {path / 'run.json'}")
        print(f"launcher: {path / 'replay-launch.sh'}")


def verify(args: argparse.Namespace) -> None:
    archive_root, output_root, replay_repository, frozen_source_runtime = _resolve_inputs(args)
    stage_contract, common_hash = _archive_inputs(archive_root)
    if not output_root.is_dir():
        raise ReplayPreparationError(f"prepared output root is missing: {output_root}")
    for spec in RUN_SPECS:
        source, exports, _source_config_path, _source_launcher_path = _load_source_case(
            archive_root, spec, stage_contract, common_hash
        )
        run_directory = output_root / RUN_SUBDIR / spec["run_id"]
        config_path = run_directory / "run.json"
        launcher_path = run_directory / "replay-launch.sh"
        if not run_directory.is_dir() or not config_path.is_file() or not launcher_path.is_file():
            raise ReplayPreparationError(f"prepared case is incomplete: {run_directory}")
        prepared = _json(config_path)
        expected = _expected_prepared_config(source, output_root, spec["run_id"])
        if prepared != expected:
            raise ReplayPreparationError(f"prepared config differs from source except for run paths: {config_path}")
        expected_launcher = _launcher_text(
            run_config_path=config_path,
            output_root=output_root,
            replay_repository=replay_repository,
            frozen_source_runtime=frozen_source_runtime,
            archived_exports=exports,
        )
        if launcher_path.read_text(encoding="utf-8") != expected_launcher:
            raise ReplayPreparationError(f"prepared launcher differs from expected command: {launcher_path}")
        if not os.access(launcher_path, os.X_OK):
            raise ReplayPreparationError(f"prepared launcher is not executable: {launcher_path}")
        if "addqueue " in expected_launcher or "sbatch" in expected_launcher:
            raise ReplayPreparationError("a per-job addqueue run file must not submit another job")
    print(f"verified {len(RUN_SPECS)} isolated replay cases")
    print(f"source archive: {archive_root}")
    print(f"output root: {output_root}")


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--replay-repository",
        type=Path,
        required=True,
        help="absolute path to the current ROBERT checkout on the target host",
    )
    parser.add_argument(
        "--frozen-source",
        type=Path,
        help="target-host path to the original frozen source; defaults to the archived launcher value",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare", help="create two isolated run configs and launchers")
    _add_common_arguments(prepare_parser)
    verify_parser = subparsers.add_parser("verify", help="verify prepared configs and launchers")
    _add_common_arguments(verify_parser)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        if args.command == "prepare":
            prepare(args)
        else:
            verify(args)
    except (OSError, ReplayPreparationError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
