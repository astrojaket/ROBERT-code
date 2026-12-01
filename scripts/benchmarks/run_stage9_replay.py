#!/usr/bin/env python3
"""Replay an October Stage 9 retrieval with a pinned ROBERT checkout."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import runpy
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
FROZEN_HASHES = {
    "examples/run_emission_intercomparison_v2_stage_9_retrieval.py": "7c9211073874bdaacada97cb78b541a0dd58b1b2e2d3d12f5a204bea592d30f4",
    "examples/emission_intercomparison_v2_stage_9_native.py": "66d6cb08a2ced97bbf000fd2ecbe8d4b4970d8eb22944971afc22c918129e86c",
    "examples/robert_exomol_opacity_adapter.py": "ac86687f54a9e9e139f4fbaddc85c1f1f1fd1dc41a928157feccb627c78730b2",
    "examples/picaso41_public_api.py": "3e3e40c9f2a24fdb64283c5f73fb5c145df0f269efb0bdc9f8c531ddf135f053",
    "src/robert_exoplanets/diagnostics/emission_intercomparison_v2.py": "83757b0da229f738481bb103d49a14c8f4dbc901d6d44873a92f67e0881a99be",
    "src/robert_exoplanets/diagnostics/emission_intercomparison_v2_stage_7.py": "6098c964be5d70205448df9cf0e141bc7744f5ddd4d8c015b23db99bebe42d20",
    "src/robert_exoplanets/diagnostics/emission_intercomparison_v2_stage_9.py": "67f94938a2a0be1fd7ad8001f609912f443a3b5bd1bc229c7cf76313e8daed28",
}
RUNNER = "examples/run_emission_intercomparison_v2_stage_9_retrieval.py"
COMMON_CONTRACT_HASH = (
    "243e3e55c8d794bc44c12666e201aebe77eb33b0c4b42e2a5e14b34b8d129a4f"
)
INJECTOR_ARCHIVE_HASHES = {
    "picaso": "a753bdfa8331d2647acb23f1022f898648a499fa3f1d6c4476c326aad19c0bd7",
    "petitradtrans": "ad57b95da06485befab9ca7cfe72e3ce5a4b5f610d934199a25d25da4e19b610",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checkout_revision(repository: Path = REPOSITORY) -> str:
    """Get the checked-out revision on compute nodes that lack Git."""
    git = repository / ".git"
    revision = (git / "HEAD").read_text().strip()
    if revision.startswith("ref: refs/heads/"):
        revision = (git / revision.removeprefix("ref: ")).read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError(f"No detached revision or loose branch ref in {git}")
    return revision


def load_frozen_support(frozen: Path) -> None:
    """Use current ROBERT modules and only frozen benchmark support modules."""
    for relative_path, expected in FROZEN_HASHES.items():
        if sha256(frozen / relative_path) != expected:
            raise ValueError(f"Frozen benchmark file hash differs: {relative_path}")
    sys.path[:0] = [str(REPOSITORY / "src"), str(frozen / "examples")]
    import robert_exoplanets
    from robert_exoplanets import diagnostics

    if (
        not Path(robert_exoplanets.__file__)
        .resolve()
        .is_relative_to(REPOSITORY / "src")
    ):
        raise RuntimeError("ROBERT did not import from the selected release checkout")
    diagnostics.__path__.append(str(frozen / "src/robert_exoplanets/diagnostics"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_source", type=Path)
    parser.add_argument("run_config", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    frozen = args.frozen_source.resolve(strict=True)
    config = args.run_config.resolve(strict=True)
    run = json.loads(config.read_text())
    project_root = Path(run["project_root"]).resolve()
    if (
        not config.is_relative_to(project_root)
        or Path(run["run_directory"]).resolve() != config.parent
    ):
        raise ValueError(
            "The run config and output must share the isolated run directory"
        )
    if not config.parent.is_relative_to(project_root / "runs"):
        raise ValueError(
            "The run directory must be within the new project's runs directory"
        )
    if project_root.is_relative_to(frozen.parent.parent):
        raise ValueError("The October archive is read-only for this replay")
    if sha256(Path(run["common_contract"])) != COMMON_CONTRACT_HASH:
        raise ValueError("The replay common contract differs from October")
    if (
        sha256(Path(run["injection_product"]))
        != INJECTOR_ARCHIVE_HASHES[run["injector"]]
    ):
        raise ValueError("The replay injection differs from October")

    load_frozen_support(frozen)
    worker = runpy.run_path(str(frozen / RUNNER))
    worker["_validate_run"](run)
    if args.validate_only:
        print(f"Validated {run['run_id']} at {checkout_revision()}")
        return
    print(f"Stage 9 replay source {checkout_revision()}", flush=True)
    sys.argv = [str(frozen / RUNNER), str(config)]
    worker["main"]()


if __name__ == "__main__":
    main()
