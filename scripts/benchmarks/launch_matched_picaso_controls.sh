#!/usr/bin/env bash
# Run a frozen PICASO control with the common molecular and CIA inputs.
set -euo pipefail
export PATH=/usr/local/shared/slurm/bin:/usr/local/bin:/usr/bin:/bin

repo="${1:?ROBERT checkout}"
archive="${2:?October benchmark root}"
project="${3:?forward benchmark project with shared inputs}"
output="${4:?new output directory}"
revision="${5:?verified source commit}"
stage="${6:?forward stage}"
cells="${7:?pressure cells}"
pilot="${8:-}"
[[ "$cells" == 40 || "$cells" == 80 || "$cells" == 160 ]]
read -r actual_revision < "$repo/.git/HEAD"
[[ "$actual_revision" == "$revision" ]]
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export picaso_refdata=/mnt/users/jaketaylor/picaso-v41-official-20260929/reference
export PICASO_REFERENCE="$picaso_refdata"
export PICASO_EXPECTED_PYTHON=/mnt/users/jaketaylor/stage9-environments-picaso41-20260929/robert-stage9-picaso-v4/bin/python
export PYTHONPATH="$repo/src"
export MPLCONFIGDIR="$project/cache/picaso-stage-$stage-$cells/matplotlib"
export NUMBA_CACHE_DIR="$project/cache/picaso-stage-$stage-$cells/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
cia_root=/mnt/users/jaketaylor/ROBERT-opacity/pRT-ExoMol-R1000/input_data
native_database=/mnt/users/jaketaylor/ROBERT-stage9-picaso41-corrected-20261005/reference/picaso/resortrebin
shared_database="$project/line-only/picaso-shared-database"
frozen="$archive/source/staged_code"
data="$archive/stage1-8/data"

if [[ -n "$pilot" ]]; then
    "$PICASO_EXPECTED_PYTHON" - "$pilot" "$stage" "$project/line-only/robert.json" <<'PY'
import json
from pathlib import Path
import sys

pilot, raw_stage, reference = sys.argv[1:]
root = Path(pilot)
stage = int(raw_stage)
expected = json.loads(Path(reference).read_text())["shared_line_opacity_sha256"]
if stage in (2, 3):
    report = json.loads((root / "matched_stage2_to_3_picaso.json").read_text())
    case = report["stages"][f"stage_{stage}"]["40_cells"]
    if stage == 2:
        cases = case["cases"]
        coverage = (
            len(cases) == case["case_count"] == 12
            and sum(row["supported"] for row in cases) == case["supported_case_count"] > 0
            and all(
                row["supported"]
                or row.get("unsupported_reason") == "picaso_sh4_zero_layer_optical_depth"
                for row in cases
            )
        )
    else:
        coverage = (case["case_count"], case["supported_case_count"]) == (8, 6)
    valid = (
        report["status"] == "complete"
        and report["picaso_version"] == "4.1"
        and report["shared_inputs"]["line_source_sha256"] == expected
        and coverage
        and (root / f"stage_{stage}/40_cells.npz").stat().st_size > 0
    )
else:
    report = json.loads((root / "run_manifest.json").read_text())
    runs = report["runs"]
    valid = (
        report["worker_execution_status"] == "complete"
        and report["shared_line_opacity_sha256"] == expected
        and report["stage_summary"][raw_stage]["status"] == "complete"
        and bool(runs)
        and all(
            run["pressure_cells"] == 40
            and run["finite_case_count"] == run["case_count"]
            and (root / run["output_path_relative"]).stat().st_size > 0
            for run in runs
        )
    )
if not valid:
    raise ValueError(f"Stage {stage} 40-layer pilot did not pass")
PY
fi

case "$stage" in
  2|3)
    exec "$PICASO_EXPECTED_PYTHON" "$repo/scripts/benchmarks/run_matched_stage2_to_3_picaso.py" \
      --frozen-source "$frozen" --common-contract "$data/common_contract.json" \
      --shared-paths "$project/shared-ktable-paths.json" --common-cia-root "$cia_root" \
      --picaso-native-database "$native_database" --picaso-shared-database "$shared_database" \
      --reuse-shared-database --stages "$stage" --resolutions "$cells" --output "$output" --run
    ;;
  4|5|6|7|8)
    cloud="$archive/stage1-8/reference/cloud"
    exec "$PICASO_EXPECTED_PYTHON" "$repo/scripts/benchmarks/run_matched_stage4_to_8_picaso.py" \
      --frozen-source "$frozen" --data-root "$data" --output-root "$output" \
      --stages "$stage" --resolutions "$cells" --shared-paths "$project/shared-ktable-paths.json" \
      --cia-root "$cia_root" --picaso-database "$shared_database" --picaso-reference "$picaso_refdata" \
      --stage7-cloud-contract "$cloud/shared_physical_contract.npz" \
      --stage7-cloud-output "$cloud/picaso_virga_independent_output.npz"
    ;;
  *) exit 2 ;;
esac
