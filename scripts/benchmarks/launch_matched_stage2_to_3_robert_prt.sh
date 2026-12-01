#!/usr/bin/env bash
# Run the archived early emission controls with exact shared opacity sources.
set -euo pipefail
export PATH=/usr/local/shared/slurm/bin:/usr/local/bin:/usr/bin:/bin

repo="${1:?ROBERT checkout}"
frozen="${2:?October source checkout}"
paths="${3:?shared molecular input paths}"
output="${4:?new output directory}"
revision="${5:?verified source commit}"
cells="${6:?pressure cells}"
[[ "$cells" == 40 || "$cells" == 80 || "$cells" == 160 ]]
read -r actual_revision < "$repo/.git/HEAD"
[[ "$actual_revision" == "$revision" ]]
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export STAGE9_PRT_INPUT_DATA=/mnt/users/jaketaylor/ROBERT-opacity/pRT-ExoMol-R1000/input_data
environments=/mnt/users/jaketaylor/stage9-environments-picaso41-20260929
robert_python="$environments/robert-stage9/bin/python"
export STAGE9_PRT_PYTHON="$environments/robert-stage9-petitradtrans-3.4.0/bin/python"
export PYTHONPATH="$repo/src"

"$robert_python" "$repo/scripts/benchmarks/run_matched_stage2_to_3_robert.py" \
  --frozen-source "$frozen" --shared-tables-json "$paths" \
  --cia-root "$STAGE9_PRT_INPUT_DATA" --output-dir "$output" --cells "$cells"
mkdir "$output/petitradtrans"
for stage in 2 3; do
    stage_directory="$output/stage${stage}_${cells}_cells"
    [[ -s "$stage_directory/manifest.json" && -s "$stage_directory/contract.npz" ]]
    "$STAGE9_PRT_PYTHON" "$frozen/examples/run_emission_intercomparison_v2_stage_${stage}_external.py" \
      petitradtrans_native "$stage_directory/contract.npz" \
      "$output/petitradtrans/stage${stage}_${cells}_cells.npz" \
      --prt-input-data "$STAGE9_PRT_INPUT_DATA"
    [[ -s "$output/petitradtrans/stage${stage}_${cells}_cells.npz" ]]
done
