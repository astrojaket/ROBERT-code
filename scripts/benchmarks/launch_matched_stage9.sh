#!/usr/bin/env bash
# Launch one matched-opacity retrieval with the existing Stage 9 MPICH setup.
set -euo pipefail
export PATH=/usr/local/shared/slurm/bin:/usr/local/bin:/usr/bin:/bin

repo="${1:?ROBERT checkout}"
archive="${2:?October benchmark root}"
project="${3:?new project root}"
mode="${4:?native or shared}"
retriever="${5:?retrieval framework}"
archived_run="${6:?relative archived run path}"
revision="${7:?verified source commit}"
forward_project="${8:?validated shared forward project}"
forward_set="${9:?line-only or common-cia}"
extra=()
case "$forward_set" in
  common-cia) extra+=(--common-cia) ;;
  line-only) ;;
  *) exit 2 ;;
esac
read -r actual_revision < "$repo/.git/HEAD"
[[ "$actual_revision" == "$revision" ]]
case "$retriever" in
  robert) environment=robert-stage9 ;;
  picaso) environment=robert-stage9-picaso-v4 ;;
  petitradtrans) environment=robert-stage9-petitradtrans-3.4.0 ;;
  *) exit 2 ;;
esac
export STAGE9_CLUSTER=glamdring
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export picaso_refdata=/mnt/users/jaketaylor/picaso-v41-official-20260929/reference
export STAGE9_PRT_INPUT_DATA=/mnt/users/jaketaylor/ROBERT-opacity/pRT-ExoMol-R1000/input_data
export ROBERT_EXOMOL_KTA_DIR=/mnt/users/jaketaylor/ktables_exomol/R1000
export STAGE9_CIA_INPUT_DATA=/mnt/users/jaketaylor/ROBERT-stage9/reference/petitradtrans/input_data
export MPLCONFIGDIR="$project/cache/$retriever/matplotlib" NUMBA_CACHE_DIR="$project/cache/$retriever/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
environment_prefix="/mnt/users/jaketaylor/stage9-environments-picaso41-20260929/$environment"
frozen="$archive/source/staged_code"
for framework in robert picaso petitradtrans; do
    [[ -s "$forward_project/$forward_set/$framework.npz" && -s "$forward_project/$forward_set/$framework.json" ]]
done
arguments=(
  "$frozen" "$archive/stage9/$archived_run" "$forward_project/$forward_set"
  "$forward_project/shared-ktable-paths.json" "$project/$mode/${archived_run%/run.json}"
  --mode "$mode" "${extra[@]}"
)
# A wrapper-level successful exit is insufficient. Check the scientific
# products before launching any MultiNest ranks.
"$environment_prefix/bin/python" "$repo/scripts/benchmarks/run_matched_stage9.py" "${arguments[@]}" --validate-only
exec "$frozen/scripts/launch_emission_intercomparison_v2_stage_9_mpi.sh" \
  "$environment_prefix" 12 "$environment_prefix/bin/python" "$repo/scripts/benchmarks/run_matched_stage9.py" \
  "${arguments[@]}"
