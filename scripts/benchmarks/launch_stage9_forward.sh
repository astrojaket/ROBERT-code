#!/usr/bin/env bash
# Evaluate a native solver on the common Stage 9 comparison bins.
set -euo pipefail
export PATH=/usr/local/shared/slurm/bin:/usr/local/bin:/usr/bin:/bin

repo="${1:?ROBERT checkout}"
archive="${2:?October archive}"
project="${3:?new benchmark project}"
framework="${4:?forward framework}"
revision="${5:?verified source commit}"
forward_set="${6:?line-only or common-cia}"
case "$forward_set" in
    line-only) extra=(--reuse-picaso-database) ;;
    common-cia) extra=(--common-cia) ;;
    *) exit 2 ;;
esac
read -r actual < "$repo/.git/HEAD"
[[ "$actual" == "$revision" ]]
case "$framework" in
    robert) environment=robert-stage9 ;;
    picaso) environment=robert-stage9-picaso-v4 ;;
    petitradtrans) environment=robert-stage9-petitradtrans-3.4.0 ;;
    *) exit 2 ;;
esac
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
export picaso_refdata=/mnt/users/jaketaylor/picaso-v41-official-20260929/reference
export STAGE9_PRT_INPUT_DATA=/mnt/users/jaketaylor/ROBERT-opacity/pRT-ExoMol-R1000/input_data
export STAGE9_PICASO_CK_DIRECTORY=/mnt/users/jaketaylor/ROBERT-stage9-picaso41-corrected-20261005/reference/picaso/resortrebin
export STAGE9_CIA_INPUT_DATA=/mnt/users/jaketaylor/ROBERT-stage9/reference/petitradtrans/input_data
export ROBERT_EXOMOL_KTA_DIR=/mnt/users/jaketaylor/ktables_exomol/R1000
export MPLCONFIGDIR="$project/cache/$forward_set-$framework/matplotlib" NUMBA_CACHE_DIR="$project/cache/$forward_set-$framework/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
python="/mnt/users/jaketaylor/stage9-environments-picaso41-20260929/$environment/bin/python"
exec "$python" "$repo/scripts/benchmarks/run_shared_ktable_emission.py" \
  "$archive/source/staged_code" "$archive/stage9" "$framework" "$project/shared-ktable-paths.json" \
  "$project/$forward_set/$framework.npz" \
  --picaso-shared-database "$project/line-only/picaso-shared-database" "${extra[@]}"
