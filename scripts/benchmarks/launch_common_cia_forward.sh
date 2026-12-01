#!/usr/bin/env bash
# Evaluate a native solver with the four common line tables and both CIA pairs.
set -euo pipefail
export PATH=/usr/local/shared/slurm/bin:/usr/local/bin:/usr/bin:/bin

repo="${1:?ROBERT checkout}"
archive="${2:?October archive}"
project="${3:?new benchmark project}"
framework="${4:?forward framework}"
revision="${5:?verified source commit}"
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
export MPLCONFIGDIR="$project/cache/common-cia-$framework/matplotlib" NUMBA_CACHE_DIR="$project/cache/common-cia-$framework/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
python="/mnt/users/jaketaylor/stage9-environments-picaso41-20260929/$environment/bin/python"
exec "$python" "$repo/scripts/benchmarks/run_shared_ktable_emission.py" \
  "$archive/source/staged_code" "$archive/stage9" "$framework" "$project/shared-ktable-paths.json" \
  "$project/common-cia/$framework.npz" \
  --picaso-shared-database "$project/line-only/picaso-shared-database" --common-cia
