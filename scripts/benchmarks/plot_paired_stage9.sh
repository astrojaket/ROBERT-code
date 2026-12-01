#!/usr/bin/env bash
# Plot the two requested 30 ppm runs after both have saved converged posteriors.
set -euo pipefail
export PATH=/usr/local/shared/slurm/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

repo="${1:?ROBERT checkout}"
project="${2:?paired retrieval project}"
revision="${3:?verified source commit}"
read -r actual_revision < "$repo/.git/HEAD"
[[ "$actual_revision" == "$revision" ]]
relative=runs/robert/clear_inverted/clear_inverted__inj-picaso__ret-robert__030ppm__mean
native="$project/native/$relative"
shared="$project/shared/$relative"
for run in "$native" "$shared"; do
    [[ -s "$run/result_arrays.npz" && -s "$run/matched_posterior.npz" && -s "$run/result.json" ]]
done
export MPLCONFIGDIR="$project/cache/plots/matplotlib"
export XDG_CACHE_HOME="$project/cache/plots"
mkdir -p "$MPLCONFIGDIR"
python=/mnt/users/jaketaylor/stage9-environments-picaso41-20260929/robert-stage9/bin/python
exec "$python" "$repo/scripts/benchmarks/plot_paired_co_recovery.py" \
    --native-run "$native" --shared-run "$shared" --output-dir "$project/figures"
