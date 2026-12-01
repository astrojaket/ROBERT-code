#!/usr/bin/env bash
# Submit validated matched-opacity configurations through the Redwood wrapper.
set -euo pipefail
export PATH=/usr/local/shared/slurm/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

archive="${1:?October benchmark root}"
project="${2:?new retrieval project root}"
phase="${3:?paired or matrix}"
forward_project="${4:?validated shared forward project}"
dependency="${5:-}"
[[ "$phase" == paired || "$phase" == matrix ]]
forward_set=line-only
extra=()
after=()
if [[ -n "$dependency" ]]; then
    [[ "$dependency" =~ ^[0-9]+(:[0-9]+)*$ ]]
    after=(--runafter "$dependency")
fi
if [[ "$phase" == matrix ]]; then
    forward_set=common-cia
    extra+=(--common-cia)
fi
repo="$(cd "$(dirname "$0")/../.." && pwd)"
revision="$(git -C "$repo" rev-parse HEAD)"
[[ "$(cat "$repo/.git/HEAD")" == "$revision" ]]
[[ -z "$(git -C "$repo" status --porcelain)" ]]
python=/mnt/users/jaketaylor/stage9-environments-picaso41-20260929/robert-stage9/bin/python
frozen="$archive/source/staged_code"
source_launcher="$repo/scripts/benchmarks/launch_matched_stage9.sh"
run_index="$archive/stage9/run_index.json"
priority="clear_inverted__inj-picaso__ret-robert__030ppm__mean"
mkdir -p "$project/logs"
exec 9>>"$project/submissions.tsv"
flock -n 9
launcher="$project/launch-$revision.sh"
if [[ -e "$launcher" ]]; then
    cmp -s "$source_launcher" "$launcher"
else
    install -m 700 "$source_launcher" "$launcher"
fi

read -r -d '' plan_code <<'PY' || :
import json
import sys

index, phase, priority = sys.argv[1:]
rows = json.load(open(index))
if len(rows) != 72 or len({row["run_id"] for row in rows}) != 72:
    raise ValueError("The archive does not have 72 distinct Stage 9 cases")
if phase == "paired":
    row, = [row for row in rows if row["run_id"] == priority]
    planned = [(row, "native"), (row, "shared")]
else:
    planned = [(row, "shared") for row in rows]
for row, mode in planned:
    relative = row["run_config"]
    if relative != f'runs/{row["retriever"]}/{row["scenario"]}/{row["run_id"]}/run.json':
        raise ValueError(f"Unexpected run path {relative}")
    print(mode, row["run_id"], row["retriever"], relative, sep="\t")
PY
plan="$("$python" -c "$plan_code" "$run_index" "$phase" "$priority")"
[[ -d "$forward_project/line-only/picaso-shared-database" ]]
if [[ -z "$dependency" ]]; then
    for framework in robert picaso petitradtrans; do
        [[ -s "$forward_project/$forward_set/$framework.npz" && -s "$forward_project/$forward_set/$framework.json" ]]
    done
    while IFS=$'\t' read -r mode run_id retriever relative; do
        [[ -n "$run_id" ]]
        if awk -F '\t' -v mode="$mode" -v run="$run_id" '$1==mode && $2==run {found=1} END {exit !found}' "$project/submissions.tsv"; then
            continue
        fi
        "$python" "$repo/scripts/benchmarks/run_matched_stage9.py" \
          "$frozen" "$archive/stage9/$relative" "$forward_project/$forward_set" \
          "$forward_project/shared-ktable-paths.json" "$project/$mode/${relative%/run.json}" --mode "$mode" --validate-only "${extra[@]}"
    done <<< "$plan"
fi
while IFS=$'\t' read -r mode run_id retriever relative; do
    if awk -F '\t' -v mode="$mode" -v run="$run_id" '$1==mode && $2==run {found=1} END {exit !found}' "$project/submissions.tsv"; then
        continue
    fi
    case "$retriever" in robert) memory=16 ;; picaso|petitradtrans) memory=8 ;; esac
    result=$(/usr/local/shared/bin/addqueue --sbatch -q redwood -r -s -n 1x12 -m "$memory" -t 48:00:00 "${after[@]}" \
      -c "ROBERT $mode $run_id" -o "$project/logs/$mode-$run_id-%j.out" \
      "$launcher" "$repo" "$archive" "$project" "$mode" "$retriever" "$relative" "$revision" "$forward_project" "$forward_set")
    job=$(sed -n 's/^Submitted batch job \([0-9][0-9]*\)$/\1/p' <<< "$result")
    [[ "$job" =~ ^[0-9]+$ ]] || { printf '%s\n' "$result" >&2; exit 1; }
    printf '%s\t%s\t%s\t%s\n' "$mode" "$run_id" "$job" "$revision" | tee -a "$project/submissions.tsv"
done <<< "$plan"
