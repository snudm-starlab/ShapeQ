#!/usr/bin/env bash
# Phase D-1 gen-side sweep: regenerate synthetic data per row, then fine-tune.
#
# Each row of the grid produces a NEW gen_run (different L_SHAPE) and a matching
# ft_run on top of the discovered best operating point (d_zero=12). This is the
# expensive sweep because gen takes ~hours per row.
#
# Defaults come from devops/config.env. Just run:
#     bash devops/run_cifar100_gen_sweep.sh
# Override GPU/grid/d_zero inline:
#     GPU_ID=1 GRID_FILE=devops/cifar100_gen_grid_lshape.tsv FT_D_ZERO=12 \
#       bash devops/run_cifar100_gen_sweep.sh
#
# Outputs:
#   devops/runs/gen_<model>_<row_name>_<sweep_ts>_row<NN>_<row_name>/    (gen)
#   devops/runs/ft_<model>_<sweep_ts>_row<NN>_<row_name>_ft/             (ft)
#   devops/runs/gensweep_<sweep_ts>/results.csv                           (summary)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${SCRIPT_DIR}/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/config.env"
fi

GRID_FILE="${GRID_FILE:-${SCRIPT_DIR}/cifar100_gen_grid_lshape.tsv}"
FT_D_ZERO="${FT_D_ZERO:-12}"

if [[ -z "${DATA_PATH:-}" || "${DATA_PATH}" == /path/to/* ]]; then
  echo "DATA_PATH not set to a real path. Edit ${SCRIPT_DIR}/config.env." >&2
  exit 1
fi

if [[ ! -f "${GRID_FILE}" ]]; then
  echo "Grid file not found: ${GRID_FILE}" >&2
  exit 1
fi

SWEEP_TS="${SWEEP_TS:-$(date +%m_%d_%H_%M_%S)}"
SWEEP_OUT="${SCRIPT_DIR}/runs/gensweep_${SWEEP_TS}"
mkdir -p "${SWEEP_OUT}"

RESULTS_CSV="${SWEEP_OUT}/results.csv"
echo "row_idx,run_name,start_kst,gen_status,ft_status,l_shape,d_zero,best_top1,gen_dir,ft_dir" \
  > "${RESULTS_CSV}"

echo "[gensweep] grid_file = ${GRID_FILE}"
echo "[gensweep] ft d_zero = ${FT_D_ZERO}"
echo "[gensweep] gpu       = ${GPU_ID:-0}"
echo "[gensweep] sweep_out = ${SWEEP_OUT}"

row_idx=0
while IFS=$'\t' read -r run_name l_shape _rest; do
  if [[ -z "${run_name// }" || "${run_name:0:1}" == "#" ]]; then
    continue
  fi
  row_idx=$((row_idx + 1))
  start_kst="$(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S')"

  echo
  echo "[gensweep] === row ${row_idx}: ${run_name} ==="
  echo "[gensweep]   L_SHAPE=${l_shape}  -> ft d_zero=${FT_D_ZERO}"

  row_tag="$(printf 'row%02d_%s' "${row_idx}" "${run_name}")"
  gen_ts="${SWEEP_TS}_${row_tag}"
  gen_dir="${SCRIPT_DIR}/runs/gen_${MODEL}_${run_name}_${gen_ts}"

  # --- Generation ---
  set +e
  RUN_TAG="${run_name}" \
  RUN_TS="${gen_ts}" \
  L_SHAPE="${l_shape}" \
    bash "${SCRIPT_DIR}/run_cifar100_gen_baseline.sh"
  gen_status=$?
  set -e

  if [[ ${gen_status} -ne 0 || ! -d "${gen_dir}" ]]; then
    echo "[gensweep] gen FAILED for ${run_name} (status=${gen_status}, dir=${gen_dir})"
    echo "${row_idx},${run_name},${start_kst},FAIL(${gen_status}),SKIP,${l_shape},${FT_D_ZERO},NA,${gen_dir},NA" \
      >> "${RESULTS_CSV}"
    continue
  fi

  # --- Fine-tune at d_zero=${FT_D_ZERO} ---
  ft_ts="${gen_ts}_ft"
  ft_dir="${SCRIPT_DIR}/runs/ft_${MODEL}_${ft_ts}"

  set +e
  GEN_RUN_DIR="${gen_dir}" \
  RUN_TS_FT="${ft_ts}" \
  D_ZERO="${FT_D_ZERO}" \
    bash "${SCRIPT_DIR}/run_cifar100_finetune.sh"
  ft_status=$?
  set -e

  best_top1="NA"
  if [[ -f "${ft_dir}/best_top1.txt" ]]; then
    best_top1="$(cat "${ft_dir}/best_top1.txt")"
  fi

  ft_status_str="OK"
  [[ ${ft_status} -ne 0 ]] && ft_status_str="FAIL(${ft_status})"

  echo "${row_idx},${run_name},${start_kst},OK,${ft_status_str},${l_shape},${FT_D_ZERO},${best_top1},${gen_dir},${ft_dir}" \
    >> "${RESULTS_CSV}"
  echo "[gensweep] row ${row_idx} (${run_name}) done -> top1=${best_top1}"
done < "${GRID_FILE}"

echo
echo "[gensweep] all rows done."
echo "[gensweep] results: ${RESULTS_CSV}"
echo
echo "Leaderboard:"
printf "  %-3s %-12s %-7s %-8s %-6s\n" "rnk" "name" "top1" "L_SHAPE" "d_zero"
tail -n +2 "${RESULTS_CSV}" \
  | awk -F, '$8 != "NA"' \
  | sort -t, -k8,8gr \
  | awk -F, 'BEGIN{rnk=0} {rnk++; printf "  %-3d %-12s %-7s %-8s %-6s\n", rnk, $2, $8, $6, $7}'
