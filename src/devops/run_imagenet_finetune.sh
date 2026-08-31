#!/usr/bin/env bash
# ImageNet variant of run_cifar100_finetune.sh.
# Loads synthetic-pickle shards produced by run_imagenet_gen_baseline.sh and
# runs main_direct.py once. Records best Top1.
#
# Differences from the CIFAR finetune script:
#   - sources config_imagenet.env (not config.env)
#   - default GEN_RUN_DIR matches the most recent runs/gen_imagenet_*/ dir
#   - BITS selects the base hocon: 4 -> imagenet_4bit.hocon (default),
#                                  3 -> imagenet_3bit.hocon
#   - lr_S / nEpochs are substituted ONLY when explicitly set, so each bit-width
#     hocon keeps its own tuned schedule (4bit: lr_S=1e-4, 100ep;
#     3bit: lr_S=1e-6, 101ep) unless you override LR_S=/EPOCHS=.
#   - ImageNet-tuned loss weights (lambda_ce=0.5, lambda_cam=50) vs CIFAR (1.0/8).
#
# Defaults come from devops/config_imagenet.env. Point at the synthetic shards in
# any of these ways (priority order):
#   1) explicit prefixes (mirrors the gen baseline's "Next:" hint / IntraQ interface):
#        bash devops/run_imagenet_finetune.sh \
#          PICKLE_DATA_PREFIX=.../synq_pickles/shapeq_imagenet_resnet18_baseline_data_shard \
#          PICKLE_LABEL_PREFIX=.../synq_pickles/shapeq_imagenet_resnet18_baseline_label_shard
#   2) a specific generation run:  GEN_RUN_DIR=devops/runs/gen_imagenet_... bash ...
#   3) nothing -> picks the most recent devops/runs/gen_imagenet_*/ directory.
# Other overrides: BITS=3 / CONF_BASE=... to change the base config.
# Fast candidate screening (not a replacement for final QAT):
#   PROXY_QAT=1 PROXY_EPOCHS=15 PROXY_TRAIN_ITERS=200 bash ...
#
# Outputs (under devops/runs/ft_imagenet_<model>_<ts>/):
#   conf.hocon              - hocon with placeholders substituted
#   finetune.console.log    - full stdout
#   best_top1.txt           - parsed best Top1 (or NA)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_FILE="${CONFIG_FILE:-${SCRIPT_DIR}/config_imagenet.env}"
if [[ -f "${CONFIG_FILE}" ]]; then
  # shellcheck disable=SC1091
  source "${CONFIG_FILE}"
else
  echo "[ft] CONFIG_FILE not found: ${CONFIG_FILE}" >&2
  exit 1
fi

# Pickle inputs. Two ways to point at the synthetic shards (priority order):
#   1) PICKLE_DATA_PREFIX / PICKLE_LABEL_PREFIX set directly (full path up to but
#      NOT including the shard index, e.g. .../shapeq_imagenet_resnet18_baseline_data_shard).
#      This mirrors run_imagenet_gen_baseline.sh's "Next:" hint and IntraQ's interface.
#   2) Otherwise auto-discover the most recent runs/gen_imagenet_*/ and read its
#      run_meta.env (PICKLE_DIR / PICKLE_PREFIX) to derive the prefixes.
if [[ -n "${PICKLE_DATA_PREFIX:-}" || -n "${PICKLE_LABEL_PREFIX:-}" ]]; then
  GEN_DATA_PREFIX="${PICKLE_DATA_PREFIX:?Set PICKLE_LABEL_PREFIX too when using PICKLE_DATA_PREFIX}"
  GEN_LABEL_PREFIX="${PICKLE_LABEL_PREFIX:?Set PICKLE_DATA_PREFIX too when using PICKLE_LABEL_PREFIX}"
  if [[ "${GEN_DATA_PREFIX}" == /path/to/* || "${GEN_LABEL_PREFIX}" == /path/to/* ]]; then
    echo "PICKLE_DATA_PREFIX / PICKLE_LABEL_PREFIX still at placeholder." >&2
    exit 1
  fi
  echo "[ft] using explicit pickle prefixes"
  GEN_RUN_DIR="${GEN_RUN_DIR:-<explicit-pickle-prefixes>}"
else
  if [[ -z "${GEN_RUN_DIR:-}" ]]; then
    GEN_RUN_DIR="$(ls -dt "${SCRIPT_DIR}/runs/"gen_imagenet_*/ 2>/dev/null | head -n 1 || true)"
    GEN_RUN_DIR="${GEN_RUN_DIR%/}"
  fi
  if [[ -z "${GEN_RUN_DIR:-}" ]]; then
    # fall back to any gen_* run (e.g. if generated with a custom OUTPUT_ROOT)
    GEN_RUN_DIR="$(ls -dt "${SCRIPT_DIR}/runs/"gen_*/ 2>/dev/null | head -n 1 || true)"
    GEN_RUN_DIR="${GEN_RUN_DIR%/}"
  fi
  if [[ -z "${GEN_RUN_DIR:-}" || ! -d "${GEN_RUN_DIR}" ]]; then
    echo "No generation run found under ${SCRIPT_DIR}/runs/gen_imagenet_*." >&2
    echo "Run devops/run_imagenet_gen_baseline.sh first, set GEN_RUN_DIR=..., or" >&2
    echo "pass PICKLE_DATA_PREFIX=... PICKLE_LABEL_PREFIX=... directly." >&2
    exit 1
  fi
  echo "[ft] using GEN_RUN_DIR=${GEN_RUN_DIR}"
  if [[ -f "${GEN_RUN_DIR}/run_meta.env" ]]; then
    # shellcheck disable=SC1091
    source "${GEN_RUN_DIR}/run_meta.env"
  fi
  PICKLE_DIR="${PICKLE_DIR:?PICKLE_DIR not set in ${GEN_RUN_DIR}/run_meta.env}"
  PICKLE_PREFIX="${PICKLE_PREFIX:?PICKLE_PREFIX not set in ${GEN_RUN_DIR}/run_meta.env}"
  GEN_DATA_PREFIX="${PICKLE_DIR}/${PICKLE_PREFIX}_data_shard"
  GEN_LABEL_PREFIX="${PICKLE_DIR}/${PICKLE_PREFIX}_label_shard"
fi

if [[ -z "${DATA_PATH:-}" || "${DATA_PATH}" == /path/to/* ]]; then
  echo "DATA_PATH is not set to a real path (current: '${DATA_PATH:-}')." >&2
  echo "Edit ${CONFIG_FILE} and set DATA_PATH to the ImageNet root (with val/)." >&2
  exit 1
fi

# MODEL may come from run_meta.env (gen run); otherwise default to resnet18.
MODEL="${MODEL:-resnet18}"
GPU_ID="${GPU_ID:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

# Bit-width -> base hocon. CONF_BASE wins if set explicitly.
BITS="${BITS:-4}"
case "${BITS}" in
  3) DEFAULT_CONF="${SRC_ROOT}/config/imagenet_3bit.hocon" ;;
  4) DEFAULT_CONF="${SRC_ROOT}/config/imagenet_4bit.hocon" ;;
  *) echo "[ft] unsupported BITS=${BITS} (use 3 or 4)" >&2; exit 1 ;;
esac
CONF_BASE="${CONF_BASE:-${DEFAULT_CONF}}"

# ImageNet-tuned fine-tune loss weights (SynQ ImageNet recipe).
LAMBDA_CE="${LAMBDA_CE:-0.5}"
LAMBDA_CAM="${LAMBDA_CAM:-50}"
LAMBDA_PERT="${LAMBDA_PERT:-0.3}"
D_ZERO="${D_ZERO:-8}"
TAU_SELCE="${TAU_SELCE:-0.5}"

TEMPERATURE="${TEMPERATURE:-20}"
ALPHA="${ALPHA:-20}"
# lr_S / nEpochs: empty = keep the bit-width hocon's tuned value. Set to override.
LR_S="${LR_S:-}"
EPOCHS="${EPOCHS:-}"

# Proxy mode keeps the original four generator warm-up epochs, runs a short
# QAT phase, skips the redundant initial validation, and validates once at the
# end by default.  Full mode is unchanged when PROXY_QAT=0.
PROXY_QAT="${PROXY_QAT:-0}"
PROXY_EPOCHS="${PROXY_EPOCHS:-15}"
PROXY_TRAIN_ITERS="${PROXY_TRAIN_ITERS:-200}"
PROXY_EVAL_INTERVAL="${PROXY_EVAL_INTERVAL:-0}"
case "${PROXY_QAT}" in
  0) proxy_args=(); ft_mode="full" ;;
  1)
    if (( PROXY_EPOCHS < 6 || PROXY_TRAIN_ITERS <= 0 || PROXY_EVAL_INTERVAL < 0 )); then
      echo "Invalid proxy schedule: epochs>=6, train_iters>0, eval_interval>=0 required." >&2
      exit 2
    fi
    proxy_args=(
      --proxy_qat
      --proxy_epochs "${PROXY_EPOCHS}"
      --train_iters "${PROXY_TRAIN_ITERS}"
      --eval_interval "${PROXY_EVAL_INTERVAL}"
    )
    ft_mode="proxy"
    ;;
  *) echo "PROXY_QAT must be 0 or 1." >&2; exit 2 ;;
esac

RUN_TS_FT="${RUN_TS_FT:-$(date +%m_%d_%H_%M_%S)}"
FT_OUT="${SCRIPT_DIR}/runs/ft_${ft_mode}_imagenet_${MODEL}_${RUN_TS_FT}"
mkdir -p "${FT_OUT}"

shopt -s nullglob
gen_pickles=( "${GEN_DATA_PREFIX}"*.pickle )
shopt -u nullglob
if [[ ${#gen_pickles[@]} -eq 0 ]]; then
  echo "No pickles match: ${GEN_DATA_PREFIX}*.pickle" >&2
  echo "Check PICKLE_DATA_PREFIX, or re-run gen baseline / fix GEN_RUN_DIR." >&2
  exit 1
fi
echo "[ft] found ${#gen_pickles[@]} synthetic-data pickle shard(s)"

CONF_OUT="${FT_OUT}/conf.hocon"
sed_args=(
  -e "s|^model_name = .*|model_name = ${MODEL}|"
  -e "s|^generateDataPath = .*|generateDataPath = \"${GEN_DATA_PREFIX}\"|"
  -e "s|^generateLabelPath = .*|generateLabelPath = \"${GEN_LABEL_PREFIX}\"|"
  -e "s|^dataPath = .*|dataPath = \"${DATA_PATH}\"|"
  -e "s|^temperature = .*|temperature = ${TEMPERATURE}|"
  -e "s|^alpha = .*|alpha = ${ALPHA}|"
)
if [[ -n "${LR_S}" ]]; then
  sed_args+=( -e "s|^lr_S = .*|lr_S = ${LR_S}|" )
fi
if [[ -n "${EPOCHS}" && "${PROXY_QAT}" == "0" ]]; then
  sed_args+=( -e "s|^nEpochs = .*|nEpochs = ${EPOCHS}|" )
elif [[ -n "${EPOCHS}" ]]; then
  echo "[ft] EPOCHS=${EPOCHS} ignored in proxy mode; use PROXY_EPOCHS instead."
fi
sed "${sed_args[@]}" "${CONF_BASE}" > "${CONF_OUT}"

echo "[ft] model=${MODEL}  bits=${BITS}  conf=${CONF_OUT}"
echo "[ft] base_conf=${CONF_BASE}"
echo "[ft] lambda_ce=${LAMBDA_CE} lambda_cam=${LAMBDA_CAM} lambda_pert=${LAMBDA_PERT} d_zero=${D_ZERO} tau_selce=${TAU_SELCE}"
if [[ "${PROXY_QAT}" == "1" ]]; then
  echo "[ft] qat_mode=proxy epochs=${PROXY_EPOCHS} train_iters=${PROXY_TRAIN_ITERS} eval_interval=${PROXY_EVAL_INTERVAL}"
else
  echo "[ft] qat_mode=full (hocon schedule)"
fi
echo "[ft] data_path=${DATA_PATH}"
echo "[ft] gen_run=${GEN_RUN_DIR}"
echo "[ft] out=${FT_OUT}"

console_log="${FT_OUT}/finetune.console.log"
cd "${SRC_ROOT}"

set +e
CUDA_VISIBLE_DEVICES="${GPU_ID}" torchrun --nproc_per_node "${NPROC_PER_NODE}" main_direct.py \
  --conf_path "${CONF_OUT}" \
  --lambda_ce "${LAMBDA_CE}" \
  --lambda_cam "${LAMBDA_CAM}" \
  --lambda_pert "${LAMBDA_PERT}" \
  --d_zero "${D_ZERO}" \
  --tau_selce "${TAU_SELCE}" \
  "${proxy_args[@]}" \
  2>&1 | tee "${console_log}"
status_code=${PIPESTATUS[0]}
set -e

best_top1="$(grep -Eo 'Top1 Accuracy: [0-9]+(\.[0-9]+)?' "${console_log}" | awk '{print $3}' | tail -n 1 || true)"
[[ -z "${best_top1}" ]] && best_top1="NA"
echo "${best_top1}" > "${FT_OUT}/best_top1.txt"

echo
echo "[ft] status=${status_code}  best_top1=${best_top1}"
echo "[ft] log:   ${console_log}"
echo "[ft] top1:  ${FT_OUT}/best_top1.txt"
