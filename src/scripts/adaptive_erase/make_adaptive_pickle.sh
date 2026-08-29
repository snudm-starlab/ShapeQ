#!/usr/bin/env bash
# =============================================================================
# 여러 adaptive-generation run의 final PNG를 하나의 SynQ pickle dataset으로 변환.
#
# 각 run은 같은 img index(000000...)를 다시 사용하므로, 임시 flat 디렉터리에
# run 번호를 붙인 symlink를 만든 뒤 src/make_synq_pickle.py를 호출한다.
# 파일명 속 class####는 보존되므로 target_class=-1로 생성한 random label도
# 그대로 pickle label에 기록된다.
#
# 기본 Usage (인자 없이 실행):
#   bash scripts/adaptive_erase/make_adaptive_pickle.sh
#
# 기본 동작은 src/outputs/adaptive_erase 아래에서 동일한 실험명의
# seed 0,2,4,6,8,10,12,14 결과를 찾아 5120장으로 변환한다.
#
# 경로를 직접 지정하는 Usage:
#   PICKLE_OUT=/path/to/pickle \
#   PICKLE_PREFIX=adaptive5120 \
#   EXPECTED_TOTAL=5120 \
#   bash scripts/adaptive_erase/make_adaptive_pickle.sh \
#     /path/to/seed0/final \
#     /path/to/seed2/final \
#     ...
#
# Optional env:
#   RUN_ROOT=...            자동 탐색할 generation output root
#   IMAGES_PER_RUN=640      자동 탐색 시 seed별 예상 이미지 수
#   DATASET=imagenet       cifar10 | cifar100 | imagenet (default: imagenet)
#   IMG_SIZE=224           0이면 source 해상도 유지
#   SHARDS=4               main_direct.py와 함께 쓸 때 기본 4 유지
#   SHUFFLE_SEED=42        pickle sharding 전 shuffle seed
#   EXPECTED_TOTAL=0       0이면 입력 이미지 수를 강제하지 않음
#   CHECK_DUPLICATES=1     PNG SHA-256 중복 검사
#   FAIL_ON_DUPLICATES=1   중복이 있으면 변환 중단
#   OVERWRITE=0            기존 동일 이름 pickle 덮어쓰기 허용 여부
#   PYTHON_BIN=python      사용할 Python 실행 파일
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONVERTER="${SRC_DIR}/src/make_synq_pickle.py"

RUN_ROOT="${RUN_ROOT:-${SRC_DIR}/src/outputs/adaptive_erase}"
IMAGES_PER_RUN="${IMAGES_PER_RUN:-640}"
PICKLE_OUT="${PICKLE_OUT:-${RUN_ROOT}/adaptive5120_pickle}"
PICKLE_PREFIX="${PICKLE_PREFIX:-adaptive5120}"
DATASET="${DATASET:-imagenet}"
IMG_SIZE="${IMG_SIZE:-224}"
SHARDS="${SHARDS:-4}"
SHUFFLE_SEED="${SHUFFLE_SEED:-42}"
EXPECTED_TOTAL="${EXPECTED_TOTAL:-5120}"
CHECK_DUPLICATES="${CHECK_DUPLICATES:-1}"
FAIL_ON_DUPLICATES="${FAIL_ON_DUPLICATES:-1}"
OVERWRITE="${OVERWRITE:-0}"
if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON_BIN="${PYTHON_BIN}"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    PYTHON_BIN="python3"
fi

if [[ ! -f "${CONVERTER}" ]]; then
    echo "[ERROR] converter를 찾을 수 없습니다: ${CONVERTER}" >&2
    exit 1
fi
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "[ERROR] Python 실행 파일을 찾을 수 없습니다: ${PYTHON_BIN}" >&2
    exit 1
fi
if [[ ! "${SHARDS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] SHARDS는 양의 정수여야 합니다: ${SHARDS}" >&2
    exit 1
fi
if [[ ! "${EXPECTED_TOTAL}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] EXPECTED_TOTAL은 0 이상의 정수여야 합니다: ${EXPECTED_TOTAL}" >&2
    exit 1
fi
if [[ ! "${IMAGES_PER_RUN}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] IMAGES_PER_RUN은 양의 정수여야 합니다: ${IMAGES_PER_RUN}" >&2
    exit 1
fi

# 인자를 주지 않으면 default generator output 이름에서 하나의 완전한
# even-seed 실험 세트를 자동으로 찾는다. seed0 run 이름의 앞/뒤 문자열을
# 보존해 서로 다른 하이퍼파라미터 실험이 섞이지 않도록 한다.
if [[ $# -eq 0 ]]; then
    if [[ ! -d "${RUN_ROOT}" ]]; then
        echo "[ERROR] RUN_ROOT가 없습니다: ${RUN_ROOT}" >&2
        exit 1
    fi
    RUN_ROOT="$(cd "${RUN_ROOT}" && pwd)"
    AUTO_SEEDS=(0 2 4 6 8 10 12 14)
    complete_groups=0
    selected_dirs=()

    while IFS= read -r -d '' seed0_final; do
        seed0_run="$(dirname "${seed0_final}")"
        run_parent="$(dirname "${seed0_run}")"
        run_name="$(basename "${seed0_run}")"
        if [[ "${run_name}" == *_seed0 ]]; then
            name_prefix="${run_name%_seed0}"
            name_suffix=""
        elif [[ "${run_name}" == *_seed0_* ]]; then
            name_prefix="${run_name%%_seed0_*}"
            name_suffix="${run_name#*_seed0_}"
        else
            continue
        fi

        candidate_dirs=()
        group_complete=1
        for seed in "${AUTO_SEEDS[@]}"; do
            if [[ -n "${name_suffix}" ]]; then
                candidate="${run_parent}/${name_prefix}_seed${seed}_${name_suffix}/final"
            else
                candidate="${run_parent}/${name_prefix}_seed${seed}/final"
            fi
            if [[ ! -d "${candidate}" ]]; then
                group_complete=0
                break
            fi
            candidate_count="$(find "${candidate}" -maxdepth 1 -type f \
                -name 'synthetic_class*_img*.png' | wc -l | tr -d ' ')"
            if [[ "${candidate_count}" -ne "${IMAGES_PER_RUN}" ]]; then
                group_complete=0
                break
            fi
            candidate_dirs+=("${candidate}")
        done

        if [[ "${group_complete}" -eq 1 ]]; then
            complete_groups=$((complete_groups + 1))
            if [[ -n "${name_suffix}" ]]; then
                group_display="${run_parent}/${name_prefix}_seed{0,2,...,14}_${name_suffix}"
            else
                group_display="${run_parent}/${name_prefix}_seed{0,2,...,14}"
            fi
            echo "[Auto] complete seed group ${complete_groups}: ${group_display}"
            if [[ "${complete_groups}" -eq 1 ]]; then
                selected_dirs=("${candidate_dirs[@]}")
            fi
        fi
    done < <(find "${RUN_ROOT}" -type d \
        \( -path '*_seed0/final' -o -path '*_seed0_*/final' \) -print0)

    if [[ "${complete_groups}" -eq 0 ]]; then
        echo "[ERROR] seed 0,2,...,14가 각각 ${IMAGES_PER_RUN}장인 완전한 실험 세트를 찾지 못했습니다." >&2
        echo "        탐색 위치: ${RUN_ROOT}" >&2
        echo "        다른 위치라면 RUN_ROOT=/path/to/adaptive_erase 를 지정하세요." >&2
        exit 1
    fi
    if [[ "${complete_groups}" -gt 1 ]]; then
        echo "[ERROR] 완전한 실험 세트가 ${complete_groups}개 발견되었습니다." >&2
        echo "        잘못된 세트를 선택하지 않도록 인자로 final 디렉터리 8개를 직접 지정하세요." >&2
        exit 1
    fi
    set -- "${selected_dirs[@]}"
fi

mkdir -p "${PICKLE_OUT}"
PICKLE_OUT="$(cd "${PICKLE_OUT}" && pwd)"

if [[ "${OVERWRITE}" != "1" ]]; then
    for ((shard_id = 1; shard_id <= SHARDS; shard_id++)); do
        data_path="${PICKLE_OUT}/${PICKLE_PREFIX}_data_shard${shard_id}.pickle"
        label_path="${PICKLE_OUT}/${PICKLE_PREFIX}_label_shard${shard_id}.pickle"
        if [[ -e "${data_path}" || -e "${label_path}" ]]; then
            echo "[ERROR] 기존 pickle이 있습니다: ${data_path} 또는 ${label_path}" >&2
            echo "        덮어쓰려면 OVERWRITE=1을 지정하세요." >&2
            exit 1
        fi
    done
fi

STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/shapeq-adaptive-pickle.XXXXXX")"
cleanup() {
    if [[ -n "${STAGING_DIR:-}" && -d "${STAGING_DIR}" ]]; then
        rm -rf -- "${STAGING_DIR}"
    fi
}
trap cleanup EXIT

echo "=============================================================="
echo "  Adaptive PNG -> SynQ pickle"
echo "  runs=$# dataset=${DATASET} size=${IMG_SIZE} shards=${SHARDS}"
echo "  output=${PICKLE_OUT}"
echo "  prefix=${PICKLE_PREFIX} expected_total=${EXPECTED_TOTAL}"
echo "=============================================================="

image_count=0
run_id=0
for input_dir in "$@"; do
    if [[ ! -d "${input_dir}" ]]; then
        echo "[ERROR] final 디렉터리가 없습니다: ${input_dir}" >&2
        exit 1
    fi
    final_dir="$(cd "${input_dir}" && pwd)"
    run_count=0

    while IFS= read -r -d '' image_path; do
        filename="$(basename "${image_path}")"
        staged_name="run$(printf '%03d' "${run_id}")_${filename}"
        ln -s "${image_path}" "${STAGING_DIR}/${staged_name}"
        image_count=$((image_count + 1))
        run_count=$((run_count + 1))
    done < <(find "${final_dir}" -maxdepth 1 -type f \
        -name 'synthetic_class*_img*.png' -print0)

    if [[ "${run_count}" -eq 0 ]]; then
        echo "[ERROR] 개별 synthetic PNG가 없습니다: ${final_dir}" >&2
        exit 1
    fi
    echo "[Input] run$(printf '%03d' "${run_id}"): ${run_count} images <- ${final_dir}"
    run_id=$((run_id + 1))
done

echo "[Check] staged individual images: ${image_count}"
if [[ "${EXPECTED_TOTAL}" -gt 0 && "${image_count}" -ne "${EXPECTED_TOTAL}" ]]; then
    echo "[ERROR] 이미지 수가 EXPECTED_TOTAL과 다릅니다: " \
         "actual=${image_count}, expected=${EXPECTED_TOTAL}" >&2
    exit 1
fi

if [[ "${CHECK_DUPLICATES}" == "1" ]]; then
    if ! command -v shasum >/dev/null 2>&1; then
        echo "[ERROR] CHECK_DUPLICATES=1이지만 shasum을 찾을 수 없습니다." >&2
        exit 1
    fi
    hash_file="${STAGING_DIR}/sha256.txt"
    find "${STAGING_DIR}" -maxdepth 1 -type l -name '*.png' -print0 \
        | xargs -0 shasum -a 256 > "${hash_file}"
    duplicate_groups="$(awk '{print $1}' "${hash_file}" | sort | uniq -d | wc -l | tr -d ' ')"
    unique_images="$(awk '{print $1}' "${hash_file}" | sort -u | wc -l | tr -d ' ')"
    echo "[Check] exact PNG hashes: unique=${unique_images}, duplicate_groups=${duplicate_groups}"
    if [[ "${duplicate_groups}" -gt 0 && "${FAIL_ON_DUPLICATES}" == "1" ]]; then
        echo "[ERROR] 정확히 동일한 PNG 중복이 발견되어 변환을 중단합니다." >&2
        echo "        확인만 하고 계속하려면 FAIL_ON_DUPLICATES=0을 지정하세요." >&2
        exit 1
    fi
fi

"${PYTHON_BIN}" -u "${CONVERTER}" \
    --image_root "${STAGING_DIR}" \
    --output_dir "${PICKLE_OUT}" \
    --prefix "${PICKLE_PREFIX}" \
    --dataset "${DATASET}" \
    --shards "${SHARDS}" \
    --size "${IMG_SIZE}" \
    --seed "${SHUFFLE_SEED}"

echo ""
echo "[Done] QAT HOCON prefix:"
echo "  generateDataPath = \"${PICKLE_OUT}/${PICKLE_PREFIX}_data_shard\""
echo "  generateLabelPath = \"${PICKLE_OUT}/${PICKLE_PREFIX}_label_shard\""
