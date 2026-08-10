#!/usr/bin/env bash
# =============================================================================
# 여러 설정을 각각 다른 GPU에서 background로 동시 실행.
#
# 설정 i -> GPU (GPUS 배열의 i번째). 각 설정은 독립 프로세스(nohup)로,
# 생성->pickle->QAT를 그 GPU에서 끝까지 돈다.
#
# 사용:
#   DATA_PATH=/data/imagenet bash launch_all.sh
#   DATA_PATH=/data/imagenet SETTINGS="full no_tv no_edge no_cam no_shape" \
#       GPUS="0 1 2 3 4" bash launch_all.sh
#
# 기본: 6설정을 GPU 0~5에. GPU가 부족하면 round-robin(같은 GPU에 몰림 → 느려짐).
# 이상적으로 #GPU >= #설정.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/pipeline_common.sh"   # DATA_PATH 검증 + PIPE_ROOT 확보

SETTINGS="${SETTINGS:-full no_tv no_edge no_cam no_shape no_camcompact}"
GPUS="${GPUS:-0 1 2 3 4 5}"

read -ra SETTING_ARR <<< "${SETTINGS}"
read -ra GPU_ARR <<< "${GPUS}"
NGPU="${#GPU_ARR[@]}"

LAUNCH_LOG_DIR="${PIPE_ROOT}/_launch_logs"
mkdir -p "${LAUNCH_LOG_DIR}"

echo "=============================================================="
echo "  Loss pipeline 병렬 실행"
echo "  settings : ${SETTINGS}"
echo "  gpus     : ${GPUS}  (${NGPU}개)"
echo "  root     : ${PIPE_ROOT}"
echo "=============================================================="
if [ "${#SETTING_ARR[@]}" -gt "${NGPU}" ]; then
    echo "  [경고] 설정(${#SETTING_ARR[@]}) > GPU(${NGPU}). 일부 GPU에 2개 이상 몰립니다(round-robin)."
fi

i=0
for setting in "${SETTING_ARR[@]}"; do
    gpu="${GPU_ARR[$((i % NGPU))]}"
    log="${LAUNCH_LOG_DIR}/${setting}.log"
    echo "  -> ${setting}  GPU=${gpu}  log=${log}"
    # 각 설정 파이프라인을 background로. 환경변수(DATA_PATH 등)는 상속됨.
    nohup bash "${HERE}/run_setting.sh" "${setting}" "${gpu}" > "${log}" 2>&1 &
    echo "     PID=$!"
    i=$((i + 1))
    sleep 2   # torchrun 포트/초기화 충돌 방지용 소폭 지연
done

echo ""
echo "  모든 설정을 background로 실행 시작. 진행 확인:"
echo "    tail -f ${LAUNCH_LOG_DIR}/<setting>.log"
echo "  전체 완료 후 결과 집계:"
echo "    bash ${HERE}/collect_results.sh"
echo ""
echo "  실행 중 프로세스: jobs -l  또는  nvidia-smi"
wait
echo "  === 모든 설정 파이프라인 종료 ==="
