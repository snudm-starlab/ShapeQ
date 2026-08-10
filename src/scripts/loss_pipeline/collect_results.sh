#!/usr/bin/env bash
# =============================================================================
# 각 설정의 QAT 최종 정확도를 집계해 표로 출력.
#   launch 로그에서 main_direct의 'Top1 Accuracy' 마지막 줄을 긁는다.
#   아직 안 끝난 설정은 (running/none)으로 표시.
#
# 사용: DATA_PATH=... bash collect_results.sh
#   (PIPE_ROOT을 pipeline_common과 동일 규칙으로 재구성하므로 같은 env 필요)
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# DATA_PATH 검증을 우회하려면 아래처럼 최소 env만 필요 → 그냥 source
source "${HERE}/pipeline_common.sh"

SETTINGS="${SETTINGS:-full no_tv no_edge no_cam no_shape no_camcompact}"
LAUNCH_LOG_DIR="${PIPE_ROOT}/_launch_logs"

printf "\n[loss pipeline 결과]  root=%s\n\n" "${PIPE_ROOT}"
printf "%-16s %-14s %s\n" "setting" "Top1 Acc(%)" "상태"
printf -- "------------------------------------------------------\n"

base_acc=""
declare -A ACC
for s in ${SETTINGS}; do
    log="${LAUNCH_LOG_DIR}/${s}.log"
    if [ ! -f "${log}" ]; then
        printf "%-16s %-14s %s\n" "${s}" "-" "(로그 없음)"
        continue
    fi
    # main_direct: '#==>Best Result is: Top1 Accuracy: XX.XX, ...'
    line="$(grep -a "Top1 Accuracy" "${log}" | tail -1 || true)"
    if [ -z "${line}" ]; then
        # 완료 마커 확인
        if grep -qa "완료" "${log}"; then
            printf "%-16s %-14s %s\n" "${s}" "?" "(완료했으나 Acc 미검출)"
        else
            printf "%-16s %-14s %s\n" "${s}" "-" "(running)"
        fi
        continue
    fi
    acc="$(echo "${line}" | grep -oE "Top1 Accuracy: [0-9.]+" | grep -oE "[0-9.]+" | head -1)"
    ACC["${s}"]="${acc}"
    [ "${s}" = "full" ] && base_acc="${acc}"
    printf "%-16s %-14s %s\n" "${s}" "${acc}" "done"
done

# full 대비 델타
if [ -n "${base_acc}" ]; then
    printf "\n[full(%s%%) 대비 Δ — 제거 후보 판정]\n" "${base_acc}"
    for s in ${SETTINGS}; do
        [ "${s}" = "full" ] && continue
        a="${ACC[${s}]:-}"
        [ -z "${a}" ] && continue
        d="$(python3 -c "print(f'{${a}-${base_acc}:+.2f}')" 2>/dev/null || echo "?")"
        hint="영향 있음 (유지 검토)"
        # Δacc가 -0.3%p 이내면 사실상 무해 → 제거 후보
        keepable="$(python3 -c "print('y' if (${a}-${base_acc})>=-0.3 else 'n')" 2>/dev/null || echo '?')"
        [ "${keepable}" = "y" ] && hint="제거 후보 (정확도 영향 작음)"
        printf "  %-16s Δ=%-8s %s\n" "${s}" "${d}" "${hint}"
    done
fi
printf "\n  ※ 최종 판정은 seed 여러 개/full-run으로 재확인 권장.\n\n"
