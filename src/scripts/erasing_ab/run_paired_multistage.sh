#!/usr/bin/env bash
# =============================================================================
# multistage(N-stage) paired 실행: 한 프로세스에서 no_erase/with_erase 동시 비교.
#
#   run_paired.sh 와 동일하지만 stage 구성을 multistage wrapper 방식으로 사용한다.
#   stage 지정은 CSV: RESOLUTIONS / ITERS_PER_STAGE (env로 override).
#     기본: RESOLUTIONS=28,56,112,224  ITERS_PER_STAGE=1500,2000,2500,3000
#
#   예) 더 빠르게:
#     ITERS_PER_STAGE=800,1000,1200,1500 bash run_paired_multistage.sh
#
# 결과: ${EXP_ROOT}/no_erase , ${EXP_ROOT}/with_erase
#   (기본 EXP_ROOT 끝에 _multistage 가 붙어 twostage 결과와 분리됨)
# =============================================================================
export STAGE_MODE="multistage"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

run_shapeq_paired
