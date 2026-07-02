#!/usr/bin/env bash
# =============================================================================
# 권장 실행: 한 프로세스에서 no_erase / with_erase를 lockstep으로 동시 생성.
#
#   동일한 초기 latent + 동일한 RNG(jitter)로 두 latent를 함께 최적화하고,
#   B(with_erase)에만 erasing gradient를 추가한다. 두 결과의 유일한 차이가
#   erasing이 되어 '같은 위치에서' 갈라지므로 CAM heatmap 비교가 깔끔하다.
#
# 결과: ${EXP_ROOT}/no_erase , ${EXP_ROOT}/with_erase
# 이어서: python scripts/erasing_ab/compare.py --exp_root <EXP_ROOT>
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

run_shapeq_paired
