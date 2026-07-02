#!/usr/bin/env bash
# =============================================================================
# Run B : erasing ON
#   _common.sh 와 모든 조건 동일 + --use_cam_erasing 만 추가.
#   (no_erase run과의 유일한 차이)
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

run_shapeq_ab "with_erase" --use_cam_erasing
