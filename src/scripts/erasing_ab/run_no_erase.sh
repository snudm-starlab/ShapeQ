#!/usr/bin/env bash
# =============================================================================
# Run A : erasing OFF (baseline)
#   --use_cam_erasing 를 주지 않는다. 그 외 모든 조건은 _common.sh 와 동일.
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

run_shapeq_ab "no_erase"
