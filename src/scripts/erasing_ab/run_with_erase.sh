#!/usr/bin/env bash
# =============================================================================
# Run B : erasing ON
#   _common.sh 와 모든 조건 동일 + --use_cam_erasing 만 추가.
#   (no_erase run과의 유일한 차이)
#
# erase 전/후 CAM overlay 저장 토글 (기본 ON):
#   SAVE_ERASED_CAM=1  (기본) -> erase 전(camoverlay)·후(erased_camoverlay) CAM 둘 다 저장
#   SAVE_ERASED_CAM=0         -> 끔 (기존처럼 clean CAM + erased 이미지/mask만)
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ERASED_CAM_FLAG=""
if [ "${SAVE_ERASED_CAM:-1}" = "1" ]; then
    ERASED_CAM_FLAG="--save_erased_cam"
fi

run_shapeq_ab "with_erase" --use_cam_erasing ${ERASED_CAM_FLAG}
