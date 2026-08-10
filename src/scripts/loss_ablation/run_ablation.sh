#!/usr/bin/env bash
# =============================================================================
# Loss ablation 단일 설정 실행기.
#
# 사용: bash run_ablation.sh <setting>
#   setting ∈ { full, no_tv, no_edge, no_cam, no_shape, no_camcompact }
#
# 대응 (docs/loss_redundancy_analysis.md 표 0~5):
#   full          : 모든 loss on (baseline)
#   no_tv         : tv=0        (coarse-to-fine이 대체하나)
#   no_edge       : edge=0      (cam_compact가 대체하나)
#   no_cam        : cam=0       (cam_compact만; entropy margin 필요한가)
#   no_shape      : shape off   (cam_compact만으로 응집 충분한가)
#   no_camcompact : cam_compact=0 (shape만; 응집 담당 승자 비교용)
# =============================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

SETTING="${1:-full}"

case "${SETTING}" in
    full)          run_ablation full          on ;;
    no_tv)         run_ablation no_tv         on  --lambda_tv 0 ;;
    no_edge)       run_ablation no_edge       on  --lambda_edge 0 ;;
    no_cam)        run_ablation no_cam        on  --lambda_cam 0 ;;
    no_shape)      run_ablation no_shape      off ;;
    no_camcompact) run_ablation no_camcompact on  --lambda_cam_compact 0 ;;
    *)
        echo "unknown setting: ${SETTING}"
        echo "choose one of: full no_tv no_edge no_cam no_shape no_camcompact"
        exit 1
        ;;
esac
