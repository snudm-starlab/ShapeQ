#!/usr/bin/env bash
# =============================================================================
# 모든 ablation 설정을 순차 실행.
#   같은 seed·클래스로 6개 run을 돌려 공정 비교.
#   실행 후: python scripts/loss_ablation/summarize.py --exp_root <EXP_ROOT>
#
# 특정 설정만 돌리려면 SETTINGS 환경변수로 override:
#   SETTINGS="full no_tv no_edge" bash run_all.sh
# =============================================================================
HERE="$(dirname "${BASH_SOURCE[0]}")"

SETTINGS="${SETTINGS:-full no_tv no_edge no_cam no_shape no_camcompact}"

for s in ${SETTINGS}; do
    echo ""
    echo "##################################################################"
    echo "#  ablation setting: ${s}"
    echo "##################################################################"
    bash "${HERE}/run_ablation.sh" "${s}"
done

echo ""
echo "모든 ablation 완료. 요약: python scripts/loss_ablation/summarize.py --exp_root <EXP_ROOT>"
