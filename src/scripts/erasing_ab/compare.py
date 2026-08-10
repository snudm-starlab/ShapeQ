#!/usr/bin/env python3
"""
erasing A/B 결과 비교 시각화 빌더.

run_no_erase.sh / run_with_erase.sh 를 동일 --seed로 돌린 뒤 실행하면:
  1) 같은 iteration의 CAM overlay를 좌(no_erase)·우(with_erase)로 붙인 비교 이미지
  2) 최종 생성 grid 좌·우 비교
  3) 두 run의 CAM entropy(↑=퍼짐) 곡선 overlay 플롯
을 <exp_root>/compare/ 에 생성한다.

사용:
    python scripts/erasing_ab/compare.py --exp_root ./outputs/erasing_ab/resnet50_cls281_seed0
"""
import argparse
import glob
import os
import re

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None


def _label(img, text):
    """이미지 상단에 텍스트 라벨을 그린다 (PIL 기본 폰트)."""
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 18], fill=(0, 0, 0))
    draw.text((4, 4), text, fill=(255, 255, 255))
    return img


def _side_by_side(path_a, path_b, label_a, label_b, out_path):
    """두 이미지를 좌·우로 붙여 저장 (라벨 포함)."""
    a = Image.open(path_a).convert('RGB')
    b = Image.open(path_b).convert('RGB')
    h = max(a.height, b.height)
    gap = 8
    canvas = Image.new('RGB', (a.width + b.width + gap, h), (40, 40, 40))
    canvas.paste(a, (0, 0))
    canvas.paste(b, (a.width + gap, 0))
    _label(canvas, label_a)
    # 오른쪽 라벨
    draw = ImageDraw.Draw(canvas)
    x0 = a.width + gap
    draw.rectangle([x0, 0, x0 + b.width, 18], fill=(0, 0, 0))
    draw.text((x0 + 4, 4), label_b, fill=(255, 255, 255))
    canvas.save(out_path)


def build_cam_comparisons(exp_root, out_dir):
    """매칭되는 camoverlay_iter*.png를 좌우로 붙인다."""
    a_root = os.path.join(exp_root, 'no_erase')
    b_root = os.path.join(exp_root, 'with_erase')

    a_files = glob.glob(os.path.join(a_root, 'stage*', 'cam', 'camoverlay_iter*.png'))
    n = 0
    for a_path in sorted(a_files):
        rel = os.path.relpath(a_path, a_root)        # stageX_.../cam/camoverlay_iterYYYYY.png
        b_path = os.path.join(b_root, rel)
        if not os.path.isfile(b_path):
            continue
        stage = rel.split(os.sep)[0]
        m = re.search(r'iter(\d+)', rel)
        it = m.group(1) if m else '?????'
        out_path = os.path.join(out_dir, f'cam_{stage}_iter{it}.png')
        _side_by_side(a_path, b_path,
                      'NO-ERASE (CAM)', 'WITH-ERASE (CAM)', out_path)
        n += 1
    print(f"  CAM overlay 비교 {n}장 -> {out_dir}")


def build_final_comparison(exp_root, out_dir):
    a = glob.glob(os.path.join(exp_root, 'no_erase', 'final', 'final_grid_batch*.png'))
    b = glob.glob(os.path.join(exp_root, 'with_erase', 'final', 'final_grid_batch*.png'))
    if a and b:
        _side_by_side(sorted(a)[0], sorted(b)[0],
                      'NO-ERASE (final)', 'WITH-ERASE (final)',
                      os.path.join(out_dir, 'final_compare.png'))
        print(f"  최종 이미지 비교 -> {out_dir}/final_compare.png")
    else:
        print("  [skip] final grid를 찾지 못함 (생성이 끝났는지 확인)")


def _read_entropy(loss_path):
    """loss_history_*.txt에서 (global_iter, cam_entropy) 리스트 추출."""
    iters, ent = [], []
    with open(loss_path) as f:
        header = f.readline().rstrip('\n').split('\t')
        try:
            i_it = header.index('iteration')
            i_st = header.index('stage')
            i_en = header.index('cam_entropy')
        except ValueError:
            return iters, ent
        g = 0
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) <= i_en:
                continue
            iters.append(g)
            ent.append(float(cols[i_en]))
            g += 1
    return iters, ent


def build_entropy_curve(exp_root, out_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib 미설치 → entropy 곡선 생략 "
              "(loss_history_*.txt의 cam_entropy 컬럼을 직접 플롯하세요)")
        return

    a = glob.glob(os.path.join(exp_root, 'no_erase', 'loss_history_batch*.txt'))
    b = glob.glob(os.path.join(exp_root, 'with_erase', 'loss_history_batch*.txt'))
    if not (a and b):
        print("  [skip] loss_history를 찾지 못함")
        return

    ia, ea = _read_entropy(sorted(a)[0])
    ib, eb = _read_entropy(sorted(b)[0])

    plt.figure(figsize=(9, 5))
    plt.plot(ia, ea, label='no-erase', linewidth=1.2)
    plt.plot(ib, eb, label='with-erase', linewidth=1.2)
    plt.xlabel('global iteration')
    plt.ylabel('CAM entropy  (↑ = 활성이 더 넓게 퍼짐)')
    plt.title('CAM entropy: no-erase vs with-erase')
    plt.legend()
    plt.grid(alpha=0.3)
    out_path = os.path.join(out_dir, 'cam_entropy_curve.png')
    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    print(f"  CAM entropy 곡선 -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="erasing A/B 비교 시각화 빌더")
    parser.add_argument('--exp_root', type=str, required=True,
                        help='no_erase/ 와 with_erase/ 를 담은 실험 루트')
    args = parser.parse_args()

    if Image is None:
        raise SystemExit("Pillow가 필요합니다: pip install pillow")

    out_dir = os.path.join(args.exp_root, 'compare')
    os.makedirs(out_dir, exist_ok=True)
    print(f"[compare] exp_root = {args.exp_root}")

    build_cam_comparisons(args.exp_root, out_dir)
    build_final_comparison(args.exp_root, out_dir)
    build_entropy_curve(args.exp_root, out_dir)

    print(f"[compare] 완료 -> {out_dir}")


if __name__ == '__main__':
    main()
