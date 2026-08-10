#!/usr/bin/env python3
"""
Loss ablation 결과 요약.

각 설정(full / no_tv / ...)의 loss_history를 읽어 최종 지표를 표로 비교한다.
판정 기준(docs/loss_redundancy_analysis.md):
  어떤 loss를 껐을 때(=해당 설정) full 대비
    - CAM entropy가 크게 안 오르고(응집 유지),
    - onehot/bn이 여전히 수렴하면
  → 그 loss는 '중복/제거 후보'.

사용:
    python scripts/loss_ablation/summarize.py \
        --exp_root ./outputs/loss_ablation/resnet50_cls281_seed0
"""
import argparse
import glob
import os


ORDER = ['full', 'no_tv', 'no_edge', 'no_cam', 'no_shape', 'no_camcompact']


def _read_history(loss_path):
    """loss_history_*.txt -> (header list, rows as list of dict)."""
    with open(loss_path) as f:
        header = f.readline().rstrip('\n').split('\t')
        rows = []
        for line in f:
            cols = line.rstrip('\n').split('\t')
            if len(cols) != len(header):
                continue
            rows.append(dict(zip(header, cols)))
    return header, rows


def _tail_mean(rows, key, n=50):
    """마지막 n개 행의 key 평균 (수렴값 근사)."""
    vals = []
    for r in rows[-n:]:
        try:
            vals.append(float(r[key]))
        except (KeyError, ValueError):
            pass
    return sum(vals) / len(vals) if vals else float('nan')


def summarize(exp_root):
    # 존재하는 설정 디렉토리 수집 (정의된 순서 우선, 그 외는 뒤에 알파벳순)
    subdirs = [d for d in os.listdir(exp_root)
               if os.path.isdir(os.path.join(exp_root, d))
               and d not in ('compare',)]
    ordered = [s for s in ORDER if s in subdirs]
    ordered += sorted(s for s in subdirs if s not in ORDER)

    print(f"\n[loss ablation summary]  exp_root = {exp_root}")
    print(f"  (지표는 마지막 50 iter 평균. CAM entropy ↓ = 더 응집)\n")

    header = f"{'setting':<16}{'cam_entropy':>13}{'onehot':>10}{'bn':>10}{'total':>10}"
    print(header)
    print('-' * len(header))

    base = None
    rows_out = []
    for name in ordered:
        hits = glob.glob(os.path.join(exp_root, name, 'loss_history_batch*.txt'))
        if not hits:
            print(f"{name:<16}{'(no loss_history)':>43}")
            continue
        _, rows = _read_history(sorted(hits)[0])
        ent = _tail_mean(rows, 'cam_entropy')
        oh = _tail_mean(rows, 'onehot')
        bn = _tail_mean(rows, 'bn')
        tot = _tail_mean(rows, 'total')
        rows_out.append((name, ent, oh, bn, tot))
        if name == 'full':
            base = (ent, oh, bn, tot)
        print(f"{name:<16}{ent:>13.3f}{oh:>10.3f}{bn:>10.3f}{tot:>10.3f}")

    # full 대비 델타로 제거 후보 힌트
    if base is not None:
        print("\n[full 대비 변화 — 제거 후보 판정 힌트]")
        print(f"  {'setting':<16}{'Δcam_entropy':>14}{'Δonehot':>10}  verdict-hint")
        for name, ent, oh, bn, tot in rows_out:
            if name == 'full':
                continue
            d_ent = ent - base[0]
            d_oh = oh - base[1]
            # 휴리스틱: entropy가 거의 안 오르고 onehot도 안 나빠지면 제거 후보
            hint = ("제거 후보 (영향 작음)"
                    if (d_ent < 0.15 and d_oh < 0.05)
                    else "영향 있음 (유지 검토)")
            print(f"  {name:<16}{d_ent:>+14.3f}{d_oh:>+10.3f}  {hint}")
    print("\n  ※ 최종 판정은 이미지 품질/스펙트럼/student 정확도까지 함께 볼 것.")


def maybe_plot_entropy(exp_root):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib 미설치 → entropy 곡선 생략")
        return

    subdirs = [d for d in os.listdir(exp_root)
               if os.path.isdir(os.path.join(exp_root, d)) and d != 'compare']
    ordered = [s for s in ORDER if s in subdirs] + \
              sorted(s for s in subdirs if s not in ORDER)

    plt.figure(figsize=(9, 5))
    plotted = False
    for name in ordered:
        hits = glob.glob(os.path.join(exp_root, name, 'loss_history_batch*.txt'))
        if not hits:
            continue
        _, rows = _read_history(sorted(hits)[0])
        ys = []
        for r in rows:
            try:
                ys.append(float(r['cam_entropy']))
            except (KeyError, ValueError):
                ys.append(float('nan'))
        plt.plot(range(len(ys)), ys, label=name, linewidth=1.1)
        plotted = True

    if not plotted:
        return
    plt.xlabel('global iteration')
    plt.ylabel('CAM entropy  (↓ = 더 응집)')
    plt.title('Loss ablation: CAM entropy per setting')
    plt.legend()
    plt.grid(alpha=0.3)
    out_dir = os.path.join(exp_root, 'compare')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'ablation_cam_entropy.png')
    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    print(f"  CAM entropy 곡선 -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Loss ablation 결과 요약")
    parser.add_argument('--exp_root', type=str, required=True)
    args = parser.parse_args()
    summarize(args.exp_root)
    maybe_plot_entropy(args.exp_root)


if __name__ == '__main__':
    main()
