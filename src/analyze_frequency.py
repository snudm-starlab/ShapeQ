"""Compare grayscale FFT amplitude distributions across image directories."""

import argparse
import os
import glob

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_images(image_dir, img_size=None, max_images=256, random_sample=True, seed=0):
    """Load a seeded sample or sorted prefix of individual grayscale images."""
    patterns = ['*.png', '*.jpg', '*.jpeg', '*.JPEG']
    paths = []
    for p in patterns:
        # Collect images directly under the directory.
        paths.extend(glob.glob(os.path.join(image_dir, p)))
        # Include class subdirectories.
        paths.extend(glob.glob(os.path.join(image_dir, '**', p), recursive=True))

    # The recursive glob can also match top-level files.
    paths = list(set(paths))

    # A grid is a composite rather than an individual sample.
    paths = [p for p in paths if 'grid' not in os.path.basename(p)]
    paths = sorted(paths)

    if len(paths) == 0:
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_dir}")

    if random_sample and len(paths) > max_images:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(paths), size=max_images, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    else:
        paths = paths[:max_images]

    images = []
    target_size = None  # Adopt the first image's dimensions if unspecified.
    for path in paths:
        img = Image.open(path).convert('L')  # grayscale
        if img_size is not None:
            img = img.resize((img_size, img_size), Image.BILINEAR)
        elif target_size is None:
            target_size = img.size  # PIL: (W, H)
        elif img.size != target_size:
            img = img.resize(target_size, Image.BILINEAR)
        images.append(np.array(img, dtype=np.float64) / 255.0)

    print(f"  [{os.path.basename(image_dir)}] {len(images)}장 로드 "
          f"(크기: {images[0].shape[1]}x{images[0].shape[0]})")
    return np.stack(images)


def compute_amplitude_spectrum_2d(image):
    """Return the centered 2D FFT amplitude of one image."""
    f = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f)
    amplitude = np.abs(f_shift)
    return amplitude


def azimuthal_sum(amplitude_spectrum):
    """Sum the amplitudes at each integer radius to retain each band's mass."""
    H, W = amplitude_spectrum.shape
    cy, cx = H // 2, W // 2

    y, x = np.ogrid[:H, :W]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)

    max_r = min(cy, cx)
    radial_profile = np.zeros(max_r)

    mask = r < max_r
    r_masked = r[mask]
    amp_masked = amplitude_spectrum[mask]

    np.add.at(radial_profile, r_masked, amp_masked)

    return radial_profile


def compute_avg_radial_spectrum(images):
    """Return the mean and deviation of normalized radial amplitudes."""
    spectra = []
    for img in images:
        amp = compute_amplitude_spectrum_2d(img)
        rp = azimuthal_sum(amp)
        # Normalize each image before averaging.
        rp = rp / (rp.sum() + 1e-12)
        spectra.append(rp)

    spectra = np.stack(spectra)
    avg = spectra.mean(axis=0)
    std = spectra.std(axis=0)
    return avg, std


def compute_lf_ratio(radial_spectrum, cutoff_ratio=0.25):
    """Return the amplitude fraction below the cutoff in radial bins."""
    cutoff = int(len(radial_spectrum) * cutoff_ratio)
    lf_energy = radial_spectrum[:cutoff].sum()
    total_energy = radial_spectrum.sum()
    return lf_energy / (total_energy + 1e-12)


def smooth(signal, window=5):
    """Moving average smoothing."""
    if window <= 1:
        return signal
    kernel = np.ones(window) / window
    # Reflect the endpoints before applying the moving average.
    padded = np.pad(signal, (window // 2, window // 2), mode='reflect')
    return np.convolve(padded, kernel, mode='valid')[:len(signal)]


def plot_comparison(all_spectra, labels, output_path, smooth_window=5,
                    lf_cutoff=0.25):
    """Plot radial amplitude, cumulative amplitude, and cutoff ratios."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(labels), 10)))

    # Radial amplitude distribution on a linear scale.
    ax = axes[0]
    for i, (avg, std, label) in enumerate(zip(
            [s[0] for s in all_spectra],
            [s[1] for s in all_spectra],
            labels)):
        freqs = np.arange(len(avg))
        avg_s = smooth(avg, smooth_window)
        std_s = smooth(std, smooth_window)
        ax.plot(freqs, avg_s, label=label, color=colors[i], linewidth=2)
        ax.fill_between(freqs, avg_s - std_s, avg_s + std_s,
                        alpha=0.15, color=colors[i])

    ax.set_xlabel('Frequency', fontsize=12)
    ax.set_ylabel('Amplitude Distribution', fontsize=12)
    ax.set_title('(a) Radial Amplitude Spectrum', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- (b) Normalized cumulative spectrum ---
    ax = axes[1]
    for i, (avg, std, label) in enumerate(zip(
            [s[0] for s in all_spectra],
            [s[1] for s in all_spectra],
            labels)):
        cumulative = np.cumsum(avg)
        cumulative /= cumulative[-1] + 1e-12
        freqs_norm = np.arange(len(avg)) / (len(avg) - 1)
        ax.plot(freqs_norm, cumulative, label=label, color=colors[i], linewidth=2)

    ax.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5, label='90% amplitude')
    ax.axvline(x=lf_cutoff, color='gray', linestyle=':', alpha=0.5,
               label=f'LF cutoff ({lf_cutoff:.0%})')
    ax.set_xlabel('Normalized Frequency (0=DC, 1=Nyquist)', fontsize=12)
    ax.set_ylabel('Cumulative Amplitude Ratio', fontsize=12)
    ax.set_title('(b) Cumulative Amplitude Distribution', fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- (c) LF ratio bar chart ---
    ax = axes[2]
    lf_ratios = []
    for avg, std in all_spectra:
        lf_ratios.append(compute_lf_ratio(avg, cutoff_ratio=lf_cutoff))

    bars = ax.bar(range(len(labels)), lf_ratios, color=colors[:len(labels)],
                  edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=10)
    ax.set_ylabel('Low-Frequency Amplitude Ratio', fontsize=12)
    ax.set_title(f'(c) LF Ratio (freq < {lf_cutoff:.0%})', fontsize=13)
    ax.set_ylim(0, 1)
    ax.grid(True, axis='y', alpha=0.3)

    for bar, ratio in zip(bars, lf_ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{ratio:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  비교 플롯 저장: {output_path}")


def plot_individual_spectra(all_spectra, labels, output_dir, smooth_window=5):
    """Plot a separate amplitude distribution for each run."""
    n = len(labels)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for i, (label, (avg, std)) in enumerate(zip(labels, all_spectra)):
        ax = axes[i]
        freqs = np.arange(len(avg))
        avg_s = smooth(avg, smooth_window)
        std_s = smooth(std, smooth_window)

        ax.plot(freqs, avg_s, color='#1f77b4', linewidth=2)
        ax.fill_between(freqs, avg_s - std_s, avg_s + std_s,
                        alpha=0.25, color='#1f77b4')

        ax.set_xlabel('Frequency', fontsize=11)
        ax.set_ylabel('Amplitude Distribution', fontsize=11)
        ax.set_title(f'({chr(97 + i)}) {label}', fontsize=12)
        ax.set_xlim(0, len(avg) - 1)
        ax.set_ylim(bottom=0)

    plt.tight_layout()
    out_path = os.path.join(output_dir, 'frequency_individual.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  개별 스펙트럼 플롯 저장: {out_path}")


def plot_sample_fft(images, label, output_path, n_samples=4):
    """Plot example images alongside their log-amplitude FFTs."""
    n_samples = min(n_samples, len(images))
    fig, axes = plt.subplots(2, n_samples, figsize=(4 * n_samples, 8))

    if n_samples == 1:
        axes = axes.reshape(2, 1)

    for i in range(n_samples):
        # Display the original grayscale image.
        axes[0, i].imshow(images[i], cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'Image #{i}', fontsize=10)
        axes[0, i].axis('off')

        # FFT amplitude (log scale for visibility)
        amp = compute_amplitude_spectrum_2d(images[i])
        axes[1, i].imshow(np.log1p(amp), cmap='inferno')
        axes[1, i].set_title('FFT Amplitude (log)', fontsize=10)
        axes[1, i].axis('off')

    fig.suptitle(f'{label} — Sample Images & FFT', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  FFT 샘플 시각화 저장: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='합성 이미지 주파수 분석')
    parser.add_argument('--image_dir', type=str, nargs='+', required=True,
                        help='분석할 이미지 디렉토리 (여러 개 지정 가능)')
    parser.add_argument('--labels', type=str, nargs='+', default=None,
                        help='각 디렉토리의 표시 이름 (미지정 시 폴더명 사용)')
    parser.add_argument('--output_dir', type=str, default='./frequency_analysis',
                        help='결과 저장 디렉토리')
    parser.add_argument('--img_size', type=int, default=None,
                        help='이미지 리사이즈 (미지정 시 원본 크기)')
    parser.add_argument('--max_images', type=int, default=256,
                        help='디렉토리별 최대 이미지 수 (기본값: 256)')
    parser.add_argument('--lf_cutoff', type=float, default=0.25,
                        help='저주파 cutoff 비율 (기본값: 0.25)')
    parser.add_argument('--smooth_window', type=int, default=5,
                        help='Moving average 스무딩 윈도우 크기 (기본값: 5). '
                             '1이면 스무딩 없음')
    parser.add_argument('--no_random_sample', action='store_true',
                        help='지정 시 무작위 샘플링 대신 정렬 후 앞에서부터 선택')
    parser.add_argument('--seed', type=int, default=0,
                        help='무작위 샘플링 시드 (기본값: 0)')
    args = parser.parse_args()

    if args.labels is None:
        # Use the run directory name when possible.
        args.labels = []
        for d in args.image_dir:
            # .../method_name/final -> method_name
            parts = os.path.normpath(d).split(os.sep)
            name = parts[-2] if len(parts) > 1 and parts[-1] == 'final' else parts[-1]
            args.labels.append(name)

    assert len(args.labels) == len(args.image_dir), \
        f"--labels 개수({len(args.labels)})와 --image_dir 개수({len(args.image_dir)})가 다릅니다."

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'=' * 60}")
    print(f"  주파수 분석 시작")
    print(f"  출력 디렉토리: {args.output_dir}")
    print(f"{'=' * 60}")

    all_spectra = []

    for image_dir, label in zip(args.image_dir, args.labels):
        print(f"\n  분석 중: {label}")
        images = load_images(image_dir, img_size=args.img_size,
                             max_images=args.max_images,
                             random_sample=not args.no_random_sample,
                             seed=args.seed)
        avg, std = compute_avg_radial_spectrum(images)
        all_spectra.append((avg, std))
        # Report statistics for this run.
        lf_ratio = compute_lf_ratio(avg, cutoff_ratio=args.lf_cutoff)
        print(f"    LF ratio (freq < {args.lf_cutoff:.0%}): {lf_ratio:.4f}")
        print(f"    DC power:   {avg[0]:.2e}")
        print(f"    HF power (last 10): {avg[-10:].mean():.2e}")

        # Save example images alongside their FFTs.
        safe_label = label.replace(' ', '_').replace('/', '_')
        plot_sample_fft(images, label,
                        os.path.join(args.output_dir, f'fft_samples_{safe_label}.png'))

    # Save the multi-run comparison.
    plot_comparison(all_spectra, args.labels,
                    os.path.join(args.output_dir, 'frequency_comparison.png'),
                    smooth_window=args.smooth_window, lf_cutoff=args.lf_cutoff)

    # Save separate amplitude plots for each run.
    plot_individual_spectra(all_spectra, args.labels, args.output_dir,
                            smooth_window=args.smooth_window)

    # Print the quantitative comparison.
    print(f"\n{'=' * 60}")
    print(f"  정량 비교 결과")
    print(f"{'=' * 60}")
    print(f"  {'Method':<25s} {'LF Ratio':>10s} {'DC Power':>12s} {'HF/LF Ratio':>12s}")
    print(f"  {'-' * 59}")
    for label, (avg, std) in zip(args.labels, all_spectra):
        lf_ratio = compute_lf_ratio(avg, cutoff_ratio=args.lf_cutoff)
        cutoff = int(len(avg) * args.lf_cutoff)
        lf_power = avg[:cutoff].mean() + 1e-12
        hf_power = avg[cutoff:].mean() + 1e-12
        print(f"  {label:<25s} {lf_ratio:>10.4f} {avg[0]:>12.2e} {hf_power / lf_power:>12.4f}")

    # Save the same statistics for downstream comparison.
    result_path = os.path.join(args.output_dir, 'frequency_stats.txt')
    with open(result_path, 'w') as f:
        f.write(f"Method\tLF_Ratio\tDC_Power\tHF_LF_Ratio\n")
        for label, (avg, std) in zip(args.labels, all_spectra):
            lf_ratio = compute_lf_ratio(avg, cutoff_ratio=args.lf_cutoff)
            cutoff = int(len(avg) * args.lf_cutoff)
            lf_power = avg[:cutoff].mean() + 1e-12
            hf_power = avg[cutoff:].mean() + 1e-12
            f.write(f"{label}\t{lf_ratio:.6f}\t{avg[0]:.6e}\t{hf_power / lf_power:.6f}\n")
    print(f"\n  통계 저장: {result_path}")


if __name__ == '__main__':
    main()
