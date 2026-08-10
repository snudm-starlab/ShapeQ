import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
import pickle
import argparse

def load_real_data(dataset='cifar100', root_path='./data', batch_size=256):
    """
    원본 데이터셋을 로드합니다.
    
    Args:
        dataset: 'cifar100' 또는 'imagenet'
        root_path: 데이터 경로
        batch_size: 배치 크기
    """
    print(f"[Info] Loading Real {dataset.upper()} from {root_path}...")
    
    if dataset == 'cifar100':
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ])
        dataset_obj = torchvision.datasets.CIFAR100(
            root=root_path, train=True, download=True, transform=transform
        )
    elif dataset == 'imagenet':
        # ImageNet은 수동으로 다운로드해야 함 (val 데이터셋 사용 - 크기가 작음)
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ])
        # val 데이터셋 사용 (train보다 크기가 작음)
        val_path = os.path.join(root_path, 'val')
        if not os.path.exists(val_path):
            raise ValueError(f"ImageNet val folder not found at {val_path}. "
                           "Please download ImageNet manually.")
        dataset_obj = torchvision.datasets.ImageFolder(val_path, transform=transform)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}. Use 'cifar100' or 'imagenet'.")
    
    loader = DataLoader(dataset_obj, batch_size=batch_size, shuffle=True, num_workers=4)
    images, _ = next(iter(loader))
    return images

def load_synthetic_data(path, image_size=32):
    """
    합성 데이터를 로드합니다.
    지원 형식: 
    1. .pickle / .pkl 파일 (단일 파일)
    2. pickle 파일들이 있는 폴더 경로 (모든 pickle 파일 자동 로드)
    3. .png 파일들이 있는 폴더 경로
    """
    print(f"[Info] Loading Synthetic Data from {path}...")
    
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    
    # [추가] 폴더 경로인 경우: 내부 pickle 파일 모두 로드
    if os.path.isdir(path):
        pickle_files = sorted([f for f in os.listdir(path) if f.endswith('.pickle') or f.endswith('.pkl')])
        png_files = [f for f in os.listdir(path) if f.endswith('.png')]
        
        # pickle 파일이 있으면 pickle 우선
        if pickle_files:
            print(f"[Info] Found {len(pickle_files)} pickle files in folder")
            all_images = []
            for pf in pickle_files:
                full_path = os.path.join(path, pf)
                print(f"[Info] Loading: {pf}")
                with open(full_path, 'rb') as f:
                    data = pickle.load(f)
                # list of numpy arrays 처리
                if isinstance(data, list):
                    batch_images = np.concatenate(data, axis=0)
                elif isinstance(data, np.ndarray):
                    batch_images = data
                else:
                    continue
                all_images.append(batch_images)
            
            combined = np.concatenate(all_images, axis=0)
            print(f"[Info] Total images loaded: {combined.shape}")
            tensor_data = torch.from_numpy(combined).float()
            
            # RGB -> Grayscale
            if tensor_data.shape[1] == 3:
                tensor_data = 0.299 * tensor_data[:, 0, :, :] + 0.587 * tensor_data[:, 1, :, :] + 0.114 * tensor_data[:, 2, :, :]
                tensor_data = tensor_data.unsqueeze(1)
            
            # 샘플링
            if tensor_data.shape[0] > 1024:
                tensor_data = tensor_data[:1024]
            return tensor_data
        
        # PNG 파일이 있으면 PNG 로드
        elif png_files:
            print(f"[Info] Found {len(png_files)} PNG files in folder")
            images = []
            if len(png_files) > 512:
                png_files = png_files[:512]
            for fname in png_files:
                img_path = os.path.join(path, fname)
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img)
                images.append(img_tensor)
            return torch.stack(images)
        else:
            raise ValueError("No pickle or PNG files found in the directory.")
    
    # 1. Pickle 파일인 경우 (단일 파일)
    if path.endswith('.pickle') or path.endswith('.pkl'):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        # 데이터 타입에 따라 처리
        if isinstance(data, torch.Tensor):
            # Tensor인 경우
            if data.shape[1] == 3: # RGB -> Grayscale
                data = 0.299 * data[:, 0, :, :] + 0.587 * data[:, 1, :, :] + 0.114 * data[:, 2, :, :]
                data = data.unsqueeze(1)
            return data
        elif isinstance(data, list):
            # [수정] SynQ 생성 형식: list of numpy arrays [(B, C, H, W), ...]
            print(f"[Info] Pickle contains list with {len(data)} batches")
            
            # 모든 배치를 하나로 합치기
            all_images = np.concatenate(data, axis=0)
            print(f"[Info] Total images: {all_images.shape}")
            
            # numpy -> torch tensor
            tensor_data = torch.from_numpy(all_images).float()
            
            # RGB -> Grayscale (0.299R + 0.587G + 0.114B)
            if tensor_data.shape[1] == 3:
                tensor_data = 0.299 * tensor_data[:, 0, :, :] + 0.587 * tensor_data[:, 1, :, :] + 0.114 * tensor_data[:, 2, :, :]
                tensor_data = tensor_data.unsqueeze(1)
            
            # 너무 많으면 512개만 샘플링
            if tensor_data.shape[0] > 512:
                tensor_data = tensor_data[:512]
            
            return tensor_data
        elif isinstance(data, np.ndarray):
            # numpy array인 경우
            tensor_data = torch.from_numpy(data).float()
            if tensor_data.shape[1] == 3:
                tensor_data = 0.299 * tensor_data[:, 0, :, :] + 0.587 * tensor_data[:, 1, :, :] + 0.114 * tensor_data[:, 2, :, :]
                tensor_data = tensor_data.unsqueeze(1)
            return tensor_data
        else:
            raise ValueError(f"Unsupported pickle content type: {type(data)}")

    # 2. PNG 폴더인 경우
    elif os.path.isdir(path):
        images = []
        file_list = [f for f in os.listdir(path) if f.endswith('.png')]
        
        # 너무 많으면 512개만 샘플링
        if len(file_list) > 512:
            file_list = file_list[:512]
            
        for fname in file_list:
            img_path = os.path.join(path, fname)
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)
            images.append(img_tensor)
            
        if len(images) == 0:
            raise ValueError("No .png files found in the directory.")
            
        return torch.stack(images)
    
    else:
        raise ValueError("Unsupported file format or path.")

def compute_gradient_log_histogram(images):
    """
    이미지 배치에 대해 Gradient Magnitude (Log Scale)를 계산합니다.
    """
    # Sobel 커널 정의 (x, y 방향)
    kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    
    if images.device != kernel_x.device:
        kernel_x = kernel_x.to(images.device)
        kernel_y = kernel_y.to(images.device)
        
    # Gradients 계산
    grad_x = F.conv2d(images, kernel_x, padding=1)
    grad_y = F.conv2d(images, kernel_y, padding=1)
    
    # Magnitude 계산
    grad_mag = torch.sqrt(grad_x**2 + grad_y**2)
    
    # Log Scale 변환 (log(x + 1) to avoid log(0))
    # 0~1 사이 값으로 정규화된 이미지라고 가정할 때 적절한 스케일링
    grad_log = torch.log(grad_mag + 1e-5) 
    
    return grad_log.detach().cpu().numpy().flatten()

def plot_and_compare(real_grads, syn_grads, save_path='gradient_comparison.png'):
    """
    두 분포를 히스토그램으로 시각화하고 KL Divergence를 계산합니다.
    """
    plt.figure(figsize=(10, 6))
    
    # 히스토그램 생성 (Density=True로 정규화)
    bins = 100
    range_min = min(real_grads.min(), syn_grads.min())
    range_max = max(real_grads.max(), syn_grads.max())
    
    hist_real, bin_edges, _ = plt.hist(real_grads, bins=bins, range=(range_min, range_max), 
                                       density=True, alpha=0.5, color='blue', label='Real (CIFAR-100)')
    hist_syn, _, _ = plt.hist(syn_grads, bins=bins, range=(range_min, range_max), 
                              density=True, alpha=0.5, color='red', label='Synthetic (Ours)')
    
    # KL Divergence 계산
    # 0으로 나누는 것을 방지하기 위해 epsilon 추가
    epsilon = 1e-10
    p = hist_real + epsilon
    q = hist_syn + epsilon
    
    # 정규화 (합이 1이 되도록)
    p /= p.sum()
    q /= q.sum()
    
    kl_div = np.sum(p * np.log(p / q))
    
    plt.title(f'Gradient Log-Magnitude Distribution\nKL Divergence: {kl_div:.4f} (Lower is Better)')
    plt.xlabel('Log Gradient Magnitude')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    print(f"\n[Result] KL Divergence: {kl_div:.4f}")
    print(f"[Result] Plot saved to {save_path}")
    
    plt.savefig(save_path)
    plt.show()

# ==========================================
# 실행부
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='합성 이미지와 실제 이미지의 Gradient 분포 비교')
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100', 'imagenet'],
                        help="데이터셋 선택: 'cifar100' 또는 'imagenet' (default: cifar100)")
    parser.add_argument('--real_data_path', type=str, default='./data',
                        help="실제 데이터 경로 (default: ./data)")
    parser.add_argument('--synthetic_data_path', type=str, required=True,
                        help="합성 데이터 경로 (폴더 또는 pickle 파일)")
    parser.add_argument('--batch_size', type=int, default=256,
                        help="배치 크기 (default: 256)")
    parser.add_argument('--output', type=str, default=None,
                        help="결과 이미지 저장 경로 (default: gradient_comparison_{dataset}.png)")
    
    args = parser.parse_args()
    
    # 데이터셋에 따른 이미지 크기 설정
    image_size = 32 if args.dataset == 'cifar100' else 224
    output_path = args.output or f'gradient_comparison_{args.dataset}.png'
    
    try:
        # 1. 실제 데이터 로드
        real_images = load_real_data(
            dataset=args.dataset, 
            root_path=args.real_data_path, 
            batch_size=args.batch_size
        )
        
        # 2. 합성 데이터 로드
        syn_images = load_synthetic_data(args.synthetic_data_path, image_size=image_size)

        # 3. Gradient 분포 계산
        real_grads = compute_gradient_log_histogram(real_images)
        syn_grads = compute_gradient_log_histogram(syn_images)
        
        # 4. 비교 및 시각화
        plot_and_compare(real_grads, syn_grads, save_path=output_path)
        
    except Exception as e:
        print(f"[Error] {e}")
        import traceback
        traceback.print_exc()