"""
SynQ: Accurate Zero-shot Quantization by Synthesis-aware Fine-tuning (ICLR 2025)

Authors:
- Minjun Kim (minjun.kim@snu.ac.kr), Seoul National University
- Jongjin Kim (j2kim99@snu.ac.kr), Seoul National University
- U Kang (ukang@snu.ac.kr), Seoul National University

Version : 1.1

Date : Feb. 7th, 2025

Main Contact: Minjun Kim

This software is free of charge under research purposes.

For other purposes (e.g. commercial), please contact the authors.

trainer_direct.py
    - codes for training the quantized model directly 

This code is mainly based on
    - ZeroQ: https://github.com/amirgholami/ZeroQ
    - HAST: https://github.com/lihuantong/HAST
"""
from builtins import isinstance
import os
import csv

import numpy as np
from PIL import Image, ImageDraw

import torch
from torch import nn
import torch.autograd
import torch.distributed as dist
from torch.autograd import Variable
from torch.nn import functional as F
from torchvision.utils import save_image, make_grid

import utils

from gradcam import GradCAM, GradCAMpp

from pytorchcv.models.resnet import ResUnit
from pytorchcv.models.mobilenet import DwsConvBlock
from pytorchcv.models.mobilenetv2 import LinearBottleneck

from quantization_utils.quant_modules import QuantAct

__all__ = ["Trainer"]

class Trainer:
    """
    Trainer class
    """
    def __init__(self, model, model_teacher, generator, lr_master_s, lr_master_g,
                 train_loader, test_loader, settings, args, logger, tensorboard_logger=None,
                 opt_type="SGD", optimizer_state=None, run_count=0):
        """
        Initialize the trainer class
        Args:
            model: student model
            model_teacher: teacher model
            generator: generator model
            lr_master_s: learning rate scheduler for student model
            lr_master_g: learning rate scheduler for generator model
            train_loader: training data loader
            test_loader: testing data loader
            settings: settings
            args: arguments
            logger: logger
            tensorboard_logger: tensorboard logger
            opt_type: optimizer type
            optimizer_state: optimizer state
            run_count: run count
        """

        self.settings = settings
        self.args = args
        self.model = model
        self.model_teacher = model_teacher
        self.generator = generator
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.tensorboard_logger = tensorboard_logger
        self.criterion = nn.CrossEntropyLoss().to(self.args.local_rank)
        self.bce_logits = nn.BCEWithLogitsLoss().to(self.args.local_rank)
        self.mse_loss = nn.MSELoss().to(self.args.local_rank)
        self.kl_loss = nn.KLDivLoss(reduction='batchmean').to(self.args.local_rank)
        self.lr_master_s = lr_master_s
        self.lr_master_g = lr_master_g
        self.opt_type = opt_type

        if opt_type == "SGD":
            self.optimizer_s = torch.optim.SGD(
                params=self.model.parameters(),
                lr=self.lr_master_s.lr,
                momentum=self.settings.momentum,
                weight_decay=self.settings.weight_decay,
                nesterov=True,
            )
        elif opt_type == "RMSProp":
            self.optimizer_s = torch.optim.RMSprop(
                params=self.model.parameters(),
                lr=self.lr_master_s.lr,
                eps=1.0,
                weight_decay=self.settings.weight_decay,
                momentum=self.settings.momentum,
                alpha=self.settings.momentum
            )
        elif opt_type == "Adam":
            self.optimizer_s = torch.optim.Adam(
                params=self.model.parameters(),
                lr=self.lr_master_s.lr,
                eps=1e-5,
                weight_decay=self.settings.weight_decay
            )
        else:
            assert False, f"invalid type: {opt_type}"

        if optimizer_state is not None:
            self.optimizer_s.load_state_dict(optimizer_state)\

        self.optimizer_g = torch.optim.Adam(self.generator.parameters(), lr=self.settings.lr_g,
                                            betas=(self.settings.b1, self.settings.b2))

        self.logger = logger
        self.run_count = run_count
        self.scalar_info = {}
        self.mean_list = []
        self.var_list = []
        self.teacher_running_mean = []
        self.teacher_running_var = []
        self.save_bn_mean = []
        self.save_bn_var = []
        self.activation_teacher = []
        self.activation = []
        self.handle_list = []
        self._hf_masks = {}
        self.is_main_process = self.args.local_rank in [-1, 0]

        self.gen_analysis_root = None
        self.gen_log_path = None
        if self.is_main_process and getattr(self.args, "save_gen_analysis", True):
            save_root = getattr(self.settings, "save_path", ".")
            self.gen_analysis_root = os.path.join(save_root, "generator_analysis")
            self.gen_vis_root = os.path.join(self.gen_analysis_root, "visualization")
            self.gen_paper_root = os.path.join(self.gen_analysis_root, "paper_figures")
            self.gen_profile_root = os.path.join(self.gen_analysis_root, "profiles")
            os.makedirs(self.gen_vis_root, exist_ok=True)
            os.makedirs(self.gen_paper_root, exist_ok=True)
            os.makedirs(self.gen_profile_root, exist_ok=True)
            self.gen_log_path = os.path.join(self.gen_analysis_root, "metrics.csv")
            if not os.path.exists(self.gen_log_path):
                with open(self.gen_log_path, "w", newline="") as fp:
                    writer = csv.writer(fp)
                    writer.writerow([
                        "epoch", "iter", "loss_g", "loss_onehot", "bns_loss",
                        "hf_ratio", "teacher_acc"
                    ])
            with open(os.path.join(self.gen_analysis_root, "run_config.txt"), "w") as fp:
                fp.write(f"lambda_onehot_gen={self.args.lambda_onehot_gen}\n")
                fp.write(f"lambda_bn_gen={self.args.lambda_bn_gen}\n")
                fp.write(f"hf_cutoff={self.args.hf_cutoff}\n")
                fp.write(f"gen_vis_interval={self.args.gen_vis_interval}\n")


        if self.settings.dataset == "imagenet":
            self.teacher_dict = {
                "type": "resnet",
                "arch": model_teacher,
                "layer_name": "stage4",
                "input_size": (224, 224)
            }
        else:
            self.teacher_dict = {
                "type": "resnet",
                "arch": model_teacher,
                "layer_name": "stage4",
                "input_size": (32, 32)
            }

        # if self.args.cam_type == 'cam':
        #     self.cam_teacher = CAM(self.teacher_dict, True)
        if self.args.cam_type == 'gradcam':
            self.cam_teacher = GradCAM(self.teacher_dict, True)
        elif self.args.cam_type == 'gradcampp':
            self.cam_teacher = GradCAMpp(self.teacher_dict, True)
        self.update_cam()

    def apply_filters(self, images, d_zero=80):
        """
        Apply low-pass filter to images
        Args:
            images: target images
            d_zero: ...??? # TODO
        """
        _, _, height, width = images.shape
        center_x, center_y = width // 2, height // 2

        y, x = torch.meshgrid(torch.arange(height, device=images.device),
                              torch.arange(width, device=images.device), indexing='ij')
        d_square = (x - center_x) ** 2 + (y - center_y) ** 2

        h = torch.exp(-d_square / (2 * (d_zero) ** 2))
        h = h[None, None, :, :]

        fft_images = torch.fft.fft2(images, dim=(-2, -1))
        fft_images = torch.fft.fftshift(fft_images, dim=(-2, -1))
        fft_images *= h
        fft_images = torch.fft.ifftshift(fft_images, dim=(-2, -1))

        filtered_images = torch.fft.ifft2(fft_images, dim=(-2, -1)).real
        return filtered_images

    def update_lr(self, epoch):
        """
        Update learning rate
        Args:
            epoch: current epoch
        """
        lr_s = self.lr_master_s.get_lr(epoch)
        lr_g = self.lr_master_g.get_lr(epoch)

        # update learning rate of model optimizer
        for param_group in self.optimizer_s.param_groups:
            param_group['lr'] = lr_s
        for param_group in self.optimizer_g.param_groups:
            param_group['lr'] = lr_g

    def loss_fn_kd(self, output, labels, teacher_outputs):
        """
        Compute loss function for knowledge distillation
        Args:
            output: student output
            labels: labels
            teacher_outputs: teacher output
        """
        criterion_d = nn.CrossEntropyLoss().cuda()
        alpha = self.settings.alpha
        tau = self.settings.temperature
        a = F.log_softmax(output / tau, dim=1) + 1e-7
        b = F.softmax(teacher_outputs / tau, dim=1)
        c = alpha * tau * tau
        d = criterion_d(output, labels)
        kd_loss = self.kl_loss(a, b) * c
        return kd_loss, d

    def loss_fa(self):
        """
        Compute feature alignment loss
        """
        fa = torch.zeros(1).to(self.args.local_rank)
        for l, lth_activation in enumerate(self.activation):
            fa += (lth_activation - self.activation_teacher[l]).pow(2).mean()
        fa = self.settings.lam * fa
        return fa

    def update_cam(self):
        """
        Update class activation map (CAM)
        """
        if self.settings.dataset == "imagenet":
            self.student_dict = {
                "type": "resnet",
                "arch": self.model,
                "layer_name": "stage4",
                "input_size": (224, 224)
            }
        else:
            self.student_dict = {
                "type": "resnet",
                "arch": self.model,
                "layer_name": "stage4",
                "input_size": (32, 32)
            }

        if self.args.cam_type == 'gradcam':
            self.cam_student = GradCAM(self.student_dict, True)
        # elif self.args.cam_type == 'cam':
        #     self.cam_student = CAM(self.teacher_dict, True)
        elif self.args.cam_type == 'gradcampp':
            self.cam_student = GradCAMpp(self.student_dict, True)

    def loss_cam(self, images):
        """
        Compute class activation map (CAM) loss
        Args:
            images: input images
        """
        assert not torch.isnan(images).any()
        mask_teacher, _ = self.cam_teacher(images, retain_graph=True)
        mask_student, _ = self.cam_student(images, retain_graph=True)

        assert not torch.isnan(mask_teacher).any(), "NaN values in mask_teacher"
        assert not torch.isnan(mask_student).any(), "NaN values in mask_student"
        loss = F.mse_loss(mask_teacher, mask_student)
        if torch.isnan(loss):
            print("NaN detected!")
            print("mask_teacher:", mask_teacher)
            print("mask_student:", mask_student)
            raise ValueError("NaN detected!")

        return F.mse_loss(mask_teacher, mask_student)

    def _get_hf_mask(self, height, width, device):
        key = (height, width, str(device), float(self.args.hf_cutoff))
        if key in self._hf_masks:
            return self._hf_masks[key]

        y, x = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing='ij'
        )
        cy, cx = height // 2, width // 2
        dist = torch.sqrt((y - cy).float().pow(2) + (x - cx).float().pow(2))
        max_dist = float(min(height, width)) / 2.0
        norm_radius = dist / (max_dist + 1e-8)
        hf_mask = norm_radius >= float(self.args.hf_cutoff)
        self._hf_masks[key] = hf_mask
        return hf_mask

    def _compute_hf_ratio(self, images):
        # images: [B, C, H, W]
        _, _, h, w = images.shape
        fft = torch.fft.fftshift(torch.fft.fft2(images, dim=(-2, -1)), dim=(-2, -1))
        power = fft.abs().pow(2)  # [B, C, H, W]
        hf_mask = self._get_hf_mask(h, w, images.device)
        hf_energy = power[..., hf_mask].sum(dim=-1)  # [B, C]
        total_energy = power.sum(dim=(-2, -1)).clamp_min(1e-12)  # [B, C]
        ratio = (hf_energy / total_energy).mean()  # scalar
        return ratio.item(), power.mean(dim=(0, 1))  # spectrum map [H, W]

    def _save_generator_analysis(self, epoch, iteration, images, spectrum_map):
        if self.gen_analysis_root is None:
            return

        # Save image grid
        images_vis = ((images.detach().cpu() + 1.0) * 0.5).clamp(0, 1)
        image_path = os.path.join(self.gen_vis_root, f"e{epoch:03d}_i{iteration:03d}_images.png")
        save_image(images_vis[:16], image_path, nrow=4, padding=2)

        # Save log-magnitude spectrum heatmap
        spec = torch.log1p(spectrum_map.detach().cpu())
        spec = (spec - spec.min()) / (spec.max() - spec.min() + 1e-12)
        spec_path = os.path.join(self.gen_vis_root, f"e{epoch:03d}_i{iteration:03d}_spectrum.png")
        save_image(spec.unsqueeze(0), spec_path)

    def _append_generator_metric(self, epoch, iteration, loss_g, loss_one_hot, bns_loss, hf_ratio, teacher_acc):
        if self.gen_log_path is None:
            return
        with open(self.gen_log_path, "a", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow([
                int(epoch), int(iteration),
                float(loss_g), float(loss_one_hot), float(bns_loss),
                float(hf_ratio), float(teacher_acc)
            ])

    @staticmethod
    def _tensor_to_pil_rgb(tensor_chw):
        # tensor_chw: [3, H, W], range [0, 1]
        arr = tensor_chw.permute(1, 2, 0).cpu().numpy()
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    @staticmethod
    def _gray_to_heatmap(gray_hw):
        # gray_hw: [H, W], range [0, 1]
        x = np.clip(gray_hw, 0.0, 1.0)
        r = np.clip(1.8 * x - 0.2, 0.0, 1.0)
        g = np.clip(1.8 * (1.0 - np.abs(x - 0.5) * 2.0) - 0.2, 0.0, 1.0)
        b = np.clip(1.8 * (1.0 - x) - 0.2, 0.0, 1.0)
        heat = np.stack([r, g, b], axis=-1)
        return (heat * 255.0).astype(np.uint8)

    def _compute_radial_profile(self, spectrum_map, bins=48):
        # spectrum_map: [H, W] torch tensor
        spec = spectrum_map.detach().cpu().numpy().astype(np.float64)
        h, w = spec.shape
        yy, xx = np.indices((h, w))
        cy, cx = h // 2, w // 2
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        rr = rr / (min(h, w) / 2.0 + 1e-12)
        rr = np.clip(rr, 0.0, 1.0)
        edges = np.linspace(0.0, 1.0, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        prof = np.zeros(bins, dtype=np.float64)
        for b in range(bins):
            m = (rr >= edges[b]) & (rr < edges[b + 1])
            prof[b] = spec[m].mean() if np.any(m) else 0.0
        return centers, prof

    def _render_profile_plot(self, radius, values, width=680, height=300,
                             title="Amplitude Distribution over Frequency"):
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        ml, mr, mt, mb = 56, 20, 30, 40
        x0, y0 = ml, mt
        x1, y1 = width - mr, height - mb
        draw.rectangle([x0, y0, x1, y1], outline="black", width=1)
        draw.text((10, 6), title, fill="black")

        # Highlight high-frequency zone for quick visual comparison.
        hf_x = int(x0 + float(self.args.hf_cutoff) * (x1 - x0))
        draw.rectangle([hf_x, y0, x1, y1], fill=(250, 240, 240), outline=None)
        draw.line([(hf_x, y0), (hf_x, y1)], fill=(180, 80, 80), width=1)

        v = values.astype(np.float64)
        vmin, vmax = float(v.min()), float(v.max())
        denom = max(vmax - vmin, 1e-12)
        v_norm = (v - vmin) / denom

        points = []
        for r, vn in zip(radius, v_norm):
            px = int(x0 + r * (x1 - x0))
            py = int(y1 - vn * (y1 - y0))
            points.append((px, py))
        if len(points) >= 2:
            draw.line(points, fill=(220, 30, 30), width=2)
        draw.text((x0 - 8, y1 + 8), "0.0", fill="black")
        draw.text((x1 - 18, y1 + 8), "1.0", fill="black")
        draw.text((x0 + (x1 - x0) // 2 - 28, y1 + 8), "Frequency", fill="black")
        draw.text((10, y0 + 4), "Amplitude", fill="black")
        draw.text((hf_x + 6, y0 + 4), "HF", fill=(180, 80, 80))
        return canvas

    def _save_paper_panel(self, epoch, iteration, images, spectrum_map):
        if self.gen_paper_root is None:
            return

        images_vis = ((images.detach().cpu() + 1.0) * 0.5).clamp(0, 1)
        grid = make_grid(images_vis[:16], nrow=4, padding=2)
        grid_img = self._tensor_to_pil_rgb(grid).resize((320, 320), Image.BILINEAR)

        mean_img_t = images_vis.mean(dim=0)
        mean_img = self._tensor_to_pil_rgb(mean_img_t).resize((320, 320), Image.BILINEAR)

        radius, profile = self._compute_radial_profile(spectrum_map, bins=48)
        profile_plot = self._render_profile_plot(radius, profile, width=680, height=300)
        profile_plot.save(
            os.path.join(self.gen_paper_root, f"freq_curve_e{epoch:03d}_i{iteration:03d}.png")
        )

        profile_csv = os.path.join(self.gen_profile_root, f"e{epoch:03d}_i{iteration:03d}_radial.csv")
        with open(profile_csv, "w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["radius_norm", "power"])
            for r, p in zip(radius, profile):
                writer.writerow([float(r), float(p)])

        canvas = Image.new("RGB", (1040, 700), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 10), "Generated Samples (16)", fill="black")
        draw.text((360, 10), "Mean Image", fill="black")
        draw.text((20, 358), "Amplitude Distribution over Frequency", fill="black")
        draw.text((20, 670),
                  f"epoch={epoch}, iter={iteration}, lambda_onehot_gen={self.args.lambda_onehot_gen}, "
                  f"lambda_bn_gen={self.args.lambda_bn_gen}", fill="black")

        canvas.paste(grid_img, (20, 30))
        canvas.paste(mean_img, (360, 30))
        canvas.paste(profile_plot, (20, 380))

        panel_path = os.path.join(self.gen_paper_root, f"panel_e{epoch:03d}_i{iteration:03d}.png")
        canvas.save(panel_path)

    def forward(self, images, teacher_outputs, labels=None, mask_selce=None):
        """
        Forward pass
        Args:
            images: input images
            teacher_outputs: teacher outputs
            labels: labels
            mask_selce: mask for selective cross-entropy  # TODO: Check this descriptsion
        """
        output = self.model(images)
        loss_kl, loss_ce = self.loss_fn_kd(output, labels, teacher_outputs)
        if mask_selce is not None:
            mask_selce = mask_selce.bool()
            masked_output = torch.where(mask_selce.unsqueeze(-1),
                                        output, torch.tensor(0.).to(output.device))
            masked_labels = torch.where(mask_selce, labels, torch.tensor(0).to(labels.device))
            loss_ce = self.criterion(masked_output, masked_labels)
        loss_fa = self.loss_fa()

        return output, loss_kl, loss_fa, loss_ce

    def backward_g(self, loss_g):
        """
        Backward pass for generator
        Args:
            loss_g: loss for generator
        """
        self.optimizer_g.zero_grad()
        loss_g.backward()
        self.optimizer_g.step()

    def backward_s(self, loss_s):
        """
        Backward pass for student model
        Args:
            loss_s: loss for student model
        """
        self.optimizer_s.zero_grad()
        loss_s.backward()
        self.optimizer_s.step()

    def backward(self, loss):
        """
        Backward pass for both generator and student model
        Args:
            loss: loss
        """
        self.optimizer_g.zero_grad()
        self.optimizer_s.zero_grad()
        loss.backward()
        self.optimizer_g.step()
        self.optimizer_s.step()

    def reduce_minmax(self):
        """
        Reduce min and max values
        """
        for m in self.model.module.modules():
            if isinstance(m, QuantAct):
                dist.all_reduce(m.x_min, op=dist.ReduceOp.SUM)
                dist.all_reduce(m.x_max, op=dist.ReduceOp.SUM)
                m.x_min = m.x_min / dist.get_world_size()
                m.x_max = m.x_max / dist.get_world_size()

    def spatial_attention(self, x):
        """
        Compute spatial attention
        Args:
            x: input tensor
        """
        return F.normalize(x.pow(2).mean([1]).view(x.size(0), -1))

    def channel_attention(self, x):
        """
        Compute channel attention
        Args:
            x: input tensor
        """
        return F.normalize(x.pow(2).mean([2,3]).view(x.size(0), -1))

    def hook_activation_teacher(self, module, _input, output):
        """
        Hook activation for teacher model
        Args:
            module: target module
            _input: input
            output: output
        """
        self.activation_teacher.append(self.channel_attention(output.clone()))

    def hook_activation(self, module, _input, output):
        """
        Hook activation
        Args:
            module: target module
            _input: input
            output: output
        """
        self.activation.append(self.channel_attention(output.clone()))

    def hook_fn_forward(self,module, _input, output):
        """
        Hook forward function
        Args:
            module: target module
            _input: input
            output: output
        """
        _input = _input[0]
        mean = _input.mean([0, 2, 3])
        # use biased var in train
        var = _input.var([0, 2, 3], unbiased=False)

        self.mean_list.append(mean)
        self.var_list.append(var)
        self.teacher_running_mean.append(module.running_mean)
        self.teacher_running_var.append(module.running_var)

    def train(self, epoch, direct_dataload=None):
        """
        Train the model
        Args:
            epoch: current epoch
            direct_dataload: direct data loader
        """
        top1_error = utils.AverageMeter()
        top1_loss = utils.AverageMeter()
        top5_error = utils.AverageMeter()
        fp_acc = utils.AverageMeter()

        # Keep the original 200 updates/epoch by default.  Proxy runs may
        # reduce the total epoch count without changing the per-epoch budget,
        # or explicitly override this value for cheaper exploratory checks.
        iters = self.args.train_iters
        self.update_lr(epoch)

        self.model.eval()
        self.model_teacher.eval()
        self.generator.train()

        if epoch==0:
            for m in self.model_teacher.module.modules():
                if isinstance(m, nn.SyncBatchNorm):
                    handle = m.register_forward_hook(self.hook_fn_forward)
                    self.handle_list.append(handle)

        if epoch == 4:
            for handle in self.handle_list:
                handle.remove()
            self.reduce_minmax()

            for m in self.model_teacher.module.modules():
                if isinstance(m, ResUnit):
                    m.body.register_forward_hook(self.hook_activation_teacher)
                elif isinstance(m, DwsConvBlock):
                    m.pw_conv.bn.register_forward_hook(self.hook_activation_teacher)
                elif isinstance(m, LinearBottleneck):
                    m.conv3.register_forward_hook(self.hook_activation_teacher)

            for m in self.model.module.modules():
                if isinstance(m, ResUnit):
                    m.body.register_forward_hook(self.hook_activation)
                elif isinstance(m, DwsConvBlock):
                    m.pw_conv.bn.register_forward_hook(self.hook_activation)
                elif isinstance(m, LinearBottleneck):
                    m.conv3.register_forward_hook(self.hook_activation)

            self.generator = self.generator.cpu()
            self.optimizer_g.zero_grad()

        if direct_dataload is not None:
            direct_dataload.sampler.set_epoch(epoch)
            iterator = iter(direct_dataload)

        for i in range(iters):
            # self.update_cam()

            if epoch < 4:
                z = Variable(torch.randn(16,
                                         self.settings.latent_dim)).to(self.args.local_rank)
                labels = Variable(torch.randint(0, self.settings.num_classes,
                                                (16,))).to(self.args.local_rank)
                z = z.contiguous()
                labels = labels.contiguous()
                images = self.generator(z, labels)

                self.mean_list.clear()
                self.var_list.clear()
                output_teacher_batch = self.model_teacher(images)

                loss_one_hot = self.criterion(output_teacher_batch, labels)
                bns_loss = torch.zeros(1).to(self.args.local_rank)
                for j, ith_mean in enumerate(self.mean_list):
                    bns_loss += self.mse_loss(ith_mean, self.teacher_running_mean[j]) + \
                        self.mse_loss(self.var_list[j], self.teacher_running_var[j])

                bns_loss = bns_loss / len(self.mean_list)
                loss_g = self.args.lambda_onehot_gen * loss_one_hot + \
                         self.args.lambda_bn_gen * bns_loss
                self.backward_g(loss_g)
                output = self.model(images.detach())
                loss_s = torch.zeros(1).to(self.args.local_rank)

                hf_ratio, spectrum_map = self._compute_hf_ratio(images.detach())
            else:
                try:
                    images, labels = next(iterator)
                except:
                    iterator = iter(direct_dataload)
                    images, labels = next(iterator)
                if self.args.few_shot: # Real samples do not utilize low-pass filter
                    pass
                else:
                    images = self.apply_filters(images, self.args.d_zero)
                if torch.isnan(images).any():
                    images = torch.nan_to_num(images)
                images, labels = images.to(self.args.local_rank), labels.to(self.args.local_rank)

                self.activation_teacher.clear()
                self.activation.clear()

                images.requires_grad = True

                output_teacher_batch = self.model_teacher(images)

                if self.args.selce:
                    prob_true_label = torch.gather(
                        F.softmax(output_teacher_batch, dim=1), 1, labels.unsqueeze(1)).squeeze()
                    difficulty = 1 - prob_true_label
                    mask_selce = (difficulty < self.args.tau_selce).long()
                else:
                    mask_selce = None

                losses = self.forward(images, output_teacher_batch, labels, mask_selce)
                output = losses[0]
                loss_kl = losses[1]
                loss_fa = losses[2]
                loss_ce = losses[3]

                loss_s = loss_kl + self.args.lambda_ce * loss_ce + loss_fa

                perturbation = torch.sgn(torch.autograd.grad(loss_s, images, retain_graph=True)[0])
                self.activation_teacher.clear()
                self.activation.clear()
                with torch.no_grad():
                    images_perturbed = images + self.settings.eps * perturbation
                    output_teacher_batch_perturbed = self.model_teacher(images_perturbed.detach())

                losses = self.forward(images_perturbed.detach(),
                                      output_teacher_batch_perturbed.detach(),
                                      labels,
                                      mask_selce)
                loss_kl_perturbed = losses[1]
                loss_fa_perturbed = losses[2]
                loss_ce_perturbed = losses[3]

                loss_s_perturbed = loss_kl_perturbed + \
                                   self.args.lambda_ce * loss_ce_perturbed + \
                                   loss_fa_perturbed if self.settings.dataset == "imagenet" \
                                   else loss_kl_perturbed + self.args.lambda_ce * loss_ce_perturbed

                loss_cam = self.loss_cam(images)

                loss_s = loss_s + \
                         self.args.lambda_pert * loss_s_perturbed + \
                         self.args.lambda_cam * loss_cam

                self.optimizer_s.zero_grad()
                loss_s.backward()
                self.optimizer_s.step()
                hf_ratio = 0.0
                spectrum_map = None

            single_error, single_loss, single5_error = utils.compute_singlecrop(
                outputs=output, labels=labels,
                loss=loss_s, top5_flag=True)

            top1_error.update(single_error, images.size(0))
            top1_loss.update(single_loss, images.size(0))
            top5_error.update(single5_error, images.size(0))

            gt = labels.data.cpu().numpy()
            d_acc = np.mean(np.argmax(output_teacher_batch.data.cpu().numpy(), axis=1) == gt)
            fp_acc.update(d_acc)

            if epoch < 4:
                log_message = (
                    f"[Epoch {epoch + 1}/{self.settings.num_epochs}] [Batch {i + 1}/{iters}] "
                    f"[train acc: {100 * fp_acc.avg:.4f}%] G loss: {loss_g.item():.2f} "
                    f"One-hot loss: {loss_one_hot.item():.2f} BNS_loss: {bns_loss.item():.2f} "
                    f"HF ratio: {hf_ratio:.4f}"
                    )

                if self.is_main_process and getattr(self.args, "save_gen_analysis", True):
                    self._append_generator_metric(
                        epoch=epoch, iteration=i, loss_g=loss_g.item(),
                        loss_one_hot=loss_one_hot.item(), bns_loss=bns_loss.item(),
                        hf_ratio=hf_ratio, teacher_acc=float(d_acc)
                    )
                    if i % max(1, self.args.gen_vis_interval) == 0 and spectrum_map is not None:
                        self._save_generator_analysis(epoch, i, images, spectrum_map)
                        self._save_paper_panel(epoch, i, images, spectrum_map)

            else:
                log_message = (
                    f"[Epoch {epoch + 1}/{self.settings.num_epochs}] [Batch {i+1}/{iters}] "
                    f"[train acc: {100 * fp_acc.avg:.4f}%] [loss: {loss_s.item():.2f}] "
                    f"loss KL: {loss_kl.item():.2f} "
                    f"loss CE: {self.args.lambda_ce * loss_ce.item():.2f} "
                    f"loss FA: {loss_fa.item():.2f} "
                    f"loss CAM: {self.args.lambda_cam * loss_cam:.2f} "
                    f"loss KLp: {loss_kl_perturbed.item():.2f} "
                    f"loss CEp: {self.args.lambda_ce * loss_ce_perturbed.item():.2f} "
                    f"loss FAp: {loss_fa_perturbed.item():.2f}"
                )

            self.logger.info(log_message)
            print(log_message)

        return top1_error.avg, top1_loss.avg, top5_error.avg


    def test(self, epoch):
        """
        Test the model
        Args:
            epoch: current epoch
        """
        top1_error = utils.AverageMeter()
        top1_loss = utils.AverageMeter()
        top5_error = utils.AverageMeter()

        self.model.eval()
        self.model_teacher.eval()

        iters = len(self.test_loader)
        with torch.no_grad():
            for i, (images, labels) in enumerate(self.test_loader):

                labels = labels.to(self.args.local_rank)
                images = images.to(self.args.local_rank)
                output = self.model(images)
                loss = torch.ones(1)
                self.mean_list.clear()
                self.var_list.clear()

                single_error, single_loss, single5_error = utils.compute_singlecrop(
                    outputs=output, loss=loss,
                    labels=labels, top5_flag=True)

                top1_error.update(single_error, images.size(0))
                top1_loss.update(single_loss, images.size(0))
                top5_error.update(single5_error, images.size(0))

                self.logger.info(
                    f"[Epoch {epoch + 1}/{self.settings.num_epochs}] "
                    f"[Batch {i + 1}/{iters}] "
                    f"[acc: {100.00 - top1_error.avg:.4f}]"
                )

                print(
                    f"[Epoch {epoch + 1}/{self.settings.num_epochs}] "
                    f"[Batch {i + 1}/{iters}] "
                    f"[acc: {100.00-top1_error.avg:.4f}]"
                )

        self.run_count += 1

        return top1_error.avg, top1_loss.avg, top5_error.avg
