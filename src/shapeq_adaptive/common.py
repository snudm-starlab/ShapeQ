"""Shared helpers for adaptive ShapeQ generation."""

import torch
import torch.nn.functional as F


class AdaptiveCommonMixin:
    @staticmethod
    def _target_logit_margin(logits, labels):
        """Target logit - strongest non-target logit, per sample."""
        target = logits.gather(1, labels.view(-1, 1)).squeeze(1)
        target_mask = F.one_hot(
            labels, num_classes=logits.shape[1]).to(dtype=torch.bool)
        strongest_other = logits.masked_fill(
            target_mask, float('-inf')).max(dim=1).values
        return target - strongest_other
