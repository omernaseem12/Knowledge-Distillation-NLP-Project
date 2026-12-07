"""
Knowledge distillation losses (Milestone M3).

Main formula from the blueprint (Section 2):

    L = alpha * CE(student, true_label)
      + (1 - alpha) * (T ** 2) * KL(
            softmax(teacher_logits / T)
            ||
            softmax(student_logits / T)
        )

In words:
- CE  = normal classification loss on the hard labels
- KL  = how far the student's soft probs are from the teacher's soft probs
- T   = temperature (T > 1 makes the soft labels smoother / softer)
- alpha = mix weight (alpha=1 → only CE; alpha=0 → only distillation)

We multiply the KL term by T^2 so the gradient size stays reasonable when T changes
(Hinton et al., 2015).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    T: float = 2.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    Combined hard-label + soft-label distillation loss.

    Parameters
    ----------
    student_logits : Tensor, shape (batch, num_classes)
        Raw scores from the student model (before softmax).
    teacher_logits : Tensor, shape (batch, num_classes)
        Raw scores from the teacher. Treated as constants (no grad).
    labels : Tensor, shape (batch,)
        True class indices (hard labels).
    T : float
        Temperature for softening both distributions.
    alpha : float
        Weight for the hard CE term. (1 - alpha) weights the soft KL term.

    Returns
    -------
    loss : scalar Tensor
        Differentiable w.r.t. the student only.
    """
    if T <= 0:
        raise ValueError(f"Temperature T must be > 0, got {T}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    # Teacher is a fixed target. Detach so no gradient flows into teacher logits
    # even if someone accidentally left requires_grad=True on them.
    teacher_logits = teacher_logits.detach()

    # ---- 1) Hard-label cross-entropy (student vs true labels) ----
    # Softmax is inside cross_entropy; we use the original (unscaled) logits here.
    ce = F.cross_entropy(student_logits, labels)

    # ---- 2) Soft-label KL at temperature T ----
    # PyTorch kl_div(input, target) expects:
    #   input  = log-probabilities  (student)
    #   target = probabilities      (teacher)
    # Direction matches the blueprint: KL(teacher || student) in probability space
    # is implemented as kl_div(log_student, teacher_probs).
    student_log_probs = F.log_softmax(student_logits / T, dim=-1)
    teacher_probs = F.softmax(teacher_logits / T, dim=-1)

    kl = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="batchmean",
    )

    # ---- 3) T^2 scaling (keeps soft-loss gradients comparable when T changes) ----
    kl = kl * (T * T)

    # ---- 4) Alpha mix ----
    loss = alpha * ce + (1.0 - alpha) * kl
    return loss
