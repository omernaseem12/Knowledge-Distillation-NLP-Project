"""
Unit tests for the knowledge distillation loss (M3).

Checks from the blueprint:
A. Identical student/teacher logits → KL term ≈ 0
B. alpha = 1 → loss equals ordinary cross-entropy
C. Gradients update the student only (teacher logits get no grad)
D. Loss is a valid scalar tensor
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Make src/ importable when running: pytest tests/
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from losses import kd_loss  # noqa: E402


def _make_batch(batch_size: int = 4, num_classes: int = 2, seed: int = 0):
    """Small fake batch of logits + labels for tests."""
    g = torch.Generator().manual_seed(seed)
    student = torch.randn(batch_size, num_classes, generator=g, requires_grad=True)
    teacher = torch.randn(batch_size, num_classes, generator=g)
    labels = torch.randint(0, num_classes, (batch_size,), generator=g)
    return student, teacher, labels


def test_d_loss_is_valid_scalar():
    """D: kd_loss returns a finite 0-dim (scalar) tensor."""
    student, teacher, labels = _make_batch()
    loss = kd_loss(student, teacher, labels, T=2.0, alpha=0.5)

    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0, f"Expected scalar, got shape {tuple(loss.shape)}"
    assert torch.isfinite(loss).item(), f"Loss is not finite: {loss}"


def test_a_identical_logits_give_near_zero_kl():
    """
    A: When student logits == teacher logits, the soft KL term should be ~0.

    With alpha=0 the total loss is only the KL term, so the whole loss ≈ 0.
    """
    student, _, labels = _make_batch()
    # Same values; student still needs grad for a realistic setup
    teacher = student.detach().clone()

    loss = kd_loss(student, teacher, labels, T=2.0, alpha=0.0)
    assert loss.item() == 0.0 or abs(loss.item()) < 1e-6, (
        f"Expected KL≈0 when logits match, got {loss.item()}"
    )


def test_b_alpha_one_equals_cross_entropy():
    """B: alpha=1 → loss must match plain cross_entropy(student, labels)."""
    student, teacher, labels = _make_batch()

    loss_kd = kd_loss(student, teacher, labels, T=4.0, alpha=1.0)
    loss_ce = F.cross_entropy(student, labels)

    assert torch.allclose(loss_kd, loss_ce, atol=1e-6), (
        f"alpha=1 mismatch: kd={loss_kd.item()}, ce={loss_ce.item()}"
    )


def test_c_gradients_update_student_only():
    """
    C: Backprop should fill student.grad and leave teacher without grad.

    Even if teacher_logits.requires_grad=True, kd_loss detaches the teacher.
    """
    g = torch.Generator().manual_seed(1)
    student = torch.randn(4, 2, generator=g, requires_grad=True)
    teacher = torch.randn(4, 2, generator=g, requires_grad=True)
    labels = torch.randint(0, 2, (4,), generator=g)

    loss = kd_loss(student, teacher, labels, T=2.0, alpha=0.5)
    loss.backward()

    assert student.grad is not None, "Student should receive gradients"
    assert torch.isfinite(student.grad).all(), "Student gradients should be finite"
    assert student.grad.abs().sum().item() > 0, "Student gradients should be non-zero"

    # Teacher was detached inside kd_loss, so no gradient accumulates on it
    assert teacher.grad is None, (
        "Teacher logits must not receive gradients (distillation target is fixed)"
    )


def test_temperature_scaling_changes_soft_term():
    """Extra sanity: different T with alpha=0 should generally change the loss."""
    student, teacher, labels = _make_batch(seed=3)
    # Force different student/teacher so KL is not trivially zero
    teacher = teacher + 1.5

    loss_t1 = kd_loss(student, teacher, labels, T=1.0, alpha=0.0)
    loss_t4 = kd_loss(student, teacher, labels, T=4.0, alpha=0.0)

    assert not torch.allclose(loss_t1, loss_t4, atol=1e-6), (
        "Expected soft loss to change when T changes"
    )
