import pytest
import torch

from loss.voxel_distillation import voxel_distillation


def test_distillation_preserves_matching_predictions_and_stops_teacher_gradient():
    target = torch.tensor([[[3., -2.], [0., 4.], [-3., 2.]]], requires_grad=True)
    student = target.detach().clone().requires_grad_()
    valid = torch.tensor([[True, True]])
    loss = voxel_distillation(student, target, valid, empty_class=1)
    torch.testing.assert_close(loss, torch.tensor(0.))
    loss.backward()
    torch.testing.assert_close(student.grad, torch.zeros_like(student))
    assert target.grad is None


def test_distillation_uses_visible_voxels_for_occupancy_and_semantics():
    teacher = torch.tensor([[[3., 1.], [0., 10.], [-3., 0.]]])
    valid = torch.tensor([[[[True, False]]]])
    student = torch.tensor([[[-3., 2.], [4., -9.], [0., 0.]]], requires_grad=True)
    loss = voxel_distillation(student, teacher, valid, empty_class=1)
    loss.backward()
    assert loss > 0
    assert student.grad[0, 0, 0] < 0 and student.grad[0, 1, 0] > 0
    torch.testing.assert_close(student.grad[..., 1], torch.zeros_like(student.grad[..., 1]))
    assert voxel_distillation(student, teacher, valid & False, empty_class=1) == 0
    with pytest.raises(ValueError, match='mask'):
        voxel_distillation(student, teacher, valid[..., :1], empty_class=1)
