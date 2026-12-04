"""Transfer a frozen model's occupancy and conditional semantic predictions."""
import torch
import torch.nn.functional as F


def voxel_distillation(student, teacher, valid, empty_class, temperature=2.):
    if (student.ndim != 3 or student.shape != teacher.shape
            or not 0 <= empty_class < student.shape[1] or student.shape[1] < 2
            or temperature <= 0):
        raise ValueError('Expected matching [batch, classes, voxels] logits and a valid temperature and empty class')
    valid = valid.flatten(1).bool()
    if valid.shape != (student.shape[0], student.shape[2]):
        raise ValueError('The distillation mask must match the query grid')
    if not valid.any():
        return student.sum() * 0

    indices = torch.arange(student.shape[1], device=student.device) != empty_class
    pupil = student.transpose(1, 2)[valid].float() / temperature
    target = teacher.detach().transpose(1, 2)[valid].float() / temperature
    pupil_sem, target_sem = pupil[:, indices], target[:, indices]
    pupil_geo = torch.logsumexp(pupil_sem, dim=1) - pupil[:, empty_class]
    target_geo = torch.logsumexp(target_sem, dim=1) - target[:, empty_class]

    # The occupancy term averages teacher foreground and background equally.
    target_binary = torch.stack((F.logsigmoid(-target_geo), F.logsigmoid(target_geo)), dim=1)
    pupil_binary = torch.stack((F.logsigmoid(-pupil_geo), F.logsigmoid(pupil_geo)), dim=1)
    binary_prob = target_binary.exp()
    binary_loss = (binary_prob * (target_binary - pupil_binary)).sum(dim=1)
    eps = torch.finfo(binary_prob.dtype).eps
    balanced = (binary_prob / binary_prob.sum(dim=0).clamp_min(eps)).mean(dim=1)
    geometry = (binary_loss * balanced).sum()

    # The semantic term is conditional on occupancy, so empty voxels contribute
    # in proportion to the teacher's probability that an object is present.
    occupied = binary_prob[:, 1]
    target_log_sem = F.log_softmax(target_sem, dim=1)
    pupil_log_sem = F.log_softmax(pupil_sem, dim=1)
    semantic_loss = (target_log_sem.exp() * (target_log_sem - pupil_log_sem)).sum(dim=1)
    semantics = (semantic_loss * occupied).sum() / occupied.sum().clamp_min(eps)
    return (geometry + semantics) * temperature**2
