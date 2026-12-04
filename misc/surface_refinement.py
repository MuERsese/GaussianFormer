"""Move learned Gaussians toward depth-supported surfaces with a prediction guard."""
from itertools import product

import numpy as np
from scipy.ndimage import generate_binary_structure, binary_dilation
from scipy.spatial import cKDTree
import torch


def prediction_change(reference, candidate, num_classes, empty_class):
    """Jaccard distances between the two predictions, with no labels required."""
    ids = reference.ravel() * num_classes + candidate.ravel()
    counts = np.bincount(ids, minlength=num_classes**2).reshape(num_classes, num_classes)
    intersection = np.diag(counts)
    union = counts.sum(axis=0) + counts.sum(axis=1) - intersection
    is_occupied = np.arange(num_classes) != empty_class
    defined = is_occupied & (union > 0)
    semantic = float(np.mean((union[defined] - intersection[defined]) / union[defined])) if defined.any() else 0.
    occupied_union = counts.sum() - counts[empty_class, empty_class]
    occupied_intersection = counts[np.ix_(is_occupied, is_occupied)].sum()
    occupancy = float((occupied_union - occupied_intersection) / occupied_union) if occupied_union else 0.
    return dict(semantic=semantic, occupancy=occupancy, changed_voxels=int(counts.sum() - intersection.sum()))


def supported_depth_points(surface_points, prediction, origin, voxel_size):
    cells = (surface_points - origin) / voxel_size
    inside = (np.isfinite(cells).all(axis=1) & (cells >= 0).all(axis=1)
              & (cells < prediction.shape).all(axis=1))
    points = surface_points[inside]
    grid = cells[inside].astype(np.intp)
    return points, grid, prediction[tuple(grid.T)]


def surface_displacements(means, classes, surface_points, prediction, origin, voxel_size,
                          surface_classes):
    """Find nearby visible depth support of the same predicted semantic class."""
    points, _, surface_labels = supported_depth_points(surface_points, prediction, origin, voxel_size)
    displacements = np.zeros_like(means)
    finite = np.isfinite(means).all(axis=1)
    radius = 2 * np.linalg.norm(voxel_size)
    max_move = min(voxel_size)
    for label in surface_classes:
        targets = points[surface_labels == label]
        slots = np.flatnonzero((classes == label) & finite)
        if not (len(targets) and len(slots)):
            continue
        distance, nearest = cKDTree(targets).query(means[slots], distance_upper_bound=radius)
        supported = np.isfinite(distance) & (distance > 0)
        slots = slots[supported]
        delta = targets[nearest[supported]] - means[slots]
        displacements[slots] = delta * np.minimum(1., max_move / distance[supported])[:, None]
    return displacements


def empty_support_slots(means, scales, prediction, origin, voxel_size, empty_class,
                        scale_multiplier):
    """Find Gaussian splat boxes containing only predicted empty voxels."""
    origin = origin.astype(means.dtype)
    spacing = voxel_size.astype(means.dtype)
    centers = ((means - origin) / spacing).astype(np.intp)
    radius = np.ceil(scales.max(axis=1, keepdims=True) * scale_multiplier / spacing).astype(np.intp)
    shape = np.asarray(prediction.shape)
    low = np.clip(centers - radius, 0, shape)
    high = np.clip(centers + radius + 1, 0, shape)
    prefix = np.pad(prediction != empty_class, ((1, 0),) * 3)
    for axis in range(3):
        prefix = prefix.cumsum(axis=axis, dtype=np.int32)
    occupied = np.zeros(len(means), dtype=np.int32)
    for corner in product((0, 1), repeat=3):
        ijk = np.where(corner, high, low)
        occupied += (-1)**(3 - sum(corner)) * prefix[tuple(ijk.T)]
    return (occupied == 0) & ((centers >= 0) & (centers < shape)).all(axis=1)


def reassignment_displacements(means, classes, reusable, strength, surface_points, prediction,
                               origin, voxel_size, surface_classes):
    """Relocate weak empty-space Gaussians to distinct supported surface cells."""
    points, grid, surface_labels = supported_depth_points(surface_points, prediction, origin, voxel_size)
    displacements = np.zeros_like(means)
    for label in surface_classes:
        sources = np.flatnonzero(reusable & (classes == label))
        matches = surface_labels == label
        if not len(sources) or not matches.any():
            continue
        _, distinct = np.unique(grid[matches], axis=0, return_index=True)
        targets = points[matches][distinct]
        existing = means[(classes == label) & ~reusable]
        if len(existing):
            distance = cKDTree(existing).query(targets)[0]
            targets = targets[np.argsort(-distance, kind='stable')]
        count = min(len(sources), len(targets))
        donors = sources[np.argsort(strength[sources], kind='stable')[:count]]
        displacements[donors] = targets[:count] - means[donors]
    return displacements


class SurfaceRefinement:
    """Apply the largest local shift that passes an unlabeled prediction budget."""

    def __init__(self, origin, voxel_size, num_classes, empty_class, surface_classes=None,
                 max_prediction_change=.005, group_by_class=False, reuse_scale_multiplier=None):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.voxel_size = np.broadcast_to(np.asarray(voxel_size, dtype=np.float64), (3,))
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError('Expected finite XYZ grid origin')
        if not np.isfinite(self.voxel_size).all() or (self.voxel_size <= 0).any():
            raise ValueError('Expected positive grid spacing')
        if not 0 <= empty_class < num_classes or not 0 <= max_prediction_change <= 1:
            raise ValueError('Invalid empty class or prediction change budget')
        self.num_classes = num_classes
        self.empty_class = empty_class
        self.surface_classes = (tuple(i for i in range(num_classes) if i != empty_class)
                                if surface_classes is None else tuple(surface_classes))
        if not self.surface_classes or any(
                i == empty_class or not 0 <= i < num_classes for i in self.surface_classes):
            raise ValueError('Choose valid occupied semantic classes')
        self.max_prediction_change = max_prediction_change
        self.reuse_scale_multiplier = reuse_scale_multiplier
        self.group_by_class = group_by_class or reuse_scale_multiplier is not None

    @torch.inference_mode()
    def __call__(self, gaussian, prediction, surface_points, resplat):
        """Return the actual Gaussian and occupancy from the accepted forward."""
        width = gaussian.semantics.shape[-1]
        if gaussian.means.shape[0] != 1 or width not in (self.num_classes - 1, self.num_classes):
            raise ValueError('Surface refinement requires one scene and compatible semantic logits')
        means = gaussian.means[0].cpu().numpy()
        classes = gaussian.semantics[0].argmax(dim=-1).cpu().numpy()
        if width == self.num_classes - 1:
            classes += classes >= self.empty_class
        if self.reuse_scale_multiplier is not None:
            scales = gaussian.scales[0].cpu().numpy()
            reusable = empty_support_slots(means, scales, prediction, self.origin, self.voxel_size,
                                           self.empty_class, self.reuse_scale_multiplier)
            strength = gaussian.semantics[0].abs().sum(dim=1).cpu().numpy()
            if gaussian.opacities.numel():
                strength *= gaussian.opacities[0, :, 0].cpu().numpy()
            delta = reassignment_displacements(means, classes, reusable, strength, surface_points,
                                               prediction, self.origin, self.voxel_size, self.surface_classes)
        else:
            delta = surface_displacements(means, classes, surface_points, prediction, self.origin,
                                          self.voxel_size, self.surface_classes)
        lengths = np.linalg.norm(delta, axis=1)
        proposed = np.flatnonzero(lengths > 0)
        stats = dict(proposed_centers=len(proposed), moved_centers=0, step=0.,
                     displacement_sum_m=0., semantic=0., occupancy=0., changed_voxels=0,
                     resplats=0, accepted_groups=0)
        if not len(proposed):
            return gaussian, prediction, stats
        lower = self.origin.astype(np.float32)
        extent = np.asarray(prediction.shape, dtype=np.float32) * self.voxel_size.astype(np.float32)
        # Keep converted float32 means inside the original half-open grid.
        upper = np.nextafter(lower + np.nextafter(extent, np.float32(-np.inf)), np.float32(-np.inf))
        if self.group_by_class:
            groups = [proposed[classes[proposed] == label] for label in np.unique(classes[proposed])]
            groups.sort(key=lambda group: lengths[group].sum(), reverse=True)
            max_resplats = 16
        else:
            groups = [proposed]
            max_resplats = 4

        best_gaussian, best_prediction, best_means = gaussian, prediction, means
        for group in groups:
            if self.reuse_scale_multiplier is not None:
                ranked = group[np.argsort(strength[group], kind='stable')]
                sizes = dict.fromkeys((len(ranked), (len(ranked) + 1) // 2, (len(ranked) + 3) // 4, 1))
                options = [(ranked[:size], 1.) for size in sizes]
            else:
                options = [(group, step) for step in (1., .5, .25, .125)]
            for slots, step in options:
                if stats['resplats'] == max_resplats:
                    break
                adjusted = best_means.copy()
                adjusted[slots] = np.clip(means[slots] + step * delta[slots], lower, upper)
                if np.array_equal(adjusted[slots], means[slots]):
                    continue
                moved = gaussian._replace(means=gaussian.means.new_tensor(adjusted[None]))
                candidate = resplat(moved)
                stats['resplats'] += 1
                change = prediction_change(prediction, candidate, self.num_classes, self.empty_class)
                if max(change['semantic'], change['occupancy']) <= self.max_prediction_change:
                    best_gaussian, best_prediction, best_means = moved, candidate, adjusted
                    stats.update(change, step=max(step, stats['step']))
                    stats['accepted_groups'] += 1
                    break
        displacement = np.linalg.norm(best_means - means, axis=1)
        stats.update(moved_centers=int((displacement > 0).sum()),
                     displacement_sum_m=float(displacement.sum()))
        return best_gaussian, best_prediction, stats


def surface_distances(before, after, labels, valid, origin, voxel_size, surface_classes, empty_class):
    """Compare center alignment to annotated object cells that border valid empty space."""
    adjacent_empty = binary_dilation((labels == empty_class) & valid, generate_binary_structure(3, 1))
    boundary = np.argwhere(np.isin(labels, surface_classes) & valid & adjacent_empty)
    if not len(boundary):
        return dict(boundary_voxels=0, centers=0, before_l1_sum=0., after_l1_sum=0.,
                    before_near=0, after_near=0, scored_moves=0,
                    moved_before_l1_sum=0., moved_after_l1_sum=0.)
    tree = cKDTree(origin + (boundary + .5) * voxel_size)
    finite = np.isfinite(before).all(axis=1) & np.isfinite(after).all(axis=1)
    first, second = (tree.query(points[finite], p=1)[0] for points in (before, after))
    moved = np.any(before[finite] != after[finite], axis=1)
    threshold = float(min(voxel_size))
    return dict(boundary_voxels=int(len(boundary)), centers=int(finite.sum()),
                before_l1_sum=float(first.sum()), after_l1_sum=float(second.sum()),
                before_near=int((first <= threshold).sum()), after_near=int((second <= threshold).sum()),
                scored_moves=int(moved.sum()), moved_before_l1_sum=float(first[moved].sum()),
                moved_after_l1_sum=float(second[moved].sum()))
