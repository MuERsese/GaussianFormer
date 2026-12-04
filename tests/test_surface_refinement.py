from collections import namedtuple

import numpy as np
import torch

from misc.surface_refinement import (SurfaceRefinement, empty_support_slots, prediction_change,
                                     reassignment_displacements, surface_displacements, surface_distances)


def test_prediction_change_tracks_semantics_and_occupancy_separately():
    reference = np.array([1, 1, 2, 0])
    competing = np.array([1, 2, 2, 0])
    assert prediction_change(reference, competing, 3, 0) == dict(
        semantic=.5, occupancy=0., changed_voxels=1)
    missing = np.array([1, 1, 0, 0])
    assert prediction_change(reference, missing, 3, 0) == dict(
        semantic=.5, occupancy=1 / 3, changed_voxels=1)


def test_surface_targets_use_class_and_distance():
    centers = np.array([[.2, .5, .5], [1.1, .5, .5], [6., .5, .5]])
    classes = np.array([1, 2, 1])
    points = np.array([[.6, .5, .5], [1.2, .5, .5], [8., 0., 0.], [np.nan, 0., 0.]])
    labels = np.zeros((8, 2, 2), dtype=int)
    labels[0, 0, 0] = 1
    labels[1, 0, 0] = 2
    moved = surface_displacements(centers, classes, points, labels, np.zeros(3), np.ones(3), (1,))
    np.testing.assert_allclose(moved, [[.4, 0, 0], [0, 0, 0], [0, 0, 0]])


def test_surface_refinement_backtracks_and_returns_the_accepted_splat():
    Prediction = namedtuple('Prediction', 'means semantics')
    original = Prediction(torch.tensor([[[.2, .5, .5]]]), torch.tensor([[[1., 0.]]]))
    labels = np.array([1, 1, 0, 0]).reshape(4, 1, 1)
    point = np.array([[.9, .5, .5]])
    tested = []

    def resplat(candidate):
        tested.append(candidate)
        output = labels.copy()
        if candidate.means[0, 0, 0] > .7:
            output[1] = 2
        return output

    refine = SurfaceRefinement([0, 0, 0], 1, 3, 0, (1,), max_prediction_change=0.)
    accepted, prediction, stats = refine(original, labels, point, resplat)
    assert len(tested) == 2 and accepted is tested[-1]
    assert stats['step'] == .5 and stats['moved_centers'] == 1
    torch.testing.assert_close(accepted.means, torch.tensor([[[.55, .5, .5]]]))
    np.testing.assert_array_equal(prediction, labels)
    assert accepted.semantics is original.semantics

    rejected, prediction, stats = refine(original, labels, point, lambda _: np.zeros_like(labels))
    assert rejected is original and prediction is labels and stats['moved_centers'] == 0


def test_annotated_surface_requires_face_adjacent_valid_empty():
    labels = np.zeros((3, 3, 3), dtype=int)
    labels[1, 1, 1] = 1
    valid = np.zeros_like(labels, dtype=bool)
    valid[1, 1, 1] = valid[0, 0, 0] = True
    before, after = np.array([[.5, 1.5, 1.5]]), np.array([[1.5, 1.5, 1.5]])
    args = labels, valid, np.zeros(3), np.ones(3), (1,), 0
    assert surface_distances(before, after, *args)['boundary_voxels'] == 0
    valid[0, 1, 1] = True
    stats = surface_distances(before, after, *args)
    assert stats['boundary_voxels'] == 1
    assert stats['before_l1_sum'] == 1 and stats['after_l1_sum'] == 0


def test_grouped_refinement_can_move_one_class_within_the_original_budget():
    Prediction = namedtuple('Prediction', 'means semantics')
    original = Prediction(torch.tensor([[[.2, .5, .5], [1.2, .5, .5]]]),
                          torch.tensor([[[1., 0.], [0., 1.]]]))
    labels = np.array([1, 2, 0, 0]).reshape(4, 1, 1)
    points = np.array([[.9, .5, .5], [1.8, .5, .5]])

    def resplat(candidate):
        output = labels.copy()
        if candidate.means[0, 0, 0] > .25:
            output[0] = 0
        return output

    refine = SurfaceRefinement([0, 0, 0], 1, 3, 0, (1, 2), max_prediction_change=0., group_by_class=True)
    accepted, prediction, stats = refine(original, labels, points, resplat)
    torch.testing.assert_close(accepted.means, torch.tensor([[[.2, .5, .5], [1.8, .5, .5]]]))
    np.testing.assert_array_equal(prediction, labels)
    assert stats['accepted_groups'] == 1 and stats['moved_centers'] == 1


def test_empty_support_reassignment_uses_weak_gaussians_and_distinct_surface_cells():
    origin, spacing = np.zeros(3), np.ones(3)
    centers = np.array([[1.5, .5, .5], [5.5, .5, .5], [8.5, .5, .5]], dtype=np.float32)
    scales = np.array([[.1, .1, .1], [.6, .1, .1], [.1, .1, .1]], dtype=np.float32)
    prediction = np.zeros((12, 3, 2), dtype=int)
    prediction[1, 0, 0] = 1
    prediction[3, 0, 0] = 2
    slots = empty_support_slots(centers, scales, prediction, origin, spacing, 0, 2.)
    np.testing.assert_array_equal(slots, [False, False, True])
    smaller = empty_support_slots(centers, scales, prediction, origin, spacing, 0, 1.)
    np.testing.assert_array_equal(smaller, [False, True, True])

    points = np.array([[1.2, .5, .5], [1.8, .5, .5], [3.5, .5, .5]])
    delta = reassignment_displacements(centers, np.ones(3, dtype=int), smaller, np.array([5., 2., 1.]),
                                       points, prediction, origin, spacing, (1,))
    np.testing.assert_array_equal(delta[:2], np.zeros((2, 3)))
    np.testing.assert_allclose(centers[2] + delta[2], points[0], atol=1e-6)
