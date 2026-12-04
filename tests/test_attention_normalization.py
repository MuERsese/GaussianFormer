from types import SimpleNamespace

import torch
import torch.nn as nn

from model.encoder.gaussian_encoder import deformable_module as deform
from model.encoder.gaussian_encoder import spconv3d_module as sparse


def test_original_attention_matches_unmasked_softmax(monkeypatch):
    monkeypatch.setattr(deform, 'DAF', object())
    common = dict(embed_dims=4, num_groups=2, num_levels=2, num_cams=2, use_deformable_func=True,
                  kps_generator=dict(type='SparseGaussian3DKeyPointsGenerator', pc_range=[0, 0, 0, 1, 1, 1],
                                     scale_range=[.1, .5], num_learnable_pts=2))
    reference = deform.DeformableFeatureAggregation(**common, attention_normalization='all').eval()
    visible = deform.DeformableFeatureAggregation(**common).eval()
    visible.load_state_dict(reference.state_dict())
    features = torch.randn(1, 2, 4)
    embedding = torch.randn_like(features)
    weights, mask = reference._get_weights(features, embedding)
    raw, valid = visible._get_weights(features, embedding)
    assert mask is None and valid.all()
    torch.testing.assert_close(weights, raw.flatten(2, 4).softmax(dim=2).reshape_as(raw), rtol=0, atol=0)

    points = torch.tensor([[[[.25, .5, 1.]]]])
    projection = torch.eye(4)[None, None]
    coordinates, mask = reference.project_points(points, projection)
    legacy_coords, no_mask = reference.project_points(points, projection, with_mask=False)
    torch.testing.assert_close(coordinates, legacy_coords, rtol=0, atol=0)
    assert mask.all() and no_mask is None


def test_release_sparse_grid_uses_scene_origin_and_extent(monkeypatch):
    recorded = []

    def capture(features, indices, spatial_shape, batch_size):
        recorded.append((indices[:, 1:].tolist(), spatial_shape.tolist()))
        return SimpleNamespace(features=features)

    monkeypatch.setattr(sparse.spconv, 'SparseConvTensor', capture)
    monkeypatch.setattr(sparse.spconv, 'SubMConv3d', lambda *args, **kwargs: nn.Identity())
    config = dict(in_channels=2, embed_channels=2, pc_range=[0, 0, 0, 4, 4, 4], grid_size=[1, 1, 1],
                  xyz_activation='identity')
    features = torch.ones(1, 2, 2)
    anchors = torch.tensor([[[.25, .3125, .4375], [.875, .75, .875]]])
    for legacy in (False, True):
        torch.testing.assert_close(sparse.SparseConv3D(**config, legacy_sparse_grid=legacy)(features, anchors), features)
    assert recorded == [([[1, 1, 1], [3, 3, 3]], [4, 4, 4]),
                        ([[0, 0, 0], [2, 1, 1]], [2, 1, 1])]
