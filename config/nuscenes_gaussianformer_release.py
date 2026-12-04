_base_ = ['./nuscenes_gs144000.py']

# Match the release's attention weights and sparse coordinates.
model = dict(encoder=dict(deformable_model=dict(attention_normalization='all'),
                          spconv_layer=dict(legacy_sparse_grid=True)))
