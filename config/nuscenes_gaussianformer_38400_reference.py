_base_ = ['./nuscenes_gaussianformer_release.py']

# Reconstructed from the released original model and the Table 5 anchor count.
model = dict(lifter=dict(num_anchor=38400, center_init='learned'))
