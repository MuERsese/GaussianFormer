# Does depth-guided initialization help GaussianFormer on nuScenes?

We evaluate whether putting Gaussian centers near estimated surfaces improves 3D semantic occupancy prediction at smaller Gaussian counts. The study uses the original GaussianFormer architecture, six nuScenes cameras, and SurroundOcc annotations. At both 12,800 and 38,400 centers, the paired runs use one epoch over the same 28,130 training keyframes in the same order and seed 42. We score the final checkpoints on the same 6,019 validation keyframes across 150 scenes.

The depth-guided arm uses frozen outdoor metric Depth Anything V2 Small. It back-projects each camera's depth map into the keyframe LiDAR frame, filters the points to the occupancy bounds, and deterministically samples the initial XYZ positions. Training reads the selected centers from a packed cache. The refinement and voxel splatting are shared with the learned arm.

## 12,800 centers

| Initialization | Semantic mIoU | Occupancy IoU | Refined occupied-voxel hit rate | Refined nearest-occupied-center L¹ | Median inference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned | 12.83% | 22.44% | 13.65% | 4.65 m | 0.690 s |
| Depth-guided | 6.02% | 16.67% | 36.68% | 1.59 m | 3.343 s |

Depth guidance increased the fraction of refined centers in occupied voxels. Semantic mIoU fell by **6.803 percentage points** (95% interval −7.095 to −6.460) and occupancy IoU fell by **5.771 points** (−6.202 to −5.371). The intervals come from 2,000 paired draws over validation scenes for one training seed. Batch-one inference was measured on one A40 over the same 100 frames after 20 warm-up frames, with fresh depth estimation in the depth-guided arm.

![Paired changes in semantic mIoU and occupancy IoU](figures/paired_accuracy.png)

![Occupied-voxel hit rates and nearest-occupied-voxel distances before and after refinement](figures/center_refinement.png)

These figures include the earlier 120-step pilots, each scored on 128 validation frames.

## 38,400 centers

| Initialization | Semantic mIoU | Occupancy IoU | Occupancy precision | Final center hit rate | Mean final nearest occupied voxel distance | Median inference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learned | 14.84% | 24.28% | 51.74% | 10.17% | 5.50 m | 0.718 s |
| Depth-guided | 7.33% | 17.37% | 45.06% | 37.14% | 1.64 m | 1.965 s |

The final occupied-voxel hit rate rose by **26.97 percentage points**. Semantic mIoU fell by 7.51 points (95% scene-bootstrap interval −7.89 to −7.07), and occupancy IoU fell by 6.91 points (−7.32 to −6.51). Occupancy precision is the share of predicted occupied voxels that are also annotated occupied. The same batch-one A40 protocol used 20 warm-up and 100 timed frames, with fresh depth estimation in the depth-guided profile. Both matched comparisons used one training seed.

[Aggregate results and provenance](results.json) · [Reproduction instructions](REPRODUCE.md) · [Upstream GaussianFormer](https://github.com/huang-yh/GaussianFormer) · [GaussianFormer supplement](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03958-supp.pdf) · [Depth Anything V2 metric depth](https://github.com/DepthAnything/Depth-Anything-V2/tree/82782f58a65958dc33461d11444019576ce27237/metric_depth)
