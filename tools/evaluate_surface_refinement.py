"""Compare a learned checkpoint and its depth-constrained surface refinement."""
import argparse
from pathlib import Path
from time import perf_counter

from mmengine import Config, DictAction
import numpy as np
import torch

from dataset import OPENOCC_DATASET
from dataset.nuscenes_center_cache import CenterCache
from dataset.nuscenes_centers import InitNuScenesCenters
from dataset.nuscenes_depth import MetricDepthEstimator, sha256_file
from misc.metric_util import SURROUNDOCC_CLASSES, surroundocc_confusion, surroundocc_scores
from misc.nuscenes_study import configure_study, environment, verify_study_inputs, write_json
from misc.surface_refinement import SurfaceRefinement, surface_distances
from tools.compare_nuscenes_study import paired_delta
from tools.profile_nuscenes import FramePredictor, load_profile_model


def confusion(prediction, labels, valid):
    return surroundocc_confusion(torch.from_numpy(prediction), torch.from_numpy(labels),
                                 torch.from_numpy(valid)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--py-config', required=True)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument('--frames', type=int)
    frames.add_argument('--frame', type=int, action='append', help='One manifest index for a qualitative demo')
    parser.add_argument('--demo-dir', type=Path, help='Export pictures of explicitly selected frames')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--surface-classes', nargs='+', choices=SURROUNDOCC_CLASSES, required=True)
    parser.add_argument('--surface-count', type=int, help='Depth point count, independent of the model Gaussian count')
    parser.add_argument('--max-prediction-change', type=float, default=.005)
    parser.add_argument('--group-by-class', action='store_true')
    parser.add_argument('--reuse-empty-support', action='store_true')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--surface-cache', type=Path)
    source.add_argument('--depth-source', type=Path)
    parser.add_argument('--depth-checkpoint', type=Path)
    args = parser.parse_args()
    if args.demo_dir and not args.frame:
        parser.error('Export demos with explicit --frame selections')
    if bool(args.depth_source) != bool(args.depth_checkpoint):
        parser.error('Fresh depth requires both --depth-source and --depth-checkpoint')

    cfg = Config.fromfile(args.py_config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    study = cfg.get('study')
    center_mode = study.center_init if study is not None else cfg.model.lifter.get('center_init', 'learned')
    if (center_mode != 'learned' or cfg.model.lifter.type != 'GaussianLifter'
            or cfg.model.lifter.get('pts_init', False) or cfg.model.head.get('use_localaggprob', False)):
        parser.error('Use a learned original GaussianFormer checkpoint')
    if study is not None:
        configure_study(cfg, args.seed)
        verify_study_inputs(cfg, ('val',))
    manifest = cfg.val_dataset_config.get('frame_manifest')
    if not manifest:
        parser.error('Set val_dataset_config.frame_manifest for the original release config')
    surface_count = cfg.model.lifter.num_anchor if args.surface_count is None else args.surface_count
    if surface_count < 1:
        parser.error('The depth point count must be positive')
    dataset = OPENOCC_DATASET.build(cfg.val_dataset_config)
    if args.frame:
        indices = args.frame
        if len(indices) != len(set(indices)) or any(not 0 <= index < len(dataset) for index in indices):
            parser.error('Frame indices must be unique and inside the validation manifest')
    else:
        count = len(dataset) if args.frames is None else args.frames
        if not 1 <= count <= len(dataset):
            parser.error('The requested frame count must fit the validation manifest')
        indices = np.linspace(0, len(dataset) - 1, count, dtype=int)
    count = len(indices)
    if args.demo_dir:
        from tools.plot_nuscenes_surface_demos import render_surface_demo
        args.demo_dir.mkdir(parents=True, exist_ok=True)
    model = load_profile_model(cfg, args.checkpoint, args.seed)
    predictor = FramePredictor(dataset, model)
    grid = model.head.aggregator
    origin = grid.pc_min[0].cpu().numpy()
    voxel_size = np.broadcast_to(np.asarray(grid.grid_size), (3,))
    labels_of_interest = tuple(SURROUNDOCC_CLASSES.index(name) + 1 for name in args.surface_classes)
    refinement = SurfaceRefinement(origin, voxel_size, model.head.num_classes,
                                   model.head.empty_label, labels_of_interest, args.max_prediction_change,
                                   group_by_class=args.group_by_class,
                                   reuse_scale_multiplier=grid.scale_multiplier if args.reuse_empty_support else None)
    bounds = np.concatenate((origin, origin + np.asarray([grid.H, grid.W, grid.D]) * voxel_size))
    manifest_hash = sha256_file(manifest)
    cache = None
    if args.surface_cache:
        cache = CenterCache(args.surface_cache, 'pseudo_lidar', surface_count, args.seed, bounds)
        cache.validate_split('val', manifest_hash, [dataset.frozen_frames[index] for index in indices])
    else:
        depth = MetricDepthEstimator(args.depth_source, args.depth_checkpoint)
        initializer = InitNuScenesCenters('pseudo_lidar', surface_count, args.seed, pc_range=bounds)

    shape = predictor.occupancy.xyz.shape[:3]
    paired_before, paired_after, diagnostics = [], [], []
    try:
        with torch.inference_mode():
            for step, index in enumerate(indices):
                metadata, images, _, _ = predictor.read_frame(index)
                camera_geometry = dict(sample_idx=metadata['sample_idx'], lidar2img=metadata['lidar2img'].copy())
                torch.cuda.synchronize()
                start = perf_counter()
                result, inputs, _ = predictor.forward(metadata, images)
                prior = result['final_occ'][0].cpu().numpy().reshape(shape)
                baseline_seconds = perf_counter() - start
                start = perf_counter()
                if cache:
                    normalized, source_stats = cache.read(metadata['sample_idx'])
                else:
                    predictions = (depth.predict(image) for image in images)
                    source_data = initializer.apply(camera_geometry, images, depths=predictions)
                    normalized, source_stats = source_data['anchor_points'], source_data['center_stats']
                surface_points = (np.empty((0, 3)) if source_stats['fallback'] else
                                  bounds[:3] + normalized * (bounds[3:] - bounds[:3]))

                def resplat(gaussian):
                    candidate = model.head.forward_occ([dict(gaussian=gaussian)], metas=inputs)
                    return candidate['final_occ'][0].cpu().numpy().reshape(shape)

                original = result['gaussian']
                changed, refined, stats = refinement(original, prior, surface_points, resplat)
                torch.cuda.synchronize()
                refine_seconds = perf_counter() - start

                truth = predictor.occupancy(dataset.get_frame_info(index))
                labels, valid = truth['occ_label'], truth['occ_cam_mask'].astype(bool)
                before, after = original.means[0].cpu().numpy(), changed.means[0].cpu().numpy()
                semantic = original.semantics[0].argmax(dim=-1).cpu().numpy()
                if original.semantics.shape[-1] == model.head.num_classes - 1:
                    semantic += semantic >= model.head.empty_label
                foreground = np.isin(semantic, labels_of_interest)
                score = surface_distances(before[foreground], after[foreground], labels, valid,
                                          origin, voxel_size, labels_of_interest, model.head.empty_label)
                keys = dict(scene_token=metadata['scene_token'], sample_idx=metadata['sample_idx'])
                paired_before.append(dict(**keys, full=confusion(prior, labels, valid)))
                paired_after.append(dict(**keys, full=confusion(refined, labels, valid)))
                demo = {}
                if args.demo_dir:
                    demo = render_surface_demo(args.demo_dir, index, dataset.sensor_types, images,
                                               camera_geometry['lidar2img'], before, after, labels, valid,
                                               prior, refined, origin, voxel_size)
                diagnostics.append(dict(**keys, baseline_seconds=baseline_seconds,
                                        refinement_seconds=refine_seconds, **stats, **score, **demo))
                if (step + 1) % 32 == 0:
                    print(f'Scored {step+1} / {count} frames', flush=True)
    finally:
        if cache:
            cache.close()

    sums = {key: sum(row[key] for row in diagnostics) for key in (
        'centers', 'moved_centers', 'before_l1_sum', 'after_l1_sum', 'before_near', 'after_near',
        'displacement_sum_m', 'changed_voxels', 'scored_moves', 'moved_before_l1_sum', 'moved_after_l1_sum')}
    centers = sums['centers']
    moves = sums['scored_moves']
    alignment = dict(scored_centers=centers, frames_without_boundary=sum(not r['boundary_voxels'] for r in diagnostics),
                     before_l1_m=sums['before_l1_sum'] / centers if centers else None,
                     after_l1_m=sums['after_l1_sum'] / centers if centers else None,
                     before_near_fraction=sums['before_near'] / centers if centers else None,
                     after_near_fraction=sums['after_near'] / centers if centers else None,
                     scored_moves=moves, moved_before_l1_m=sums['moved_before_l1_sum'] / moves if moves else None,
                     moved_after_l1_m=sums['moved_after_l1_sum'] / moves if moves else None)
    summary = dict(validation_frames=count, source_frames=len(dataset), surface_classes=args.surface_classes,
                   gaussian_count=cfg.model.lifter.num_anchor, surface_count=surface_count,
                   depth_mode='cached' if cache else 'fresh', max_prediction_change=args.max_prediction_change,
                   group_by_class=args.group_by_class,
                   reuse_empty_support=args.reuse_empty_support,
                   checkpoint_sha256=sha256_file(args.checkpoint), validation_manifest_sha256=manifest_hash,
                   baseline=surroundocc_scores(np.sum([row['full'] for row in paired_before], axis=0)),
                   refined=surroundocc_scores(np.sum([row['full'] for row in paired_after], axis=0)),
                   deltas=paired_delta(paired_before, paired_after, 'full'), object_surface=alignment,
                   moved_centers=sums['moved_centers'], changed_voxels=sums['changed_voxels'],
                   mean_displacement_m=(sums['displacement_sum_m'] / sums['moved_centers']
                                        if sums['moved_centers'] else 0.),
                   frames_with_moves=sum(row['moved_centers'] > 0 for row in diagnostics),
                   median_baseline_seconds=float(np.median([row['baseline_seconds'] for row in diagnostics])),
                   median_extra_seconds=float(np.median([row['refinement_seconds'] for row in diagnostics])),
                   environment=environment())
    write_json(args.output, dict(summary=summary, baseline_records=paired_before,
                                 refined_records=paired_after, diagnostics=diagnostics))
    print({key: summary[key] for key in ('deltas', 'object_surface', 'frames_with_moves',
                                         'moved_centers', 'median_extra_seconds')}, flush=True)


if __name__ == '__main__':
    main()
