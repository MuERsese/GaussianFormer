"""Geometry in the keyframe LIDAR_TOP coordinates of SurroundOcc."""
import hashlib
import math

import numpy as np


GRID_ORIGIN = (-50.0, -50.0, -5.0)
GRID_SHAPE = (200, 200, 16)
VOXEL_SIZE = 0.5
POINT_RANGE = (*GRID_ORIGIN, 50.0, 50.0, 3.0)


def backproject_depth(depth, lidar_to_image, pc_range=POINT_RANGE):
    """Convert native optical-axis depth through the loader's homogeneous projection."""
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    inverse = np.linalg.inv(lidar_to_image)
    uz, vz = u * z, v * z
    xyz = np.empty((3, len(z)), dtype=np.result_type(uz, inverse))
    bounds = np.asarray(pc_range)
    valid = np.ones(len(z), dtype=bool)
    for axis, coord in enumerate(xyz):
        # Evaluate contiguous coordinate arrays without broadcasting large (N, 3)
        # temporaries. Slices preserve the array promotion used in the projection.
        row = inverse[axis:axis + 1]
        np.multiply(uz, row[:, 0], out=coord)
        coord += vz * row[:, 1]
        coord += z * row[:, 2]
        coord += row[:, 3]
        valid &= _coordinate_in_range(coord, bounds, axis)
    return np.ascontiguousarray(xyz[:, valid].T, dtype=np.float32)


def _coordinate_in_range(values, bounds, axis):
    return (np.isfinite(values) & (values >= bounds[axis:axis + 1])
            & (values < bounds[axis + 3:axis + 4]))


def in_range(points, pc_range):
    bounds = np.asarray(pc_range)
    valid = _coordinate_in_range(points[:, 0], bounds, 0)
    for axis in (1, 2):
        valid &= _coordinate_in_range(points[:, axis], bounds, axis)
    return valid


def project(points, lidar_to_image):
    projected = points @ lidar_to_image[:3, :3].T + lidar_to_image[:3, 3]
    z = projected[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = projected[:, :2] / z[:, None]
    return uv, z


def in_frustum(points, projections, image_wh):
    visible = np.zeros(len(points), dtype=bool)
    for projection, (width, height) in zip(projections, image_wh):
        uv, z = project(points, projection)
        visible |= ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                    & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return visible


def load_lidar_xyz(path):
    with open(path, 'rb') as stream:
        payload = stream.read()
    if len(payload) % 20:
        raise ValueError(f'Expected five float32 values per nuScenes return: {path}')
    return np.frombuffer(payload, dtype='<f4').reshape(-1, 5)[:, :3].copy()


def resolve_voxel_size(voxel_size):
    if voxel_size is None:
        return None
    spacing = np.asarray(voxel_size, dtype=np.float64)
    if spacing.shape not in ((), (3,)) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('Expected one or three positive finite voxel sizes')
    return tuple(np.broadcast_to(spacing, (3,)).tolist())


def _sample_voxel_balanced(candidates, count, bounds, spacing, rng):
    """Select one random representative per cell before revisiting a cell."""
    shape = tuple(math.ceil(length / step) for length, step in zip(bounds[3:] - bounds[:3], spacing))
    num_cells = math.prod(shape)
    if num_cells > np.iinfo(np.intp).max:
        raise ValueError('Sampling grid exceeds the supported index range')
    cells = np.zeros(len(candidates), dtype=np.intp)
    for axis, size in enumerate(shape):
        index = ((candidates[:, axis] - bounds[axis:axis + 1]) / spacing[axis]).astype(np.intp)
        cells *= size
        cells += np.minimum(index, size - 1)
    if num_cells > len(candidates):
        # Compress sparse grids so storage is bounded by the number of points.
        occupied, cells = np.unique(cells, return_inverse=True)
        num_cells = len(occupied)

    n = len(candidates)
    priority = rng.integers(np.iinfo(np.int64).max // n, size=n, dtype=np.int64)
    priority *= n
    priority += np.arange(n)
    representatives = np.full(num_cells, -1, dtype=np.int64)
    np.maximum.at(representatives, cells, priority)
    first = rng.permutation(representatives[representatives >= 0] % n)
    needed = min(count, n) - len(first)
    if needed > 0:
        remaining = np.ones(n, dtype=bool)
        remaining[first] = False
        extra = rng.choice(np.flatnonzero(remaining), size=needed, replace=False)
        first = np.concatenate((first, extra))
    return candidates[np.resize(first, count)]


def sample_anchor_points(candidates, count, seed, frame_key, pc_range=POINT_RANGE,
                         voxel_size=None):
    if count <= 0 or not frame_key:
        raise ValueError('Point sampling requires a positive count and frame key')
    spacing = resolve_voxel_size(voxel_size)
    valid = in_range(candidates, pc_range)
    if not valid.all():
        candidates = candidates[valid]
    bounds = np.asarray(pc_range)
    key = hashlib.sha256(f'{seed}:{frame_key}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], 'little'))
    num_candidates = len(candidates)
    if num_candidates:
        if spacing is None:
            ordering = rng.permutation(num_candidates)
            selected = candidates[np.resize(ordering, count)]
        else:
            selected = _sample_voxel_balanced(candidates, count, bounds, spacing, rng)
        normalized = ((selected - bounds[:3]) / (bounds[3:] - bounds[:3])).astype(np.float32)
    else:
        normalized = rng.random((count, 3), dtype=np.float32)
    stats = dict(candidate_count=num_candidates,
                 unique_fraction=len(np.unique(normalized, axis=0)) / count,
                 fallback=num_candidates == 0)
    return normalized, stats
