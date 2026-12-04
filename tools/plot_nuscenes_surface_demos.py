"""Render selected release-model frames from the actual Gaussian and voxel outputs."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from dataset.nuscenes_geometry import project
from misc.metric_util import SURROUNDOCC_CLASSES
from tools.plot_nuscenes_study import topdown_occupancy


def camera_points(points, projection, image):
    uv, z = project(points, projection)
    height, width = image.shape[:2]
    visible = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
               & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return uv[visible]


def render_surface_demo(folder, index, cameras, images, projections, before, after, labels, valid,
                        prior, refined, origin, spacing):
    moved = (before != after).any(axis=1)
    if not moved.any():
        return {'demo_frame': index, 'demo_file': None}
    before, after = before[moved], after[moved]
    arrivals = [camera_points(after, projection, image) for projection, image in zip(projections, images)]
    camera = max(range(len(cameras)), key=lambda i: len(arrivals[i]))
    image = images[camera]
    departing = camera_points(before, projections[camera], image)
    image_name = cameras[camera][4:].replace('_', ' ').title()

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.7))
    fig.subplots_adjust(left=.06, right=.99, top=.88, bottom=.15, wspace=.21, hspace=.26)
    ink, start, finish = '#162d3a', '#e98247', '#19b198'
    fig.suptitle(f'Surface refinement · frame {index} · {len(after)} moved centers',
                 color=ink, fontsize=19, fontweight='bold')
    for ax, uv, title, color in zip(axes[0, :2], (departing, arrivals[camera]), ('Before', 'After'), (start, finish)):
        ax.imshow(image[..., ::-1])
        ax.scatter(*uv.T, s=86, facecolors='none', edgecolors='white', linewidths=3)
        ax.scatter(*uv.T, s=76, facecolors='none', edgecolors=color, linewidths=2)
        ax.set(title=f'{title} · {image_name} camera · {len(uv)}/{len(after)} in view')
        ax.axis('off')

    x, y = origin[:2]
    w, h = labels.shape[:2] * spacing[:2]
    extent = (x, x + w, y, y + h)
    ground, earlier, later = (topdown_occupancy(volume, valid) for volume in (labels, prior, refined))
    path = axes[0, 2]
    path.imshow(~np.ma.getmaskarray(ground).T, cmap='Greys', alpha=.2, origin='lower', extent=extent)
    displacement = after[:, :2] - before[:, :2]
    path.quiver(before[:, 0], before[:, 1], displacement[:, 0], displacement[:, 1],
                angles='xy', scale_units='xy', scale=1, color='#62717a', alpha=.7, width=.005)
    path.scatter(*before[:, :2].T, s=17, color=start, label='Before', zorder=3)
    path.scatter(*after[:, :2].T, s=20, color=finish, label='After', zorder=4)
    path.set(title='Moved centers in bird’s-eye view', xlim=extent[:2], ylim=extent[2:])
    path.legend(loc='upper right', ncol=2, framealpha=.92, fontsize=8)

    for ax, cells, title in zip(axes[1], (ground, earlier, later),
                                ('SurroundOcc annotation', 'Original prediction', 'Prediction after moves')):
        ax.imshow(cells.T, origin='lower', interpolation='nearest', vmin=1, vmax=16, cmap='tab20', extent=extent)
        ax.set(title=title, xlabel='LiDAR x (m)')
    axes[1, 0].set_ylabel('LiDAR y (m)')
    class_ids = np.unique(np.concatenate([cells.compressed() for cells in (ground, earlier, later)]))
    colors = plt.get_cmap('tab20')
    patches = [Patch(color=colors((label - 1) / 15), label=SURROUNDOCC_CLASSES[label - 1].replace('_', ' '))
               for label in class_ids]
    if patches:
        fig.legend(handles=patches, ncol=8, fontsize=7, frameon=False, loc='upper center',
                   bbox_to_anchor=(.5, .069))
    name = f'release_surface_{index}'
    for suffix in ('png', 'pdf'):
        fig.savefig(folder / f'{name}.{suffix}', dpi=250, facecolor='white')
    plt.close(fig)
    return {'demo_frame': index, 'demo_file': name, 'demo_camera': cameras[camera],
            'demo_visible_before': len(departing), 'demo_visible_after': len(arrivals[camera])}
