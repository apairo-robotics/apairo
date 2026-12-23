"""Bird's-eye view of one scan, before and after an augmentation chain.

Usage: ``python bev.py <SemanticKITTI root> <out.png>``
"""

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from apairo_transform import GaussianNoise, RandomPointDrop, RandomRotation, RangeFilter

from apairo.core import Compose
from apairo.dataset.semantic_kitti import SemanticKittiDataset

root, out = sys.argv[1:3]

augment = Compose(
    [
        RangeFilter(max=50.0),
        RandomRotation(axis="z", seed=1),
        GaussianNoise(sigma=0.05, seed=2),
        RandomPointDrop(p=0.3, seed=3),
    ]
)
scan = SemanticKittiDataset(root, keys=["lidar"])[0].data["lidar"]
panels = [("scan", scan, "#6B7A88"), ("augmented", augment(scan), "#DDA42A")]

# mid-grey text on a transparent background: readable in both colour schemes
plt.rcParams.update({"text.color": "#6B7A88", "font.size": 9})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
limit = abs(scan[:, :2]).max() * 1.05
for ax, (title, cloud, colour) in zip(axes, panels, strict=False):
    ax.scatter(cloud[:, 0], cloud[:, 1], s=2, color=colour, linewidths=0)
    ax.set_title(f"{title} ({len(cloud)} points)")
    ax.set(
        xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xticks=[], yticks=[]
    )
    ax.patch.set_alpha(0)
    for spine in ax.spines.values():
        spine.set_color("#6B7A8855")
fig.tight_layout()
fig.savefig(out, dpi=180, transparent=True)
