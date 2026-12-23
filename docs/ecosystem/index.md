# Ecosystem

apairo reads datasets. The tools around it are separate packages, each in its
own repository; apairo never imports them. Their API and examples below are
pulled from those repositories when this site is built.

| Package | What it does | Command |
|---|---|---|
| [`apairo_ros`](apairo_ros.md) | ROS bags to an apairo dataset, or read in place | `apairo ros` |
| [`apairo_transform`](apairo_transform.md) | Runtime transforms, augmentations and interpolators | none |
| [`apairo_preprocess`](apairo_preprocess.md) | Offline preprocessors: odometry, ground, projection, traversability | none |
| [`apairo_visu`](apairo_visu.md) | Viewers and the pipeline studio | `apairo visu`, `apairo studio`, `apairo rerun` |

See [Installation](../installation.md#ecosystem) for the extras of apairo that
bring them in.
