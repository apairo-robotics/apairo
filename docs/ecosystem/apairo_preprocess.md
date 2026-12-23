# apairo_preprocess

Preprocessors that run once and write new channels: lidar odometry, ground
segmentation, lidar to camera projection, traversability ground truth. The
[Preprocessing](../preprocessing.md) guide says how they run.
[Repository](https://github.com/apairo-robotics/apairo_preprocess).

```bash
pip install apairo-preprocess  # or: pip install "apairo[preprocess]"
```

The odometry backends are installed separately: `kiss-icp` for
`KissICPOdometry`, `open3d` for `GICPOdometry`. It adds no `apairo` command.

## Examples

These need a real dataset (or, for `projection_pipeline_demo.py`, matplotlib
only), so they are not run by this build.

<!-- examples: apairo_preprocess -->

## API

::: apairo_preprocess
    options:
      heading_level: 3
