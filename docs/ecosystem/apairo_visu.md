# apairo_visu

Look at an apairo dataset, and at the pipeline built on it.
[Repository](https://github.com/apairo-robotics/apairo_visu).

```bash
pip install "apairo-visu[studio]"  # or: "apairo[visu]"
pip install "apairo-visu[rerun]"   # Rerun backend
pip install "apairo-visu[open3d]"  # desktop viewer (large)
```

## Commands

```bash
apairo studio /data/my_dataset      # pipeline graph, in the browser
apairo rerun /data/my_dataset --lidar ouster_points --camera zed_rgb
apairo visu --dataset rellis --root /data/rellis  # Open3D window
```

## Studio

The pipeline graph, a transform, a dataset's channel table, then one of its
channels in 3D, scan after scan.

<video class="studio-recording only-light" controls muted loop playsinline preload="none"
       width="1440" height="810" poster="../../resources/studio/studio-light.jpg"
       aria-label="apairo studio: the pipeline graph, a node's channel table, a 3D cloud">
  <source src="../../resources/studio/studio-light.mp4" type="video/mp4">
</video>
<video class="studio-recording only-dark" controls muted loop playsinline preload="none"
       width="1440" height="810" poster="../../resources/studio/studio-dark.jpg"
       aria-label="apairo studio: the pipeline graph, a node's channel table, a 3D cloud">
  <source src="../../resources/studio/studio-dark.mp4" type="video/mp4">
</video>

The data is an excerpt of
[TartanDrive 2](https://theairlab.org/TartanDrive2/), by the AirLab at Carnegie
Mellon University (CC BY 4.0): the core's `mini_tartan` test fixture, 8 LiDAR
scans cut down to 512 points each. The recording is made
by [`scripts/record_studio.py`](https://github.com/apairo-robotics/apairo_visu/blob/main/scripts/record_studio.py).

## Examples

They open a viewer on a real dataset, so they are not run by this build.

<!-- examples: apairo_visu -->

## API

### Studio

::: apairo_visu.studio
    options:
      heading_level: 4

### Pipeline graph

::: apairo_visu.graph
    options:
      heading_level: 4

### Rerun backend

::: apairo_visu.rerun
    options:
      heading_level: 4

### Open3D viewer

::: apairo_visu
    options:
      heading_level: 4

::: apairo_visu.viewer.LidarViewer
    options:
      heading_level: 4
