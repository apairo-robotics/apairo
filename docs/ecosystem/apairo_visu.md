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
