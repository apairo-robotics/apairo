# apairo_ros

ROS 1 and ROS 2 bags for apairo, read with
[rosbags](https://gitlab.com/ternaris/rosbags): no ROS installation needed.
Extract a bag to an apairo dataset, or read it in place with `BagDataset`, with
the same conversion and timestamps.
[Repository](https://github.com/apairo-robotics/apairo_ros).

```bash
pip install apairo-ros  # or: pip install "apairo[ros]"
```

## Command

```bash
apairo ros extract                                  # interactive TUI
apairo ros extract -i bags/ -l                      # list the bags and their topics
apairo ros extract -i bags/ -o dataset/ -t /lidar /imu /tf
```

## API

::: apairo_ros
    options:
      heading_level: 3

<!-- only: apairo_ros/apairo_ros/live/__init__.py -->
## Live, in a ROS 2 node

`apairo_ros.live` runs a chain deployed with apairo, one message at a time or
in an `rclpy` node. See [Inference & Deployment](../inference.md).

::: apairo_ros.live
    options:
      heading_level: 3
<!-- end -->
