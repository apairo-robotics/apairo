# apairo_transform

Transforms and augmentations applied when a sample is read, with nothing
written to disk, and the interpolators for
[`synchronize()`](../synchronization.md#interpolating-continuous-channels).
The [Transforms](../transform.md) guide says how they attach to a dataset.
[Repository](https://github.com/apairo-robotics/apairo_transform).

```bash
pip install apairo-transform  # or: pip install "apairo[transform]"
```

It adds no `apairo` command.

## What an augmentation does

![Bird's-eye view of a lidar scan before and after augmentation](augmentation_bev.png)

??? example "Source of the figure"

    ```python
    --8<-- "docs_hooks/bev.py"
    ```

## Examples

The scripts of the repository's `examples/`, run while this page was built on
`mini_semantic_kitti`, the small SemanticKITTI-shaped fixture of apairo's
tests (`test/assets/`).

<!-- run: apairo_transform -->

## API

::: apairo_transform
    options:
      heading_level: 3
