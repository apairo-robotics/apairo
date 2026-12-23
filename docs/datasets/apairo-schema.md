# The `.apairo` schema (version 1)

apairo records what it knows about a dataset in a small `.apairo/` directory next
to the data. This page is the **contract**: the on-disk format is `version: 1`
and stable. Do not confuse it with a [dataset *profile*](yaml-profiles.md)
(`rellis.yaml` …), which describes a dataset *class* shipped inside apairo; the
`.apairo/` sidecars describe one dataset *on disk*.

```
<root>/apairo.yaml   # the human declaration -- optional, never written by apairo
<root>/.apairo/
  channels.yaml      # the channel registry (per sequence directory)
  dataset.yaml       # root manifest -- optional
  calibration.yaml   # static extrinsics -- optional
  views.yaml         # persisted synchronizations -- optional
  views/<name>.npz   #   and their index arrays
  export.yaml        # what `export()` wrote -- only in the root of an export
```

Only `channels.yaml` is required for a directory to be a loadable apairo
sequence. `dataset.yaml` and `calibration.yaml` are **optional** — a dataset with
no extrinsics simply has no `calibration.yaml`. The split between `apairo.yaml`
and `.apairo/` is by **owner**: the declaration is yours (apairo reads it and
never writes it), the sidecar directory is the machine's — see
[`apairo.yaml`](#apairoyaml-the-declaration-human-owned) below.

## Compatibility policy

Validation is **tolerant**. An unknown field is reported as a warning and
otherwise ignored, so a sidecar written by a newer apairo still loads on an older
one. Every file carries a `version` (currently `1`); a different version is
flagged. Validate with `verify_config`, `verify_manifest`, `verify_calibration`,
`verify_declaration`, `verify_views` (or, from the shell, `apairo check`).

## `channels.yaml`

```yaml
version: 1
channels:
  ouster_points:           # key == the on-disk directory name
    kind: raw              # "raw" | "preprocess"           (required)
    loader: bin            # npy | npys | bin | img | zarr | pcd | csv | a plugin's  (required)
    alias: lidar           # public name exposed at load time          (optional)
    frame: ego             # coordinate frame, descriptive only        (optional)
  trav_gt:
    kind: preprocess
    loader: npys
    timestamps_from: lidar # channel whose timestamps this one shares  (optional)
    sources: [labels]      # provenance: channels it was derived from   (optional)
  gicp_odom:
    kind: raw
    loader: npy
    transform:             # this channel *is* a coordinate transform   (optional)
      parent: odom         #   (required inside transform)
      child: base_link     #   (required inside transform)
      static: false        #   (optional)
      format: t_xyz_q_xyzw #   (optional)
      source: /tf          #   (optional) provenance: the stream it was read from
  gicp_poses:              # two stacked arrays colocated in one directory
    kind: raw
    loader: npy
    array_file: poses.npy  # the exact .npy this channel loads           (optional)
  gicp_valid_mask:
    kind: raw
    loader: npy
    directory: gicp_poses  # share gicp_poses/ rather than own a dir     (optional)
    array_file: valid_mask.npy
  ouster_points:           # vendor PCL clouds, read in place
    kind: raw
    loader: pcd
    frame: os_sensor
    fields: [x, y, z, intensity]  # the channel's field contract         (optional)
```

| Field | Required | Meaning |
|---|---|---|
| `kind` | yes | `raw` (on-disk modality) or `preprocess` (derived/persisted). |
| `loader` | yes | The channel's storage format -- `loader:` names a format: `npy` (one stacked file, row per frame), `npys` (one file per frame), `bin`, `img`, `zarr`, `pcd`, `csv` (one text table, row per frame) -- or the name of an installed [format plugin](format-plugins.md), whose own fields and `key` forms are then accepted. |
| `timestamps_from` | no | The channel whose timestamps this one shares (provenance). |
| `sources` | no | Channels this one was derived from (provenance). |
| `frame` | no | Coordinate frame the data is expressed in. Descriptive only — apairo never applies transforms. |
| `transform` | no | Declares the channel *is* a transform stream: `{parent, child, [static], [format], [source]}`. `source` records where it was read from (`apairo_ros` writes the TF topic). Descriptive only. |
| `alias` | no | Public name the channel loads under (the directory keeps its real name). Must be unique and must not shadow a real channel directory. |
| `directory` | no | On-disk directory the channel's files live in, when different from its key: another channel's directory (colocation), or a **nested relative path** (`per_object_gt/pcd` — an annotation tool's export). Resolved from the sequence directory; `..`, absolute paths and drive anchors are rejected. Defaults to the key. |
| `suffix` | no | Per-frame colocation: load only `<frame_stem>_<suffix>.npy` from `directory` (e.g. `velodyne_0/000000_intensity.npy` beside `000000.npy`). Formats with suffixed variants only (`npys`, or a plugin's); `check` reports it elsewhere. The sub-channel reads its directory's clock, and its latency. |
| `array_file` | no | Whole-array colocation: the exact stacked `.npy` this channel loads from `directory`, when it holds more than one (e.g. `valid_mask.npy` beside `poses.npy`); for `csv`, the table file (needed for a `.txt` table); for `hdf5`, the container file, by name or by a glob that matches one file. `npy`, `csv` and `hdf5` only. |
| `array` | for `hdf5` | The path of the channel's array inside the container file, e.g. `/robot_state/measured_force`; frame `i` is row `i`. `hdf5` only. |
| `decode` | no | `video`: the `array` is one value holding an encoded video (MP4 bytes), and frame `i` is its `i`-th decoded frame. `hdf5` only. |
| `fields` | no | The field contract of a `pcd` channel, e.g. `[x, y, z, intensity]`. A PCD header is self-describing, so two frames may declare different fields; naming them here selects those columns in that order, making the channel's width a declared property rather than a per-file accident. A frame missing one raises, naming both sets. Omitted, every field the file declares is returned in header order. For `csv`, the table columns to keep, by header name. `pcd` and `csv` only. |
| `key` | no | Where the channel's clock comes from, when it is not a `timestamps.txt`: `{name: <regex>}` parses it from each frame's filename (per-frame formats), `{file: <name>}` reads a sidecar of one timestamp per frame, `{column: <index or name>}` takes a table column (`csv`), `{array: <path>}` an array of the same container file (`hdf5`), `{pts: true}` a video's presentation timestamps (`video`) -- with `units`/`scale` where they apply. A form a format plugin provides is accepted on its channels. See [the `key` field](bring-your-own-dataset.md#the-key-field). |
| `order` | no | The frame order of a per-frame channel, as a filename regex `{name: <regex>}`: the matching files, sorted by its captured numbers in turn. See [the `order` field](bring-your-own-dataset.md#the-order-field). |
| `latency` | no | How long before its timestamp each frame was captured, in seconds: a sensor's transport delay (`0.008416` for an IMU forwarded by a microcontroller). The channel's clock -- whatever its source -- is moved back by it before anything is aligned to it; a channel borrowing this clock, or a suffixed sub-channel sharing its directory, gets the corrected one. A finite number; YAML's `8e-3` string is read as one. |
| `recipe` | no | Machine provenance written by `run_preprocess`: a hash of the preprocessor's declared configuration, which `reuse=True` compares. Never declared by hand. |
| `frame_order` | no | Machine provenance written by `run_preprocess`: the version of the [frame order](bring-your-own-dataset.md#the-order-field) the output's rows follow (`2` now). An output without it, computed from a channel whose frames are read in another order since apairo 0.11, warns when it is loaded: recompute it, or, once you have checked its rows, write `frame_order: 2` in its entry. |
| `sync` | no | Machine provenance written by `run_preprocess(..., sync=...)`: [the synchronization](#sync-the-synchronization-behind-an-output) the channel was computed through. Never declared by hand. |

Beside `version` and `channels`, the `channels.yaml` of a profiled dataset may
hold `removed`, the channels taken out with `apairo channel remove`: the profile
still names them, and this keeps them out of the default channels. Registering
such a channel, or `init`, brings it back.

### `sync`: the synchronization behind an output

```yaml
channels:
  trav_traj:
    kind: preprocess
    loader: npys
    recipe: 9118cf6c3a675cc3       # covers reference, method and tolerance
    sync:
      reference: velodyne_0        # the output's timestamps.txt are its ticks
      method:
        velodyne_0: previous
        gicp_poses:                # an interpolator or a matching function
          __apairo__: object
          path: apairo_transform.interp:Se3Interp
          state: {}
      tolerance: {velodyne_0: null, gicp_poses: 0.15}
      sources:                     # the fingerprint reuse=True compares
        velodyne_0: {frames: 5041, clock: 3fa2b0c94e17d8a1}
        gicp_poses: {frames: 5040, clock: a714c07cac70c8c7}
```

Every channel that took part is listed, under its real (directory) name, whether
or not it was an input. `timestamps_from` is set to the reference only when no
frame was dropped; otherwise the output's clock is shorter than the reference's,
and only its own `timestamps.txt` describes it. An apairo that does not know the
field ignores it and loads the channel the same.

## `apairo.yaml` — the declaration (human-owned)

`channels.yaml` holds two kinds of knowledge with different owners: what the
machine can regenerate (discovered `raw` channels, `preprocess` provenance
written by `run_preprocess`) and what only a human can know — a filename
[`key`](bring-your-own-dataset.md#the-key-field) regex, a `pcd`
`fields` contract, an `alias`. The declaration gives the human half a home of
its own, **outside** the dot-directory:

* apairo **never writes** `apairo.yaml`. `init` (including `--force`) and
  `run_preprocess` only touch `.apairo/`, so a registry rebuild cannot destroy
  a declaration. Version it in git next to your eval code.
* It uses the same version-1 schema as `channels.yaml`, **minus machine
  provenance**: `kind: preprocess`, `sources`, `recipe` and `sync` are refused — with
  an error, not a warning.
* It overlays the registry **per channel and per field**. Declaring a `key`
  for a channel does not repeat the `loader` the registry already knows; a
  channel that exists only in the declaration must name its `loader`.
* The bootstrap scan respects it: stems explained by a declared `key`/`order`
  regex are not fanned out into suffixed sub-channels.

```yaml
# <seq>/apairo.yaml -- versioned by you, never touched by apairo
version: 1
channels:
  "pcd (2)":                       # key == the on-disk directory name
    loader: pcd
    alias: lidar                   # exposed as "lidar" at load time
    fields: [x, y, z, intensity]   # stable (N, 4) float32
    key: {name: '(\d{16,})$', units: [ns]}   # clock parsed from the stems
  labeled:                         # nested export -- no symlink needed
    loader: pcd
    directory: per_object_gt/pcd   # relative path, resolved from the sequence
    fields: [x, y, z, label]
    key: {name: '(\d{16,})$', units: [ns]}
```

Scaffold one from a directory scan with
[`apairo declare <dir>`](../cli.md#apairo-declare) — detected loaders filled
in, real PCD fields and a `key:` suggestion as commented hints.

A declaration can also live entirely outside the data tree and be passed at
load time — the read-only-mount case:

```python
ds = apairo.RawDataset(root, declare="eval/barakuda.yaml")
```

Per-field precedence, highest first: `declare=` > `<seq>/apairo.yaml` >
`<root>/apairo.yaml` > `.apairo/channels.yaml`. On a dataset root, both
`declare=` and the root's own `apairo.yaml` apply to every sequence: the root
file is the dataset-wide contract (typically the **union** of the sequences'
channels -- a sequence simply skips the declared channels it does not hold),
and a sequence's own file is the more specific word on the fields it sets.
A sequence opened **standalone** inherits its parent's `apairo.yaml`
automatically (a one-level upward look, like a tool finding its manifest in
the directory above), so `RawDataset(root / "seq")`, `apairo status root/seq`
and `apairo studio root/seq` read the same contract as entering by the root.

## `views.yaml` (persisted synchronizations)

Written by `SynchronizedView.persist(name)`, read by `load_view(name)`
([Persisting a synchronization](../synchronization.md#persisting-a-synchronization)).
One entry per view; the indices live beside it in `views/<name>.npz`
(`reference_timestamps`, and `index_<i>` for the *i*-th channel of `method`).

```yaml
version: 1
views:
  lidar_sync:
    file: views/lidar_sync.npz
    reference: velodyne_0          # null for an external clock
    method: {velodyne_0: nearest, multisense_imu: nearest,
             gicp_poses: "interpolate:apairo_transform.interp.Se3Interp"}
    tolerance: 0.05                # null for none; per channel: {velodyne_0: 0.05}
    frames: 5041
    sources:                       # the fingerprint load_view checks
      velodyne_0: {frames: 5041, clock: 3fa2b0c94e17d8a1}
      ...
    created: '2026-10-08T15:02:11+00:00'
```

| Field | Meaning |
|---|---|
| `file` | The index file, relative to `.apairo/`. |
| `reference` | The channel whose clock the view resamples onto; `null` for an external clock. |
| `method` | Per channel: `previous`, `next`, `nearest`, `custom:<name>` (a callable, not needed to reload), or `interpolate:<class>` (passed again to `load_view`). |
| `tolerance` | The tolerance, in seconds, or `null`. A tolerance given per channel is a mapping of channel to seconds (or `null`); a channel it does not list is unconstrained. |
| `frames` | The number of frames the view kept. |
| `sources` | Per channel, its frame count and a hash of its clock when the view was persisted. A difference makes `load_view` refuse the view as stale. |
| `created` | When the view was persisted (UTC). |

## `dataset.yaml` (root manifest, optional)

Identity for a dataset **root** (the parent of several sequence directories).

```yaml
version: 1
class: Rellis3DDataset   # the profiled class that produced the layout (profiled roots)
name: my_dataset         # optional display name
sequences: ['00000', '00001']  # generic roots: sequence order and filter (quote numeric names)
channels: {lidar: {kind: raw}}  # generic roots: channel roll-up
```

`class` is written by a profiled `init --as <Class>` so `apairo status` can
dispatch through that profile; `name` / `sequences` / `channels` describe a
generic (`RawDataset`) root. A root loads the listed sequences, in that order,
and no other: a listed name that is not a directory of the root is a
`ConfigError`, and a sequence folder left out is not loaded (`apairo check`
reports it; `apairo init` adds it).

## `calibration.yaml` (static rig configuration, optional)

Time-independent rig configuration: extrinsic transforms and camera
intrinsics. apairo **exposes** them (via `dataset.calibration`) and
**resolves** any pair of connected frames with
`dataset.calibration.get_tf(source, target)`; it never *applies* the result to
data — that is `apairo_transform`'s job.

```yaml
version: 1
transforms:
  lidar_to_camera:
    parent: lidar
    child: camera
    matrix: [[...4x4...]]
cameras:
  multisense_left:          # the camera's frame (CameraInfo frame_id)
    K: [[...3x3...]]
    D: [k1, k2, p1, p2, k3] # optional -- omit for a rectified image
    distortion_model: plumb_bob
    width: 1024
    height: 544
    R: [[...3x3...]]        # optional (stereo-rectified rigs)
    P: [[...3x4...]]        # optional (stereo-rectified rigs)
```

Each transform needs `parent`, `child`, and a 4×4 `matrix`; write them with
`register_static_transform(root, parent, child, matrix)`. Each camera needs a
3×3 `K` (field names mirror ROS `CameraInfo`); write them with
`register_intrinsics(root, camera, K=..., ...)` and read them back with
`dataset.calibration.get_intrinsics(camera)`.
