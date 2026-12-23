# Command Line

`apairo` ships a small command-line tool to **inspect** and **initialize**
datasets from the terminal. It is a thin wrapper over the library (no
third-party dependencies) and operates on the `.apairo` sidecars that describe a
dataset on disk.

Installing apairo puts the command on your `PATH`:

```bash
pip install apairo
apairo --help
```

```
usage: apairo [-h] {init,declare,status,check,alias,channel,export} ...

Inspect and initialize apairo datasets.

  init     write .apairo sidecars by scanning a directory
  declare  scaffold a declaration file (apairo.yaml) from a directory scan
  status   show what a dataset directory contains
  check    validate a dataset: its channels and clocks, its declarations,
           its manifest, calibration and views; exit 1 on any issue
  alias    expose a channel under a clean public name
  channel  manage channel declarations in .apairo
  export   copy a subset (sequences x channels) to a new self-contained root
```

`PATH` defaults to the current directory, so you can `cd` into a dataset and run
the commands with no arguments.

## A typical session

From ROS bags to a dataset you can look at, in the terminal. `ros`,
`studio` and `rerun` come from the [ecosystem](#ecosystem-commands); the
others ship with apairo.

```bash
apairo ros extract -i bags/ -l                          # the bags and their topics
apairo ros extract -i bags/ -o dataset/ -t /lidar /imu /tf
cd dataset/
apairo status                                           # channels, rates, spans, issues
apairo check                                            # exit 1 if loading would refuse something
apairo alias ouster_points lidar                        # optional: a clean public name
apairo studio . --sync lidar                            # the dataset in the browser
apairo rerun . --lidar lidar                            # or replayed in Rerun
```

A dataset that did not come from bags starts at `apairo status` instead:
`status` and `check` read a directory as it is, and
[`apairo declare`](#apairo-declare) writes the declaration it needs when the
layout cannot be guessed.

## Ecosystem commands

Beyond its own commands, `apairo` is also a **dispatcher** for
the wider ecosystem. Installed tools register a subcommand via the
`apairo.cli_plugins` entry-point group, so they appear as `apairo <tool>`.
Each comes with its package
([Installation → Ecosystem](installation.md#ecosystem)); its README has the
full reference.

| Command | Package | What it does | Example |
|---|---|---|---|
| `apairo ros extract` | `apairo_ros` | ROS bags to an apairo dataset; with no argument, an interactive TUI | `apairo ros extract -i bags/ -o dataset/ -t /lidar /tf` |
| `apairo studio` | `apairo_visu[studio]` | The pipeline graph and the samples of a dataset, in the browser | `apairo studio dataset/ --sync lidar` |
| `apairo rerun` | `apairo_visu[rerun]` | Point clouds, images and labels replayed together in Rerun; `--save` writes a `.rrd` | `apairo rerun dataset/ --lidar lidar --camera image` |
| `apairo visu` | `apairo_visu[open3d]` | Open3D viewer for GOOSE, Rellis-3D and SemanticKITTI, with their labels | `apairo visu --dataset goose --root /data/goose` |

`apairo ros extract` is also `apairo extractor`, its name before the package became `apairo_ros`, and `apairo-extractor`.

This is plugin discovery, not a dependency: `apairo` never imports its tools, it
just dispatches to whatever is installed (so there is no circular dependency
between the packages). `apairo --help` lists the discovered commands. A package
exposes one like this:

```toml
[project.entry-points."apairo.cli_plugins"]
extractor = "apairo_ros.cli:main"
```

---

## `apairo init`

Scan a directory and write its `.apairo` sidecar(s). **Root-aware**: it
auto-detects whether the path is a single sequence or a dataset root.

```
apairo init [PATH] [--name NAME] [--force] [--as CLASS] [--declare FILE|NAME]
```

- **Sequence** (its sub-directories hold data files) -> writes
  `.apairo/channels.yaml`, inferring each channel's loader from the files on
  disk (`npy`, `npys`, `bin`, `img`, `zarr`, `pcd`, `csv`, `video`; an `hdf5`
  channel is declared, never detected).
- **A directory with its data files directly inside**, and no sub-directory ->
  a sequence of its own: its frames are one channel named after the directory
  (a channel directory such as `seq/velodyne_0`, opened alone), and each table
  is one channel named after its file (a logger's folder of CSV files). Every
  such channel reads from `directory: "."`. A `.csv` or `.txt` counts as a table
  only when it reads as a numeric one, so an index file pairing stamps with
  filenames is left out.
- **Root** (its sub-directories are sequences) -> initializes each sequence, then
  writes the root `.apairo/dataset.yaml` (name + sequence order + channel union).

It is **idempotent** and **non-destructive**: by default it *merges* (adds newly
detected channels, leaves existing declarations untouched). Pass `--force` to
rebuild from scratch.

```bash
# Initialize / repair a whole dataset produced by apairo-extractor
apairo init /data/my_dataset --name my_dataset
```

```
wrote .apairo/dataset.yaml
RawDataset - my_dataset   (root, 2 sequences)
----------------------------------------------------
sequences   seq_a, seq_b
raw         imu (npy), lidar (npys)
preprocess  -
events      14
issues      none
```

!!! tip "Repairing existing datasets"
    If you have data that was laid out before its `.apairo` files existed (e.g.
    an older extraction), `apairo init <dir>` reconstructs them in place - no
    re-extraction or re-download needed. The result loads directly with
    [`RawDataset`](async-datasets.md#rawdataset).

!!! note "`init` writes only the machine registry"
    `init` (including `--force`) touches only `.apairo/` - it **never** writes
    or rebuilds an
    [`apairo.yaml` declaration](datasets/apairo-schema.md#apairoyaml-the-declaration-human-owned),
    so a `--force` rebuild cannot destroy hand-written `key` / `fields` /
    `alias` contracts. The scan *respects* an existing declaration: stems
    explained by a declared `key`/`order` regex are not fanned out into
    suffixed sub-channels. Running `init` is also optional - loading a bare
    directory with `RawDataset` bootstraps the registry on the spot.

| Option | Meaning |
|---|---|
| `--name NAME` | Dataset name for the root manifest (default: directory name) |
| `--force` | Rebuild from scratch instead of merging |
| `--as CLASS` | Interpret with a specific dataset class (default: `RawDataset`) |
| `--declare FILE\|NAME` | External declaration the scan should respect: a file, or the name of one that ships with apairo (`tum_rgbd`, `kuka_ft_imu`, ...). The in-tree `apairo.yaml` is always read; `RawDataset` family only |

`--as <Class>` takes any registered dataset class: `RawDataset`, the standard
ones (`Rellis3DDataset`, `Goose3DDataset`, `SemanticKittiDataset`,
`TartanKittiDataset`), and any a package registers through the
`apairo.datasets` entry point group. A profiled class maps its profile onto the
directories on disk, writing
canonical channel names into `.apairo/channels.yaml`. The dataset **class** is
recorded in `.apairo/dataset.yaml`, so a later `apairo status` dispatches through
the same profile instead of falling back to the generic reading.

```bash
apairo init /data/RELLIS --as Rellis3DDataset
```

---

## `apairo declare`

Scaffold a [declaration](datasets/apairo-schema.md#apairoyaml-the-declaration-human-owned)
from a directory scan -- the human counterpart of `init`:

```bash
apairo declare /data/seq                      # writes /data/seq/apairo.yaml
apairo declare /data/seq -o -                 # print to stdout
apairo declare /data/root                     # root: one file, every sequence
apairo declare /data/seq -o eval/seq.yaml     # your name, passed via --declare
```

The scaffold names every detected channel with its loader, then adds commented
hints to adapt: the **actual field list** read from the first frame's PCD
header, and a **`key:` suggestion** when a channel has no `timestamps.txt`:
from the stems (unit guessed from the width of a trailing digit run -- a
19-digit epoch suggests `units: [ns]`), or, for a table, from the column whose
header names a clock (`timestamp`, `time`, `t`, ...) and never decreases -- a
16-digit epoch suggests `units: [us]`. A stacked array (one `.npy`) gets a
commented sidecar hint, `key: {file: ...}`. A confident suggestion is written
uncommented, so the scaffold loads as generated; check it all the same. It never overwrites an existing declaration --
the file is yours the moment it exists.

| Option | Meaning |
|---|---|
| `-o, --output FILE` | Write here instead of `<dir>/apairo.yaml` (`-` for stdout) |

!!! note "Naming -- like a Dockerfile"
    `apairo.yaml` is the conventional name, auto-discovered (like `Dockerfile`).
    At a **sequence** root it declares that sequence; at a **dataset** root it
    applies to every sequence -- the union of their channels, each sequence
    loading the subset it holds, a sequence's own `apairo.yaml` refining it.
    Any other name or location works -- `<dataset>.yaml` in your eval repo, one
    file per campaign -- passed explicitly with `declare=` / `--declare FILE`
    (like `docker build -f`). The declarations that ship with apairo are passed
    by name: `--declare tum_rgbd`. Per-field precedence, highest first:
    `declare=` > `<seq>/apairo.yaml` > `<root>/apairo.yaml` >
    `.apairo/channels.yaml`.

---

## `apairo status`

Report what a dataset directory contains, without loading any heavy data: each
channel's format counts its frames and reads their shape from a listing, a
header or the first frame, and its clock gives the rate and the span.

```
apairo status [PATH] [-s ID] [--json] [--show-tf] [--missing] [--declare FILE|NAME]
```

It distinguishes **tracked** channels (declared in `.apairo`) from **untracked**
ones (channel directories present on disk but not yet registered), and surfaces
any consistency issues found by `verify_config` - plus, when the sequence
carries an `apairo.yaml` declaration, any issue found by `verify_declaration`
(ownership violations, unknown fields, invalid `key`/`order` specs).

If the directory was initialized as a specific dataset class (`init --as
<Class>`, recorded in `.apairo/dataset.yaml`), `status` dispatches **through that
profile**: it names the class, lists the sequences, and resolves canonical
channel names (`lidar`) to their real nested directories -- rather than the
profile-unaware generic reading.

| Option | Meaning |
|---|---|
| `-s, --sequence ID` | Per-channel detail for one sequence, addressed by id from the root |
| `--json` | Machine-readable output (same information as the table) |
| `--show-tf` | Include the transform layer: static calibration + dynamic `tf` channels (hidden by default) |
| `--missing` | (root) per-sequence breakdown of which channels each sequence lacks vs the union of all channels |
| `--declare FILE\|NAME` | Read the dataset through this external declaration -- a file, or the name of one that ships with apairo -- and validate it (also on `apairo check`) |

### On a dataset root - summary

```bash
apairo status /data/my_dataset
```

```
RawDataset - my_dataset   (root, 2 sequences)
----------------------------------------------------
sequences   seq_a, seq_b
raw         imu (npy), lidar (npys)
preprocess  trav_gt (npys)
untracked   seq_a/segmentation   <- run `apairo init` to register
events      14
issues      none
```

For a directory initialized as a dataset class, the header names that class and
the channels show their **canonical** names (the profile resolves the nested
directories on disk):

```bash
apairo init /data/RELLIS --as Rellis3DDataset
apairo status /data/RELLIS
```

```
Rellis3DDataset - RELLIS   (root, 2 sequences)
----------------------------------------------------
sequences   00000, 00001
raw         labels (bin), lidar (bin)
preprocess  trav_gt (npys)
events      18
issues      none
```

### Channel coverage across sequences

Sequences in a generic root carry their **own** `.apairo/channels.yaml`, so they
need not all hold the same channels (e.g. one `eval` sequence with extra
ground-truth labels). The root summary makes this legible: the `raw` and
`preprocess` lines list the **union** of the channels over all sequences, and any
channel present in only a **subset** is also listed under `exceptional` with its
coverage and the sequences that have it. (The intersection, the channels every
sequence has, is the `common` field of `--json`.) A homogeneous root shows no `exceptional` line.

```
RawDataset - my_dataset   (root, 3 sequences)
----------------------------------------------------
sequences   eval, seq_a, seq_b
raw         imu (npy), lidar (npys), trav (npys)
preprocess  -
exceptional trav (npys)  1/3  [eval]
events      32
issues      none
```

Pass `--missing` for the inverse view -- per sequence, the channels it lacks
relative to the union (sequences that have everything are omitted):

```bash
apairo status /data/my_dataset --missing
```

```
...
exceptional trav (npys)  1/3  [eval]
missing     seq_a  trav
            seq_b  trav
events      32
```

`--json` always carries the full picture under the `common`, `exceptional`, and
`missing` keys, whether or not `--missing` is passed.

### On a single sequence - per-channel detail

Point `status` at a sequence to get a per-channel table -- or, from the root, pass
`-s <id>` to address a sequence by **id** without naming its directory:

```bash
apairo status /data/my_dataset/seq_a   # by path
apairo status /data/my_dataset -s seq_a # by id, from the root (equivalent)
```

`-s` is the only way to inspect a **profiled** dataset's sequence with its
canonical channel names: the raw data lives in nested, profile-mapped directories
(e.g. `Rellis-3D/00000/os1_cloud_node_kitti_bin/`) that a plain
`status <nested-dir>` cannot interpret. `-s` resolves them through the profile.

Every column is cheap. `frames`, `shape` and `dtype` come from the channel's
format: a file listing, an `.npy` header read through `mmap`, the first image or
cloud, a table's lines counted without parsing its cells. `rate` and `span` come
from its clock: a `timestamps.txt`, a declared `key`, moved back by a declared
`latency`. A `views` line lists the synchronizations persisted in the sequence
(see [Persisting a synchronization](synchronization.md#persisting-a-synchronization)).

`span` is shown **relative to the earliest timestamp** of the sequence (printed
once on the `start` line), so absolute epoch timestamps stay readable and
per-channel start offsets are easy to compare.

```bash
apairo status /data/my_dataset/seq_a
```

```
RawDataset - seq_a   (sequence)
----------------------------------------------------------------------
start       1779893201.02s   (span shown relative to this)
channel       kind        loader  frames  rate     span         shape
imu           raw         npy     200     20.0 Hz  0.00-9.95s   (6) float64
lidar         raw         npys    100     10.0 Hz  0.03-9.93s   (4, 3) float32
trav_gt       preprocess  npys    100     10.0 Hz  0.03-9.93s   (1,) uint8   <- from lidar
segmentation  untracked   npys     98      -          -         (2, 2) uint8 <- run `apairo init`
events      400
issues      none
```

(Rate and span are not comparable across recordings, so the root view stays a
summary and the per-channel detail lives at the sequence level.)

`--json` emits the same information as a machine-readable object, suitable for
scripts and CI. On a root it carries the summary; on a sequence it carries the
full per-channel detail:

```bash
apairo status /data/my_dataset/seq_a --json
```

JSON carries the **absolute** spans (ground truth) plus the `start` reference, so
consumers can reconstruct the relative view shown in the table:

```json
{
  "name": "seq_a",
  "kind": "sequence",
  "start": 1779893201.02,
  "channels": {
    "lidar": {
      "kind": "raw", "loader": "npys", "frames": 100,
      "rate_hz": 10.0, "span": [1779893201.05, 1779893210.95],
      "shape": [4, 3], "dtype": "float32"
    },
    "imu": {
      "kind": "raw", "loader": "npy", "frames": 200,
      "rate_hz": 20.0, "span": [1779893201.02, 1779893210.97],
      "shape": [6], "dtype": "float64"
    }
  },
  "untracked": {},
  "events": 400,
  "issues": [],
  "warnings": []
}
```

A directory that is neither a sequence nor a dataset root exits non-zero with a
hint to run `apairo init`.

---

## `apairo alias`

Give a channel a clean **public name**. The on-disk directory keeps its real
name, but the dataset loads and exposes it under the alias -- so a
[`RawDataset`](async-datasets.md#rawdataset) built from `apairo-extractor` output
(channels named after ROS topics like `ouster_points`, `dlio_odom_node_odom`)
reads with the same canonical names a profiled dataset would use.

```
apairo alias CHANNEL [ALIAS] [--path PATH] [--remove] [--force]
```

```bash
apairo alias ouster_points lidar --path /data/barakuda   # ouster_points -> lidar
apairo alias dlio_odom_node_odom pose --path /data/barakuda
```

It is **root-aware**: pointed at a dataset root, it sets the alias in every
sequence that declares the channel; pointed at a single sequence, only that one.

A public name must be unique: an alias that already belongs to another channel,
or that shadows a real directory name, is **rejected** (it would make the dataset
unloadable). Pass `--force` to *reassign* an alias from its current holder (which
is then left unaliased and reported); a clash with a real directory name is never
reassignable.

```python
# now the same names everywhere -- script stays readable, naming lives in .apairo
ds = apairo.RawDataset("/data/barakuda", keys=["lidar", "pose"])
ds[0].data["lidar"]        # the ouster_points directory, exposed as "lidar"
```

`status` shows aliases: an `aliases` line on the root summary, and the per-channel
table prints the alias first with the directory in parentheses
(`lidar (ouster_points)`). Clear an alias with `--remove` (omit `ALIAS`).

The alias also works from Python:
[`apairo.set_alias(seq_dir, channel, alias)`](async-datasets.md#aliasing-channels),
or `RawDataset.register_raw_channel(seq_dir, channel, loader, alias=...)`.

| Option | Meaning |
|---|---|
| `--path PATH` | Dataset directory (default: `.`); root-aware |
| `--remove` | Clear the channel's alias instead of setting it |
| `--force` | Reassign the alias even if another channel holds it (that channel is left unaliased) |

---

## `apairo channel remove`

Drop a channel's declaration from `channels.yaml` -- the inverse of registering
one. By default the on-disk files are left in place, so the removal is reversible
(re-run `init` or re-register the channel); pass `--purge` to also delete the
channel's data directory.

```
apairo channel remove CHANNEL [--path PATH] [--purge] [--yes]
```

```bash
apairo channel remove old_labels --path /data/barakuda          # un-declare only
apairo channel remove old_labels --path /data/barakuda --purge  # + delete data
```

It is **root-aware**: pointed at a dataset root, it removes the channel from
every sequence that declares it. For a *profiled* dataset (one root
`channels.yaml`, data stored per sequence) `--purge` cascades to every
sequence's modality directory.

Removing a **raw** (source) channel, or passing `--purge`, is hard to undo, so
the command warns and asks for confirmation; pass `--yes` to skip the prompt.
Preprocessed channels (regenerable, data untouched) are removed silently. If
another channel still references the one being removed (via `timestamps_from` or
`sources`), a warning lists the now-dangling dependents.

It also works from Python:
[`apairo.remove_channel(seq_dir, channel, data=False)`](async-datasets.md), or
the class form `RawDataset.remove_channel(seq_dir, channel, data=...)`.

| Option | Meaning |
|---|---|
| `--path PATH` | Dataset directory (default: `.`); root-aware |
| `--purge` | Also delete the channel's data directory on disk (destructive) |
| `--yes`, `-y` | Skip the confirmation prompt for raw channels / `--purge` |

---

## `apairo check`

Validate a dataset's `.apairo` sidecars against the [version-1
schema](datasets/apairo-schema.md) and report any issues. Exits non-zero when
there is at least one issue, so it drops straight into CI.

```bash
apairo check [PATH] [--json] [--declare FILE|NAME]
```

```text
$ apairo check /data/my_dataset
OK -- no issues
```

It needs no `apairo init`: a directory without `.apairo` is checked as
loading would read it -- the channels it detects, with the declarations -- and
nothing is written. It is profile-aware (the same reading as `status`) and
covers:

- `channels.yaml`, and the declarations read with it (the in-tree
  `apairo.yaml`, a root's, and `--declare`);
- every channel's clock: a channel with none, a clock that does not hold one
  timestamp per frame, a timestamp that is not a number;
- the optional `dataset.yaml` manifest, `calibration.yaml` and `views.yaml`.

An unknown field does not stop loading: `RawDataset` ignores it. `check` still
reports it as an issue (`unknown field 'x' (ignored -- not in the version 1
schema)`) and exits with status 1, so a `check` run in CI fails on a field added
by another tool.

What is odd but reads as written, such as the subnormal values of a `csv` table,
is listed as a **warning** (`warnings` in `--json`), and `check` exits with
status 0.

---

## `apairo export`

Copy a subset of a dataset -- some sequences, some channels -- into a new,
self-contained root that loads on its own:

```
apairo export SRC DEST [--keys CHANNEL ...] [--sequences ID ...] [--overwrite] [--link]
```

```bash
apairo export /data/barakuda /data/barakuda_lidar --keys lidar pose --sequences seq_a
```

| Option | Meaning |
|---|---|
| `--keys CHANNEL ...` | Channels to include (default: all) |
| `--sequences ID ...` | Sequence ids to include (default: all) |
| `--overwrite` | Replace a previous export at the destination |
| `--link` | Hardlink data files on the same filesystem (near-free; falls back to copy) |

`--overwrite` deletes nothing but an export: a directory `apairo export` did not
write is refused, and so is an export to which a file, a sequence or a channel was
added since. An export made by apairo 0.11.0 or older is not recognised: delete it
yourself.

The destination is cleared only once the export can no longer be refused, and
never when the source reads data in it, through a symbolic link for instance.

---

## The `.apairo` layout

Every command reads and writes the same on-disk convention:

```
<root>/                         # dataset root
  .apairo/dataset.yaml          # identity: dataset class, name, sequence order
  seq_a/
    .apairo/channels.yaml       # channel -> loader/kind/timestamps (per sequence)
    .apairo/views.yaml          # persisted synchronizations, indices in views/
    lidar/  000000.npy ... timestamps.txt
    imu/    imu.npy             timestamps.txt
  seq_b/ ...
```

`dataset.yaml` is the root **manifest** (identity: which dataset `class` produced
the layout, plus name / sequence order); `channels.yaml` is the per-directory
**channel registry**. A profiled dataset (`init --as <Class>`) writes both at the
root -- the manifest records the class so `status` can dispatch through the
profile.

This is exactly what [`RawDataset`](async-datasets.md#rawdataset) loads, so
`init` -> `status` -> load is one coherent workflow.

!!! note "`apairo add`"
    `apairo add` (register an untracked channel) is deferred to post-1.0.
    `status` surfaces the untracked channels, and re-running `apairo init` (or
    `register_raw_channel` / `register_channel` from Python) registers them.
