# Changelog

All notable changes to apairo are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
[Semantic Versioning](https://semver.org/) — the public API and the on-disk
`.apairo` format stabilize at **1.0**.

## [Unreleased]

## [0.12.0] - 2026-12-23

### Upgrading from 0.11

- **Assign the result of `transform()`: `ds = ds.transform(...)`.** It returns a
  new dataset and leaves the one it is called on unchanged; a call whose result
  is ignored now does nothing, without a warning. `in_place=True` keeps the
  former behaviour. Code that gave no `FutureWarning` under 0.11 does not change.
- **Recompute outputs of `run_preprocess` whose source has unpadded frame
  names.** Two orders have changed: a base channel with suffixed variants beside
  it (`0.npy`, `0_intensity.npy`) is read in numeric order, not by name, and an
  `order` regex sorts on every captured group, not on the first one. Row `i` of
  an output stored by 0.11 is then the output of another frame. Loading such an
  output warns and names it; `ds.run_preprocess(<preprocessor>, overwrite=True)`
  recomputes it, and `reuse=True` no longer keeps it. Zero-padded names are
  unchanged. Two cases cannot be recognised: an output with another number of
  rows than its source has frames, and one you stored without `run_preprocess`
  and registered as raw.
- **`export(dest, overwrite=True)` and `apairo export --overwrite` delete only an
  export.** They cleared any non-empty directory. A directory `export()` did not
  write is now refused with `FileExistsError`, and so is an export to which
  something was added since (a channel computed in it, a file). What it wrote is
  recorded in `.apairo/export.yaml`; exports made by 0.11.0 or older have none, so
  delete those yourself before exporting over them.
- If you wrote a `timestamps.txt` to match the old order of such names, rewrite
  it in frame order.

### Root or sequence, and the order of frames (2026-12-23)

- One rule tells a sequence from a root, for opening, `init`, `status` and
  `check` alike (`directory_role`). A folder with channels that have a
  `timestamps.txt` is a sequence whatever lies beside them: `camera/left/` no
  longer turns it into a root of `camera` alone. The channels left unread are
  named in a warning.
- Opening one folder of tables of a root no longer drops its siblings from it.
  A folder left out of a root because its files have no clock is named in a
  warning; `apairo init` lists the sequences and silences it.
- A root's own `apairo.yaml` recognises its sequences as `declare=` does: nested
  channels (`lidar/data`) and container files (`*.h5`).
- `apairo init` on a root with a stray folder (`calib/K.npy`) no longer turns it
  into a sequence, and `init --force` frees one that was.
- `apairo init` updates `dataset.yaml` in one step under the lock, and keeps the
  fields it does not write (`class`).
- A directory that cannot be listed (`lost+found`) is ignored.
- Channels set aside for having no clock give one warning for the whole root,
  which says that a channel clockless in some sequences is left out of every
  sequence by `synchronize()`.
- A channel named `<sec>_<ms>` opened once before its `key` was declared loads
  all its frames: the milliseconds registered as suffixes no longer exclude them.
- Decimal frame names (`1305031102.2`, `1305031102.175304`) sort as the numbers
  they write under a `key` or `order` regex.
- A suffixed variant follows the `key`/`order` regex of its base channel, so both
  hold the same frame at the same row.
- Sequences whose names are equal as numbers (`demo_1`, `demo_01`) have the same
  order on every machine.
- `remove_channel` on a profiled dataset keeps the channel out of the default
  ones (a `removed` list in `channels.yaml`); `init` or registering it brings it
  back.
- A malformed `dataset.yaml` no longer prevents opening a profiled dataset.
- Opening a profiled dataset with a `times.txt` longer than its frames checks it
  once per sequence, not once per frame.

### The command line and the documentation (2026-12-23)

- `apairo check` accepts an `array_file` glob matching one file for the `hdf5`
  and `video` loaders, as loading does (the copy written by `apairo export
  --declare reassemble` failed it).
- `apairo status` on a root reads the sequences listed in
  `.apairo/dataset.yaml`, as loading does, and reports the manifest's issues.
- A sidecar or declaration that is not YAML, not UTF-8, or names a channel
  with a non-string (`0:`) raises `ConfigError` naming the file, and the CLI
  prints it instead of a traceback.
- `apairo export` on a profiled dataset says that it covers the `RawDataset`
  family only, instead of an empty message.
- Documentation snippets that were false: the cross-dataset example dropped the
  labels of all three datasets (renaming inside `sample.data` leaves `.keys`
  unchanged); the cached-prior example dropped lidar points without their
  labels; the preprocessing page addressed a GOOSE sequence instead of the root
  and previewed a preprocessor without its input; the `AsyncLayoutDataset`
  subclass recipe failed without `keys`; `DataLoader` without `collate_fn` on
  the filter and combining pages; missing names in the k-fold example; channels
  that did not exist on the synchronization page; a missing `Path` import in the API
  reference. The snippets of `README.md`
  and `docs/` now run in the test suite.

### Registration, frame counts and repeats (2026-12-23)

- `register_channel()` and `ChannelWriter` on a sequence never opened before
  register its raw channels too. The registry held the new channel alone, and
  the raw ones no longer loaded. A channel asked for that is on disk but not
  registered is named, instead of a bare `KeyError`; `apairo init` adds it.
- `apairo status` and `check` no longer count the suffixed variants
  (`0_intensity.npy`) as frames of a channel read by a `key` or `order` regex.
- `inference()` keeps a `repeat()` on its own data when a later `filter` or
  `join` picks frames by position (`IndexError`, or a length error). `.on()`
  still drops it.
- `apairo export` refuses a profiled dataset by that name, whatever its layout
  lacks as a `RawDataset`.

### From the review of the chain and the views (2026-12-23)

Behaviour changes, where the old result was empty, or an error at the first
read:

- **`filter_sequences()` raises `KeyError` on a name the dataset does not
  have**, naming those it has; it gave an empty view. A sequence that an
  earlier filter emptied is still accepted. Any collection of names works: a
  set matched nothing.
- **`inference()` refuses an output no sample holds**: a channel dropped with
  `keep=False`, published by a training-only step or by a step registered
  before `synchronize()`, or published before a `concat()`, which keeps the
  channels its datasets list.
- **`on()` refuses a `concat()` of variants of one source** (`ds.concat(ds2)`,
  `ds2` having other steps): it gave the new recording once per variant. Parts
  of one dataset (`ds.filter(a).concat(ds.filter(b))`), the same chain without
  their filters, give the recording once, not once per part.
- **`ds.sequence(id)[i]` on an asynchronous root applies the root's
  transforms**, as `ds[id, i]`, documented as its shorthand, already did.
- **`save()` refuses, by name, values it could not write or read back**:
  complex, long double, bytes and structured numpy values, sets that mix types
  or hold tuples, and a named tuple whose class cannot be imported (others now
  reload as themselves, not as a plain tuple).

Fixed, `concat()`, `window()` and the other views:

- Concatenating two views of the same root keeps its sequence names; they
  became `0/s1`, `1/s1`, and `filter_sequences(["s1"])` kept nothing. Names
  are qualified only when two known recordings share one. A sequence folder
  opened alone and its root are the same recording.
- `window()` stops at the seam of a `concat()` also when `join()`,
  `inference()` or another `window()` sits in between.
- `filter(key, fn)` reads the stored channel on a `join()` and on a `concat()`
  of views, as documented, not the transformed one.
- `synchronize(method="nearest")` takes the last event of a repeated stamp also
  before the channel's first event.

Fixed, `inference()` and `on()`:

- A `select()` no longer asks for a channel the outputs do not need:
  `on()`, and `inference()` when the step making it was pruned, raised
  `KeyError`.
- `inference()` of a cache does not replay a step added in place, after
  `cache()`, to the inference view it stored; a dataset joined with a cache of
  its own past keeps both states.
- A step registered before `synchronize()`, which does not apply it, no longer
  hides a stored channel of the same name from `on()`. The summary lists it as
  removed.
- `on()` replays a chain that joins two branches of one source, one read again
  after `filter().inference()`, and one with a step registered on a cache with
  `in_place=False`; all were refused.
- A channel published by a step on an inference view is one of its `outputs`,
  so it is in the samples of `on()` too.
- With an opaque step, `on()` synchronizes the source on the channels the
  original had: an extra channel no longer drops frames.
- `on()` a root does not read the channels the chain does not need, as on one
  sequence.
- An empty array keeps its shape in a saved chain, and dates and durations can
  be read back. `save()` accepts a chain filtered with a lambda: filters are
  not part of it.

### What a run or an export may delete, from the review of 2026-12-23

Every refusal now comes before the first deletion, and only a channel's own
files are deleted.

- `run_preprocess(overwrite=True)` refuses, before deleting anything: an input
  that is the output under its alias; an output directory that also stores
  another channel (a suffixed or nested one, or one linked to it) or files that
  are not the output's (`notes.txt`, `000001_hand.npy`); an output directory
  that is a symbolic link. It used to delete them, or to stop half way.
- `run_preprocess(reuse=True)` recomputes only what `run_preprocess` wrote: a
  channel with no recorded recipe (labels written with `ChannelWriter`, an
  output of an apairo that did not record recipes) is refused instead of being
  replaced. Pass `overwrite=True` to replace it.
- Two `run_preprocess` started together on the same output no longer both write
  it: the second is refused. A run killed while it deletes the old output no
  longer leaves a partial channel that `reuse=True` accepts.
- The output of a run that is going or was killed is reported as unfinished:
  `apairo check` and `apairo status` list it, `init` no longer registers it as
  a raw channel, loading it by name (or resuming it with `ChannelWriter`) is an
  error that says how to recover, and loading every channel sets it aside with
  a warning.
- `remove_channel(data=True)` / `--purge` refuses a channel whose directory
  holds a nested or colocated channel, whose container file (`.h5`) another
  channel reads, or that is a symbolic link.
- `export(overwrite=True)` clears the destination only once nothing can refuse
  the export any more, and refuses a destination that holds data the source
  reads through a symbolic link (a sequence, a channel or a frame).
- Fixed: every row of every sequence a `SequencePreprocessor` returns is checked
  against the output format, not only the first: a later sequence could be cast,
  read back with mixed columns, or pickled. When the format was chosen
  automatically and a later sequence cannot be stacked, all of them are written
  one file per frame -- for a `FramePreprocessor` too.
- Fixed: a `FramePreprocessor` that returns the same buffer at every call gets
  its frames stored in a stacked format, not copies of the last one.
- Fixed: recomputing a channel, or resuming it with `ChannelWriter`, keeps the
  `alias`, `latency` and `frame` it was given.
- Fixed: `export()` keeps the clocks of the source: a borrowed clock stays
  borrowed when its source is exported too, and is otherwise written with the
  source's latency taken off; `directory: "."` channels on different clocks each
  keep their own (`<channel>.timestamps`), and a table's own `timestamps.txt` or
  `key: {file: ...}` sidecar is copied.
- `export()` refuses a dataset with a `transform()`, and a `filter()` that
  repeats or reorders frames; it used to export the stored frames in order.
- Fixed: `ChannelWriter(loader="img")` rewriting a frame stored as `.jpg`
  replaces it instead of adding a `.png` beside it.
- `can_write` refuses what does not read back: an image or a table with no
  pixel or cell, a long double in `zarr`.
- New `Format.owned_names` hook: the names a channel is made of in its
  directory. The default suits a format whose files are named by extension; a
  stacked format with no extension may override it.

- **`transform()` returns a new dataset** and leaves the one it is called on
  unchanged: `in_place` now defaults to `False`, and the `FutureWarning` is
  gone. **A call whose result you ignore does nothing, silently.** In
  `ds.transform(f)` followed by `ds[0]`, the sample comes back without `f`:
  values are raw, and a channel named by `output=` (or by a preprocessor) is
  absent. Write `ds = ds.transform(f)`, or pass `in_place=True` to keep
  modifying `ds`.
- What else relied on the old default: `a = ds.transform(f)` and
  `b = ds.transform(g)` are now two independent datasets instead of `ds` with
  both steps; a view or a concat built from `ds` no longer sees a step added
  after it; a function of yours that registers steps on the dataset it receives
  must return the result.
- `join()` of a dataset with a branch of itself
  (`ds.join(ds.transform(f, output="x").select(["x"]))`, `ds` built directly)
  is a chain with two sources: `inference(...).on(source)` and `save()` refuse
  it, as they did with `in_place=False`.
- Code that already assigned the result, or passed `in_place=`, does not
  change.

### Documentation

- An **Ecosystem** tab: one page each for `apairo_ros`, `apairo_transform`,
  `apairo_preprocess` and `apairo_visu`, with their API and examples taken
  from their repositories when the site is built (weekly, and at each push).
- The `apairo_transform` examples are run by the docs build, on
  `mini_semantic_kitti`, and their output is shown: one that fails, fails the
  build.

### Added

- `run_preprocess(..., sync=...)`: a preprocessor runs on inputs that are on
  different clocks. `sync` takes the arguments of `synchronize()`
  (`reference`, required, `method`, `tolerance`) or the view it returned. The
  output is written in the source sequence on the reference's clock, with its
  own `timestamps.txt`, whatever frames the tolerance dropped. The parameters
  and a fingerprint of each channel's clock are recorded in a new `sync` field
  of `channels.yaml`, and `reuse=True` recomputes when one of them changed.
  Refused, because they could not be recorded: an external clock, a lambda or a
  local interpolator, and a view with further steps on it. The error for inputs
  on different clocks now points at `sync=`.

### What the loaders keep open, and video random access

- At most 32 HDF5 files and video decoders stay open per process, the least
  recently read closed first and reopened on the next read. A root of videos no
  longer holds one descriptor per video from construction, and reading every
  frame of many recordings no longer ends in "Too many open files".
- The rows kept from zarr chunks are bounded to 256 MiB per process instead of
  8 MiB per channel per sequence. A window no longer straddles two chunks, and
  a chunk of up to 32 MiB is read whole.
- `video`: an H.264 video encoded with intra refresh returned wrong pixels, or
  failed, for some frames read out of order. Only pictures that need no earlier
  frame are seeked to now; such a video has one, so a jump decodes from its
  start (re-encode it with IDR keyframes if that is too slow). A seek that does
  not reach its frame, as in MPEG-TS, is retried from the start.
- `video`: of two frames sharing a timestamp, the second returned the first
  when read out of order.
- A process forked while another thread was reading a video no longer
  deadlocks on its first read.

### From running apairo on eleven public datasets (2026-12-09)

Each comes with a test built from the case that hit it.

- The `csv` format reads a table with a text column beside its numeric ones (not
  read; named in a warning, in `declare`'s scaffold and in
  `CSVLoader.ignored_columns`) and a table whose rows end with a comma. A
  headerless table with trailing commas no longer loses its first row to the
  header.
- A malformed `csv` line (non-numeric or empty cell, bad clock cell, bytes that
  are not UTF-8) is reported with its file and line. Lines holding subnormal
  values (uninitialised memory) are warned about on load and listed as warnings
  by `status` and `check`, which still passes; the values are unchanged.
- `apairo status` no longer gives the number of files of a directory as the
  frame count of an unreadable table; it shows `-`.
- `Format.sample_issues` is now also called for a stacked format, with the
  channel's `array_file` or nothing. A new hook beside it,
  `Format.sample_warnings`, reports what is odd but readable; `status --json`
  and `check --json` give it under `warnings`.

- `apairo check` no longer reports a `sources` / `timestamps_from` entry that
  names a channel declared through `--declare` or an alias, nor a `key: {file:
  timestamps.txt}` as overriding the timestamps file. `verify_config` takes an
  optional `declared` list of such names.
- `apairo declare` no longer writes an active epoch `key` for zero-padded or
  consecutive counter stems (`0000000000.bin`...); it leaves a commented
  'index' hint.
- `apairo declare` finds the clock column of a `rostopic echo -p` CSV
  (`%time`, dotted ROS field names) and writes an active `key`.
- `apairo status` and `apairo check` report a channel that loading refuses
  (unreadable table, invalid hdf5 path or clock) also before `apairo init`,
  without writing `.apairo`.
- `apairo init` on a read-only tree prints one line saying it cannot write,
  instead of a traceback.
- `apairo init` run again with nothing new to register exits 0 with 'already
  up to date' (the Python API still raises `ValueError`, now its subclass
  `NoNewChannels`).
- `apairo status` lists a channel renamed by an alias once, not also as
  untracked.
- `apairo check` reports a channel of a root-level declaration that no
  sequence holds.
- A format plugin that fails to import now raises a warning naming it and its
  error, and asking for its loader raises a `KeyError` saying the plugin
  failed to load. `apairo declare` reports on stderr a format whose
  `declare_hints` raised.
- Raw datasets: a folder whose declaration names directories right under it
  (`lidar/data`) opens as one sequence; when a folder read as a root fails to
  open its sequences, the error says it was taken for a root and how to
  declare it as a sequence.
- A `timestamps.txt` holding date-time text now fails with an error naming the
  file, the line and the expected form (one number per line, in seconds),
  instead of numpy's raw message.
- `apairo check` samples the frames of a `bin` channel and reports one whose
  size is not a whole number of 4-float32 points (new `Format.sample_issues`
  hook, empty by default), instead of passing a wider layout silently.
- A plugin format with `one_channel_per_file` no longer claims, as channels,
  the frame files that a frame format already reads in the same directory.
- A declaration with no `channels` key and nothing else (a bare `version: 1`)
  is read as declaring nothing instead of being refused. One with another key
  (`channel:`, or a channel at the top level) is still refused, by name.
- Fixed: channels_needed() no longer counts the output of a window reducer as
  a channel the source must provide, so on() replays such chains.
- Added: synchronize() warns, naming the channel and the count, when a channel
  left out of method= (and of tolerance=) drops 10% or more of the reference
  frames; a root warns once per channel, not once per sequence.
- Added: synchronize() warns when a channel has repeated timestamps and the
  docs state which event previous, nearest and next take among events sharing
  a stamp.
- Added: loading a key column in integer nanoseconds warns when distinct
  instants become equal or out of order in float64 seconds.
- Docs: concepts.md states that a synchronized view keeps its clock in
  reference_timestamps.
- Changed: concat() of roots that share a sequence name qualifies the ids
  (`lift/demo_0`) instead of leaving them ambiguous; a root now lists its
  sequences in natural order (demo_2 before demo_10), also in the manifest
  `apairo init` writes, so the global frame indices of a root listing such
  names change.
- Changed: with keys=None, a channel the scan detected (not declared) that has
  no clock is set aside with one warning naming it, as long as another channel
  loads; a declared channel or one named in keys=[...] still errors.
- Faster row reads in the HDF5 and zarr loaders: the HDF5 loader looks the
  dataset up once per open handle instead of on every row, and the zarr loader
  keeps the rows of the chunk last read (at most 8 MiB) so a sequential pass
  decodes each chunk once instead of once per row.

### Fixed

- `transform(..., in_place=False)` on a cached dataset keeps the recipe behind
  the cache: the copy lost it, and `inference(...).on(source)` and `save()`
  took the cache for a source built directly and refused.
- **`load_chain()` no longer runs what a chain file assembles.** A crafted
  file built a dataset whose first frame, read at load time, chained private
  helpers of apairo into writing a Python file and running it, with no
  `trusted=`. A chain file may now name neither a dataset or a view (its
  data comes from `.on(source)`), nor a private name of apairo itself, nor a
  method (`ChannelWriter.add`, which wrote over existing data during `.on()`).
  The step libraries' private functions (`RangeFilter`'s norm) stay allowed.
- **`load_chain()` never imports the packages a file lists.** The versions
  under `"packages"` were checked by importing each name, so a file could
  import any module on `sys.path`. Versions are now read from the installed
  metadata, without importing.
- **A saved chain records the satellites' versions.** `apairo_transform`,
  `apairo_preprocess` and `apairo_visu` define no `__version__`, so a chain
  recorded an empty version for them and never warned when they changed.
- **`apairo[preprocess]` installs apairo-preprocess 0.4.** The extra still
  pointed at 0.2, the release before the correctness audit of the
  preprocessors.

Wrong data returned without an error, and data lost on disk, found by the
review of 2026-12-09; each has a test built from its reproduction:

- `ds["<sequence>", i]` on an asynchronous root returns frame i of that
  sequence (negative indices count from its end) instead of frame i of the
  first one.
- On a root, `ds.calibration` reads `<root>/.apairo/calibration.yaml` and
  warns when an edge differs between sequences, instead of the last sequence
  silently winning.
- `apairo check` reports the sequence folders that `dataset.yaml` does not
  list: the list filters the root, so they are not loaded.
- A root of bare `.h5` demonstrations opens with `declare="reassemble"`: a
  directory holding the file a declared channel reads (`array_file`) counts as
  a sequence, so no demonstration is skipped and a first failure no longer
  freezes the root.
- Frames named by unpadded integers stay in numeric order for the base channel
  when suffixed variants (`0_intensity.npy`) share the directory.
- A `key`/`order` regex on a channel no longer reads the files of the suffixed
  sub-channels that share its directory.
- `key: {file: ..., units: [ns]}` (or a one-entry `scale`) now folds the
  sidecar to seconds instead of ignoring it; `verify_declaration` checks the
  entry.
- Every form of clock (filename, column, sidecar, HDF5 array) converts
  nanoseconds, microseconds and milliseconds by one rule, `ns / 1e9`, the value
  `apairo_ros` and numpy code write: tolerance-0 matches against such a
  `timestamps.txt` are no longer lost. A stamp may differ from 0.11.0's
  (`ns * 1e-9`) in its last digit. A format plugin that computes its own clock
  should call `apairo.core.keys.to_seconds`, or its stamps pair with the row
  before under `previous`.
- The `zarr` format no longer takes a zarr 3 group for an array.
- Declarations, registries, manifests and sidecars are read as UTF-8 on every
  system. On Windows they were read in the local code page: an accent in a
  channel name or an alias came back as other characters.
- A channel whose declared `directory:` does not exist is now missing
  (KeyError when requested) instead of silently reading the folder that bears
  its name.
- `synchronize()` pairs frames that share a repeated reference stamp row for
  row (k-th repeat takes the channel's k-th event under that stamp, the last
  when fewer), instead of serving one frame twice and skipping another;
  callables are unchanged.
- `join()` now keeps the parents' frame provenance (`frame_sequence_ids`,
  `frame_stems`, `frame_channel_ids`, `frame_info`, `root_dir`, from the first
  parent that exposes them), so `window()` after a join no longer crosses
  sequence boundaries and `filter_sequences()` works.
- `window()` no longer reaches across the seam between concatenated recordings
  that share a sequence id or have none (same-named folders, StreamDataset,
  `repeat()`): `ConcatDataset` exposes a private per-frame child index that
  `WindowView` cuts on.
- `CachedDataset.keys` now come from the parent, not the first sample: an
  asynchronous cache keeps all its channels and a concat of caches no longer
  empties events.
- Steps registered on an `InferenceView` are no longer lost by `on()`,
  `save()` and a second `inference()`.
- `inference()` on a root synchronized with `reference=None` keeps each
  sequence's own reference on the view's data; the frozen reference is used by
  `on()` only.
- `save()` keeps the dtype of numpy scalar parameters (np.float64 included),
  so a reloaded chain computes in the same dtype.
- `save()` writes the opaque flag of chain nodes, so `on()` still refuses a
  chain built on a view made directly after `load_chain()`.
- `inference()` of a `cache()` no longer replays steps added in place to its
  ancestors after `cache()`.
- `run_preprocess` checks every frame against the output format, not only the
  first: a later frame a per-frame format (bin) could not hold was cast or
  flattened silently, it now raises a `ValueError` that names
  `output_format=`.
- Profiled datasets refuse a stacked per-sequence file (`poses.txt`), sidecar
  clock (`times.txt`) or clock-file set whose row count differs from the
  frames on disk, and a loaded sequence without the stacked file, instead of
  silently pairing rows by rank and shifting later frames.
- Opening a profiled dataset whose sequence name exists under several
  directories (a GOOSE scene under both `train/` and `val/`) without `split=`
  now refuses with a message naming the scene and directories, instead of
  merging them into one sequence or failing on the clock.
- `apairo declare` on frames named `<sec>.<fraction>.<ext>` (or
  `<sec>_<fraction>`) now writes a two-group key combining seconds and
  fraction, instead of an active key that read the fraction as an epoch,
  reordered the frames and gave wrong timestamps.
- `export()` / `apairo export` read the dataset through its declaration
  (`apairo.yaml` of the root or sequence, `declare=`) and fold it into the
  copy's `channels.yaml`: a declared alias, latency or clock survives, and a
  container channel (`directory: "."`, hdf5) copies its own file. `apairo
  export` gains `--declare`.
- `inventory()` and `apairo status` on a profiled dataset with modality/split
  layers above the scenes (GOOSE) list the scenes as sequences and count their
  frames, instead of the `labels`, `lidar` folders and 0 events; `status -s
  <scene>` works.
- **video**: an AVI H.264 with B-frames, whose packet timestamps do not match
  the decoded frames, is now refused with a clear error instead of returning
  frame i-1 or failing at random access.
- REASSEMBLE declaration and HDF5 page: the `pose` channel is stored `x y z qw
  qx qy qz` (scalar first), not `x y z qx qy qz qw`; the page now says to
  reorder columns 3 to 6 before converting to a rotation.
- `run_preprocess(overwrite=True)` checks every target before removing any
  output, drops the `channels.yaml` entry of an output it removed when the run
  fails, and refuses an output that is also its own input.
- `run_preprocess` no longer takes the in-progress marker of a run still going
  on the same host for a leftover: it raises `FileExistsError` instead of
  deleting and overwriting the output being written.
- `persist()` no longer loses a view when two are persisted at once, and
  refuses an unreadable `views.yaml` instead of replacing it: the registry is
  read, checked and written under the `.apairo` lock.
- `apairo init` run again without `--name` keeps the manifest's name, and from
  the root (`.`) defaults to the directory's name instead of an empty one.
- Opening a sequence with no `.apairo` writes the bootstrapped config under
  the lock and re-reads it first, so a channel registered meanwhile by another
  process is no longer wiped.
- `apairo channel remove --purge` (and `remove_channel(data=True)`) no longer
  deletes files the channel does not own: a suffixed sub-channel purge spares
  a sibling whose suffix ends the same way (`raw_intensity` when removing
  `intensity`), and purging a base channel refuses, naming the suffixed sub-
  channels that share its directory (`channel_dependents` now lists them, so
  the CLI warns first).
- `ChannelWriter` resumed on an `export(link=True)` copy no longer writes
  through the hardlinks into the source: a shared frame is replaced rather
  than rewritten, and `timestamps.txt` is swapped in from a temporary file.
- `export(link=True)` hardlinks the target of a symbolic-link frame instead of
  reproducing the link, so the export never holds a link that dangles or
  points out of it.

Crashes on plausible input, from the same review:

- `video`: an MP4 cut without re-encoding (edit list) no longer counts its
  hidden pre-roll packets, so its length, clock and first frames match what a
  player shows.
- `video`: a `VideoReader` shared by several threads serializes its reads,
  instead of corrupting memory and crashing the process.
- `video`: a DataLoader worker forked after the parent decoded frames no
  longer blocks forever (the inherited decoder is kept alive, the cyclic
  collector frozen in the child, and frames scaled with one thread).
- `TarImageWriter` reads a 3-D array whose last axis is not 1, 3 or 4 as a
  stack of mono frames `(N, H, W)`, and drops a trailing axis of size 1 before
  PIL; the MNT export of a mono camera no longer crashes.
- hdf5 channels no longer hold a file descriptor per recording from
  construction: metadata and clock arrays are read through short-lived
  handles, so a root of thousands of demonstrations opens (r10: +0
  descriptors, opens under RLIMIT_NOFILE=64).
- `BINLoader`, `IMGLoader` and `PCDLoader` ignore AppleDouble `._xxx` files
  when listing a directory themselves, like `Format.data_files`.
- `timestamps_from` resolves borrowed clocks through a chain of any depth
  whatever the channel names, opens an unrequested source for its clock only
  (it no longer appears in `timestamps`), and reports a cycle as an error.
- A channel whose clock is borrowed with `timestamps_from` from a source
  declaring a `key:` now opens on its own (`keys=['labels']`) instead of
  raising KeyError.
- Frame names `<sec>_<ms>` with an unpadded millisecond field (`100_5`,
  `100_105`) are ordered numerically on every captured group, so loading with
  `scale`/`units` no longer fails with "keys are not non-decreasing".
- Opening a profiled dataset on derived channels only (`keys=["ground"]`, or a
  preprocessor whose inputs are all derived) no longer raises `KeyError` when
  the profile's clock source is on disk.
- `remove_channel(..., data=True)` on a profiled dataset now deletes the data
  of a preprocessed channel instead of dropping its declaration, raising
  `KeyError` and leaving the files on disk.
- `WindowView` now exposes `keys` (the parent's channels, read-only), so
  `.keys`, `concat()`, `join()` and `filter().keys` work on a windowed view
  instead of raising `AttributeError`.
- `apairo declare` writes channel names (and `directory`/`array_file`) that
  YAML would read as non-strings (`0`, `2011_09_26`, `yes`) or that are non-
  ASCII as quoted ASCII-safe strings, and writes the file as UTF-8, so the
  scaffold reads back and loads in any locale.
- `RawDataset` keeps a root a root when a stray folder of bare files (e.g.
  `calib/K.npy`) sits beside its sequences, instead of reading it as a
  sequence and leaving a blocking `channels.yaml`.

### Contracts made explicit, from the same review

Some of these change behaviour; the first one changes the frames `on()`
gives on a recording with channels the chain does not read.

- `Chain.on()` now synchronizes a source as if it held only
  `channels_needed()`, as a live source subscribed to them does. A channel the
  chain does not read no longer drops frames, and its entries in
  `synchronize(method=..., tolerance=...)` are ignored. A source holding
  exactly `channels_needed()` no longer fails with "method/tolerance maps
  unknown channels" (also after `inference()` pruned the channel). **Behaviour
  change:** on a recording with more channels than the chain reads, `on()` can
  give frames that the training data, synchronized on all channels, did not
  have; the inference view on its own data is unchanged.
- **Breaking:** `calibration.yaml` entries are read by their `parent`/`child`
  fields, not their name: an entry `lidar_factory` with parent `base` and
  child `lidar` is now `cal["base_to_lidar"]`, and `cal["lidar_factory"]`
  raises `KeyError`. Two entries on the same edge give one key; reading warns,
  naming both, and the later entry wins. `apairo check` reports a name that
  contradicts the fields and a bare matrix not named `<parent>_to_<child>`.
- `run_preprocess(reuse=True)`: the recipe hashes `get_config()` when the
  preprocessor has one, so a change to a private parameter now regenerates the
  output instead of keeping the stale one.
- `run_preprocess`: a sequence output whose rows differ in shape (one label
  per point, e.g. `TraversabilityFromTrajectory` on scans of varying size) is
  written per frame (`npys`) instead of as a pickled object array that could
  not be read back; an object array is never written, and asking for it in a
  stacked format is refused with a message.
- `run_preprocess(split=...)` on a split listing frames within sequences now
  refuses to `reuse` or `overwrite` an output channel that already holds data
  (it skipped the new split's frames, or deleted the other splits'); run on
  the whole root instead, or delete the channel.
- `apairo check` now reads a `key: {file: ...}` clock as loading does, so a
  sidecar with too few values, a non-finite value or times going back is
  reported on a sequence that was never initialised instead of answering OK.
- Opening a profiled dataset from Python now notes its class in
  `.apairo/dataset.yaml` (a read-only root is left alone), so `apairo status`
  and `apairo check` read it through its profile instead of as a broken
  RawDataset.
- `apairo alias` now refuses a public name already given by an `apairo.yaml`
  declaration, and `--remove` on a channel whose alias comes from the
  declaration, naming the file to edit; both used to report success and break
  loading or do nothing.
- `apairo channel remove --purge` now says "(data deleted)" only when
  something was deleted: a table of a shared folder (`directory: .` with an
  `array_file`) loses its file, never the folder, and a purge that removes
  nothing warns instead of claiming success. `remove_channel` takes an
  optional `deleted` list to report the paths removed.
- A profiled dataset opened without `keys=` now takes its default channels
  from the profile (declared raw channels plus modalities present on disk)
  rather than from the snapshot `channels.yaml` held, which raised
  `KeysEmptyError` or missed modalities copied later; a raw channel outside
  the profile is refused by name instead of with a bare `KeyError`.
- `epoch_unit` now follows its documented widths (19 digits ns, 16 us, 13 ms,
  10 s), so a 9-digit counter is no longer taken for epoch seconds and `apairo
  declare` no longer writes an active seconds key for it.
- `synchronize()` without `reference` on a root warns once when its
  sequences pick different references (clock jitter decides between equal
  rates), and says to pass `reference=`; each sequence still picks its own,
  as in 0.11.0. Documented in `docs/synchronization.md`.
- `filter()` accepts a `range` or a tuple of indices, the form the slice
  refusal recommends (`ds.filter(range(0, 3))` used to raise `TypeError`).
- `tolerance` keeps an event whose gap equals the tolerance exactly, whatever
  the float rounding (a few ulp of margin on the comparison, for matching
  methods and interpolators).
- `verify_manifest` (so `apairo check`) now checks `sequences`: type, listed
  names that are not directories, and sequence folders not listed; a root
  whose manifest lists a missing directory raises a `ConfigError` naming it;
  docs quote numeric sequence names (`'00000'`).
- `ConcatDataset` raises `KeysEmptyError` when the datasets share no channel,
  refuses asynchronous datasets whose channels differ, and an asynchronous
  concat no longer reads one channel by index (`load()` mixed event and
  channel-rank indices; read `ds[idx].data[key]` instead).
- `register_format()` refuses a built-in name even as the first call of a
  process; it used to replace the built-in silently when called before any
  format lookup.
- Reading a valid ascii PCD with 0 points no longer emits a `UserWarning` from
  `np.loadtxt`.
- `export(link=True)` refuses, with a `ValueError`, a file that is a symbolic
  link resolving outside the source root; without `link=True` the content is
  copied as before.
- `export()` of a channel that borrows its clock from an unexported channel
  whose clock is in its file names (`key: {name: ...}`) now writes that clock
  as the copy's own `timestamps.txt`; the copy reloads (it raised "no clock
  declared").
- The inference summary flags the channels whose `synchronize`
  method/tolerance `on()` ignores, because the chain does not read them.
- `window()` also stops at a concat seam when the concat sits behind
  `filter()`, `select()` or `cache()`.

## [0.11.0] - 2026-11-11

### Added

- **`Preprocessor.start_sequence()`**: a hook `run_preprocess` calls before the
  first frame of each sequence. A preprocessor that carries state between
  frames (odometry, tracking) overrides it to forget that state; on a root of
  several sequences one instance used to carry the pose and the map of a
  sequence into the next. Stateless preprocessors are unaffected.
- **Video: the `video` format, and `decode: video` in `hdf5`**
  (`pip install apairo[video]`, PyAV). A channel is a video's frames, `(H, W,
  3)` uint8 RGB, decoded on access with random access: the packets are indexed
  once, a jump decodes from the nearest keyframe before the frame, and a
  sequential pass decodes each frame once. A channel directory holding one
  video file is detected; `key: {pts: true}` takes its clock from the
  presentation timestamps. Inside an HDF5 container, `decode: video` reads one
  value holding an encoded video. REASSEMBLE's three cameras are now channels
  of its declaration.
- **HDF5 containers: the `hdf5` format** (`pip install apairo[hdf5]`). A
  channel is one array of a container file, named by its path inside it
  (`array: /robot_state/measured_force`), and its clock is another array of
  the same file (`key: {array: /timestamps/measured_force, units: [s]}`), the
  way asynchronous robot recordings store one clock per sensor. Rows are read
  in place, a file handle opens lazily once per process, and `array_file`
  takes a name or a glob that matches one file. The format is declared, never
  detected: a container holds a whole recording, which only a declaration
  splits into channels. Guide: "HDF5 containers".
- **`Format.detectable`.** A format a channel only ever declares sets it to
  `False`: its `detect` answers no, and `check_format` checks that instead of
  detection.
- **REASSEMBLE ships as a declaration.** `declare="reassemble"` reads a
  demonstration of the TU Wien contact-rich assembly dataset as published:
  force and torque (~1.7 kHz), joints (~1 kHz), pose (~600 Hz) and gripper,
  each on its own clock. `pip install apairo[reassemble]`; sample
  `mini_reassemble`, cut from the official archive.
- **A tolerance per channel.** `synchronize(tolerance=...)` takes a dict
  mapping channels to seconds, as `method` does:
  `tolerance={"lidar": 0.05, "poses": 0.15}`. A channel it does not list, or
  maps to `None`, is unconstrained, and an interpolated channel's tolerance
  bounds both of its bracketing events. A camera reference with a lidar
  matched within 50 ms and poses interpolated between lidar-clocked events
  up to 100 ms away no longer needs 0.15 s for every channel. An unknown
  channel is refused, and so is a tolerance that is not a finite number of
  seconds `>= 0`, a single one included (a negative bound dropped every
  frame). `persist` stores a per-channel tolerance as a mapping under the
  channels' real names. A single tolerance is stored as a number, as in
  0.9, so views persisted by 0.9 reload unchanged. `apairo check` validates
  both forms.
- **`ChannelWriter` writes any per-frame format that writes, images
  included.** It knew `npys` and `bin` only, from a table of its own. It now
  writes through the format contract: `img` (PNG: `uint8` masks and images,
  `uint16` depth maps), `npys`, `bin`, or a plugin's per-frame format, with
  the format's `write_suffix`. A frame the format cannot read back unchanged
  is refused before it is written, naming its dtype and shape. `npys` and
  `bin` frames are written byte for byte as before, and resuming a channel
  picks up the frames its format reads.


### Changed

- **`transform()` keeps its in-place default one more release.** The
  `FutureWarning` announced the change for 0.11; it now names 0.12. Nothing to
  do if you already assign the result (`ds = ds.transform(...)`) or pass
  `in_place=`.
- **`ChannelWriter(loader="bin")` refuses a frame that is not `(N, 4)`
  `float32`**, as `run_preprocess` does since 0.9. It cast any array to
  `float32` and flattened it, which did not read back as written. Cast the
  frame yourself, or write it as `npys`. A stacked or read-only format is
  refused with the list of formats the writer can write.


### Fixed

- **`status`, `check` and `init` read a declared sequence.** A directory
  whose channels only a declaration names -- no `.apairo/`, no channel
  directory to detect -- was "not an apairo dataset" for the command line and
  had "no recognizable channels" for `init`, though `RawDataset` loaded it.
  A declaration, the directory's own or `--declare`, now makes it a sequence
  everywhere, unless it is a root.
- **A declared sequence is a sequence of its root.** A root's subdirectory
  counted only when it had a `.apairo/` or a channel directory a format
  detects. A recording whose channels only a declaration can name -- one HDF5
  container file, split into channels by `array:` -- has neither until it is
  opened once, so its root failed with "neither a sequence nor a dataset
  root". A subdirectory with an `apairo.yaml` now counts.
- **`ds.run_preprocess(p)` reopens the dataset as `ds` was opened.** The
  runner reopens the dataset with the preprocessor's input keys, and the
  instance form passed it only the directory: a `declare=`, a `split=` or a
  `sequences=` was lost. A sequence whose clock is declared in an external
  file failed with "no clock declared", and a selection ran on the whole
  root. The instance's own arguments are now passed again, every one but its
  `keys`, a subclass's included; a keyword argument given to `run_preprocess`
  replaces the instance's own. The deprecated `sequence_ids=` is passed again
  as `sequences=`, so the reopened dataset does not warn a second time.
- **`load(key, k)` works on a synchronized view.** It raised
  `AttributeError: 'SynchronizedView' object has no attribute 'loaders'`. It
  now returns frame `k`'s value for that channel -- the matched event, or the
  value interpolated at the tick -- and reads that channel only, where `ds[k]`
  reads them all. On a root, `synchronize()`'s result routes it to the
  sequence that holds frame `k`. A per-channel `filter(key, fn)` on the view
  reads its channel alone too, where it read every channel of every frame. On
  a dataset that cannot read one channel alone (a cached or a filtered view),
  `load` says so and names the way that works.

## [0.10.3] - 2026-11-10

The last part of the audit: the code of `apairo status` and `apairo check`,
and the `verify_*` functions, read line by line and run against datasets
loading refuses.

### Fixed

- **`apairo check` no longer answers OK for a dataset that does not load.**
  It did for a `timestamps.txt` that is not ascending, which loading has
  refused since 0.10.1. It now reports a clock file that does not parse,
  holds several columns, a value that is not finite, or times that go back.
  And when it finds nothing on an initialised dataset, it opens it and
  reports a refusal, so the two cannot drift apart again. It still writes
  nothing.
- `check` and `status` no longer crash on a `timestamps.txt` with several
  columns, on fields of the wrong type (`sources: 3`), on a `dataset.yaml` or
  a `calibration.yaml` that is not a mapping or not YAML, on a transform
  matrix that is not numeric, or on a malformed `apairo.yaml` in a directory
  without `.apairo`.
- Loading over such files raises `ConfigError` naming the file and the field,
  where it raised `TypeError` or `AttributeError`. A malformed calibration
  entry is skipped, as documented, instead of failing the load.

### Security

- A `dataset.yaml` cannot list a sequence outside its root (`../elsewhere`):
  the names are validated like every other name read from a sidecar.

## [0.10.2] - 2026-11-10

The audit of 0.10.0 continued over what the review had not read: the
loaders, the writers, `config.py`, `export`, persisted views and the command
line. It found more ways of reading or deleting the wrong thing quietly.

### Security

- **Deleting stays inside the dataset.** `remove_channel(..., data=True)`
  (`apairo channel remove --purge`) built the paths it deletes from names read
  in `channels.yaml`, unchecked: on a downloaded dataset, a channel called
  `../other` deleted a directory outside it. Names are validated and the
  resolved path must stay inside the dataset.
- **A plugin cannot take a built-in command's name.** An installed package
  declaring a CLI plugin called `status`, `init` or `export` replaced
  apairo's command.

### Upgrading from 0.10.1

- **Frames named by plain integers are read in numeric order.** Per-frame
  files were listed by name, so `0.npy` ... `11.npy` were read as 0, 1, 10,
  11, 2, ... and paired with the timestamps 0 ... 11: every frame got another
  frame's time. `npy`, `bin` and `pcd` were affected. Zero-padded names are
  unchanged. If you wrote a `timestamps.txt` to match the old order of
  unpadded names, rewrite it in frame order.
- `export(dest, overwrite=True)` refuses a destination that is the dataset
  being exported, holds it, or lies inside it. The first two deleted the
  source.
- An ascii PCD whose payload does not hold the points its header declares,
  and a binary PCD without `POINTS` or `WIDTH`, are refused. They read as a
  short or an empty cloud.
- A `timestamps.txt` with several columns is refused: a clock file holds one
  time per line.
- `TarImageWriter` takes `uint8` images only. It cast everything to `uint8`
  before encoding it as JPEG: a 16-bit depth wrapped modulo 256.
- A frame of a `bin` channel written through `ChannelWriter` must be
  `(N, 4)`.

### Fixed

- A stacked `npy` channel whose directory holds several arrays, with no
  `array_file`, warns which one it loads. It loaded whichever sorts first.
- `TarImageLoader` keeps the values of 32-bit and float images. It converted
  them to 8-bit RGB: a depth of 60000 became 255.
- `load_view()` validates the index file of a persisted view: a negative
  index read a frame counted from the end.
- `apairo check` and `apairo status` report a `channels.yaml` that is not
  YAML or not a mapping of channel entries, instead of crashing. Loading over
  one raises `ConfigError`, naming the file.
- `ChannelWriter` writes `timestamps.txt` in the order the loader reads the
  frames.
- A channel named like a format (`npy`, `img`) and without a clock gets the
  message that says how to declare one, not a `KeyError`.

## [0.10.1] - 2026-11-10

A code review of 0.10.0 found one security flaw and four ways of getting
wrong data without an error. Upgrade if you load chain files you did not
write, or datasets you did not check by hand.

### Security

- **`load_chain()` could run any function.** The trust check looked at the
  module a name starts in, then followed the attribute path freely, so a
  crafted chain file naming `apairo.<module>:os.system` passed. A name must
  now resolve to a class or a Python function defined at that very path, and
  a chain may only replay the dataset methods a chain records. A chain file
  still chooses which trusted classes are built and with which arguments:
  load one as you would a configuration file, from a known source.

### Upgrading from 0.10.0

Four loads or calls that used to succeed with wrong data are now refused.

- A `ProfiledDataset` whose channels hold as many files but not the same
  frames (lidar 0, 1, 2 beside labels 1, 2, 3) raises `ValueError` instead of
  pairing each scan with another frame's label. A constant suffix per channel
  (GOOSE) is set aside.
- A `timestamps.txt` that is not ascending raises `ValueError`, as a declared
  `key` already did: `synchronize()` matched its frames to the wrong instants.
- `filter(mask)` with a boolean array keeps the `True` frames. It used to
  read the mask as the indices 0 and 1. A float array, or an index out of
  range, is refused at the call.
- `ProfiledDataset.sequences` is a property, as on the asynchronous family.
  `ds.sequences()` still works and emits a `DeprecationWarning`.

### Fixed

- `filter(key, fn)` evaluates the stored channel on a filtered or selected
  view too, as documented; the predicate received transformed data there. A
  channel published by `transform(..., output=)` can be filtered on: the
  documented example raised `KeyError`.
- `synchronize()` warns when the dataset it is called on carries transform
  steps: it reads the stored channels, so those steps were dropped silently.
- An interrupted `run_preprocess` (an error, Ctrl-C, a killed process) no
  longer leaves a directory that neither `overwrite=True` nor `reuse=True`
  would touch, and an interrupted overwrite is not mistaken for a complete
  output by `reuse=True`.
- A sequence preprocessor reads its frames one at a time; the whole sequence
  was loaded in memory before the call.
- `.apairo/channels.yaml`, `dataset.yaml` and `calibration.yaml` are written
  atomically, and registrations hold a lock: two preprocessors run in
  parallel on one sequence no longer lose each other's channel.
- A `CachedDataset` cached from a dataset without sequence ids raises
  `AttributeError` for `frame_sequence_ids`, `frame_stems` and
  `frame_channel_ids` instead of returning `None`.
- Clearer refusals, at the call: `filter(idx).synchronize()` on an
  asynchronous dataset no longer answers "already synchronous";
  `concat(a, b).synchronize()` on asynchronous datasets is refused instead of
  failing on first access; `ds[0:3]` names `ds.filter(range(...))`.

### Changed

- Internal: the asynchronous layout keeps one record per channel instead of
  six parallel dictionaries.

## [0.10.0] - 2026-11-09

### Upgrading from 0.9

- **Assign the result of `transform()`: `ds = ds.transform(...)`.** In 0.11
  `transform()` will return a new dataset and leave the one it is called on
  unchanged. Assigning already works in 0.9, where the method returns the
  dataset itself, and gives the same result after the change. Code that
  ignores the return value, or keeps two names for one dataset
  (`a = ds.transform(f)` then `ds.transform(g)`), will behave differently.
- Pass `in_place=False` to adopt the 0.11 behaviour now, or `in_place=True`
  to keep modifying the dataset. Either silences the warning below.

### Added

- **`inference(outputs)`: the chain of a dataset, as deployed.** Every
  dataset method that returns a new dataset now records the call that built
  it, so the chain can be read back from the final dataset. `inference()`
  returns an `InferenceView` that keeps what the outputs need (from what each
  step reads and writes), removes steps marked `inference = False`
  (augmentations) and drops `cache()` and `repeat()`. Frame filters stay.
  `view.summary` lists what was kept and removed, and flags non-causal
  synchronization, opaque sample-level steps, stateful steps and joins with a
  second source; `causal=True` refuses a non-causal chain. The view is a
  snapshot: the training chain is not modified. See
  `docs/inference.md`.
- **`.on(source)`** replays the chain on another source with the same channel
  names: each operation is called again, the source's steps are carried
  over, filters, caches and repeats are dropped.
  `chain.channels_needed()` names what the source must provide.
- **`.save(path)` and `load_chain(path, trusted=...)`**: the chain as a JSON
  declaration (class paths and the values that rebuild them), not a pickle.
  Loading imports from apairo, its satellites and the packages named in
  `trusted=` only. A step that cannot be declared (a lambda, a C object, a
  model's weights without `get_config()`) is refused by name.
- `Compose.transforms` exposes the parts of a `Compose`.
- **The ecosystem as extras**: `apairo[ros]`, `apairo[transform]`,
  `apairo[preprocess]` and `apairo[visu]` install `apairo-ros`,
  `apairo-transform`, `apairo-preprocess` and `apairo-visu` (with its browser
  studio), now on PyPI. They are install shortcuts: apairo never imports them.
  `apairo-ros` is the former `apairo_extractor`, renamed before its first
  release; its command is `apairo ros extract`, and `apairo extractor` stays.

### Deprecated

- **`transform()` without `in_place`.** It still modifies the dataset and
  returns it, and now emits a `FutureWarning`: the default becomes
  `in_place=False` in 0.11, as `synchronize`, `window`, `filter`, `select`
  and `cache` already return a new dataset.

### Fixed

- `docs/transform.md`: the chained snippets were not valid Python (a line
  starting with `.transform(` outside parentheses), and the `output` section
  claimed that two steps reading `lidar_f` were independent branches, while
  the first, without `output`, replaced `lidar_f` for the second.
- The lazy preview of a preprocess (`docs/preprocessing.md`) registered the
  preprocessor on `ds` before `ds.run_preprocess(p)`; it now uses
  `in_place=False`.

## [0.9.0] - 2026-10-29

### Upgrading from 0.8

What 0.8 code or data may meet, and what to do:

- **`apairo.core.config.KNOWN_LOADERS` is gone.** Use
  `apairo.core.formats.format_names()`.
- **`apairo.loader.str_to_loader` is read-only.** Register a `Format` with
  `register_format()` instead of assigning into it.
- **`WRITERS` no longer decides what `run_preprocess` writes.** Formats do;
  customize writing with a format plugin (`write_frame` / `write_channel`).
- **Preprocess outputs** follow the format rule (see Added). Three declared
  formats write differently:
  - `output_loader="bin"` holds `(N, 4)` `float32` clouds only, which 0.8 cast
    to silently. Cast them yourself, or use `npys`;
  - a `SequencePreprocessor` with `"bin"` writes one file per frame, not one
    stacked `.bin`;
  - a `FramePreprocessor` with `"npy"` writes one stacked array. 0.8 wrote
    per-frame `.npy` files that loaded back as scalars.

  `Preprocessor.output_loader` now defaults to `None` (apairo chooses): read
  an output's format from `channels.yaml`, not from the attribute.
  `overwrite=True` replaces the output's directory wholly. An output may not
  take the name of a raw channel or of an alias, and a directory holding data
  apairo did not register is refused.
- **A clock must fit its frames.** Loading refuses a channel whose clock does
  not hold one finite timestamp per frame. `apairo check` exits 1 on it, and
  on a channel with no clock, where 0.8 exited 0. Run `apairo check`, then fix
  the `timestamps.txt` or the stray frame it names.
- **`apairo status`** counts each channel's frames through its format, not the
  lines of its `timestamps.txt`. `--json` gains a `views` key.
- **GOOSE labels are the class.** The instance id is `raw >> 16` of the
  `.label` files, and samples now carry a timestamp.
- **A `split=` a profile does not declare is refused**, where 0.8 ignored it
  (SemanticKITTI declares none). Select sequences with `sequences=[...]`.
- **A profiled dataset's derived `bin` channel loads as `(N, 4)`**, not flat.
  Drop a manual `.reshape(-1, 4)`.
- **`apairo.cli.DATASETS` is gone.** Use
  `apairo.dataset.registry.dataset_names()` / `get_dataset()`.
- **`synchronize()` on a root returns a `SynchronizedSequences`**, a
  `ConcatDataset` that can also `persist`. Code using it as a concat is
  unchanged.

### Added
- **A new storage format is a plugin, not a core change.** Every channel is
  now read through one public contract, `apairo.core.formats.Format`: which
  directories hold the format, which files are its frames, the loader that
  decodes one, the clock forms its data provides, the channel fields it reads,
  what `status` shows and what `declare` suggests. A package registers one
  through the `apairo.formats` entry point group (or `register_format()` in
  process), and `loader: <name>` then works in `init`, `declare`, `check`,
  `status`, loading and `synchronize()`, with its own fields and `key` forms
  accepted by `check`. The seven built-in formats moved onto the same
  contract, and the read path no longer names a format (a test enforces it):
  the CLI, the configuration checks and the asynchronous dataset ask the
  registry. `apairo.testing.check_format` is the conformance check a plugin
  runs in its own tests. The new guide "Write a Format Plugin" builds a
  complete `.xyz` point-cloud plugin in about forty lines, and the test suite
  installs that plugin through its entry point and runs it end to end. A
  plugin that fails to import is skipped with a warning; a built-in name
  cannot be taken over.
- **New public names.**
  - `apairo.core.formats`: `Format`, `Facts`, `register_format`,
    `format_names`, `formats`, `get_format`, `find_format`, `detect_format`.
  - `apairo.testing`: `check_format`, `check_dataset`.
  - `apairo.Convert`, which is also `apairo.preprocess.Convert`.
  - `apairo.dataset.registry`: `register_dataset`, `get_dataset`,
    `dataset_names`, `declaration`, `declaration_names`.
  - `SynchronizedView.persist`, and `load_view` on a sequence and on a root.
  - `AsyncLayoutDataset.channel_format`.
  - The `latency` channel field.
- **A preprocess writes in any format, its input's by default.** The format
  contract covers writing too:
  - a format stores a frame (`write_frame`) or a whole channel
    (`write_channel`), says what it can hold (`can_write`), and must read back
    unchanged what it wrote, which `check_format` verifies;
  - `npys`, `npy`, `img` (PNG), `bin`, `zarr` and `csv` write, and a plugin
    can too;
  - an output goes in the format the run asks for
    (`run_preprocess(..., output_format=...)`), else the preprocessor's
    `output_loader` (now optional), else its input channel's format when that
    format can hold it, else `npys` / `npy`. An image mask stays an image, a
    crop of `.xyz` clouds stays `.xyz`;
  - a stacked format can take a frame preprocessor's output, stacked per
    sequence;
  - a format conversion is a preprocess: `Convert("velodyne_0", to="zarr")`
    writes a derived channel with its clock and provenance;
  - a format that cannot hold an output, or is read-only, is refused by name,
    and every output's format is decided before any is written;
  - a stacked format chosen automatically falls back to one file per frame
    when the outputs change shape. A run over a split listing frames never
    writes a stacked output, which could not hold them.

  Preprocessors that declare `output_loader` keep it. Three declared formats
  now write differently; see "Upgrading from 0.8". `apairo_preprocess`'s
  suite passes.
- **Standard datasets ship with apairo and install by name.**
  - `pip install apairo[tartan]` (also `rellis`, `goose`, `semantic-kitti`,
    `tum`, `euroc`, `kuka`) brings what reading that dataset needs. The install
    line stays the same if a dataset later moves to a package of its own.
  - Shipped declarations are selected by name: `declare="tum_rgbd"`,
    `--declare euroc_vicon_room`.
  - `apairo init --as` takes its classes from a registry. `TartanKittiDataset`
    joins the list, and a dataset kept in its own package registers through
    the `apairo.datasets` entry point group.
  - Adding a standard dataset is a pull request: a declaration or a profiled
    class, a miniature fixture, a guide and an extra ("Adding a Dataset").
- **A synchronization can be persisted, and reloaded as the same frames.**
  `synchronize(...).persist(name)` writes what the view is into the
  sequence's `.apairo`, with no data copied: the kept reference ticks, one
  index array per channel, the method, the tolerance, and a fingerprint of
  every source channel (its frame count and a hash of its clock).
  `RawDataset(seq).load_view(name)` rebuilds the same synchronous dataset from
  those indices without matching again. It refuses a view whose sources
  changed since -- a frame added, a timestamp moved, a `latency` declared, or
  another declaration -- and names the channel. On a root, each sequence keeps
  its own view. An interpolated channel takes its interpolator again at load
  (it is code, not state); a custom matcher is not needed. Channels are
  stored under their real names, so an alias added later does not strand a
  view. `apairo status`
  lists a sequence's views, `apairo check` validates `views.yaml`, and the
  schema documents it. On a real TartanDrive sequence, the view of 5041 frames
  over three channels is a 162 KB index file. Its frames reload identical.
- **`latency`: a sensor that stamps its readings late, corrected by
  declaration.** A channel field in seconds -- how long before its timestamp
  each frame was captured -- that moves the channel's clock back, whatever its
  source (a `key`, a `timestamps.txt`, a borrowed clock), before
  `synchronize()` aligns it. A suffixed or colocated sub-channel, which reads
  its directory's clock, takes that directory's latency. `status` shows the
  corrected span, and `check` wants a finite number (YAML's `8e-3` string
  counts as one).
- **Guide: the KUKA F/T and IMU logs, a robot arm read in place.** Three
  sensors, each with its own CSV file and microsecond clock: orientation at
  100 Hz, force/torque at 700 Hz, IMU at 254 Hz. The `kuka_ft_imu`
  declaration ships with apairo and declares the IMU's documented 8416 µs
  delay. The example (`examples/kuka_ft_imu.py`) finds that delay in the
  data, by fitting the IMU's acceleration to the force while the arm rotates.
  The IMU shows up 7.6 ms late on the logged clocks, and −0.8 ms after the
  correction. It then aligns both sensors onto the robot's clock. CI runs it
  on a real excerpt of the record (`mini_kuka_ft_imu`, CC BY 4.0); the guide's
  figures come from the full record.
- **Every standard dataset is checked on a sample of it, against one
  contract.**
  - `apairo.testing.check_dataset` opens a sample as a user would, with
    `init` then loading. It checks:
    - that every channel's frames keep their dtype, rank and shape;
    - that the clock is finite, has one timestamp per frame and never goes
      back;
    - that `apairo check` reports nothing;
    - that the splits do not overlap;
    - that a preprocess output writes and reads back;
    - what the sample's card expects: shapes, dtypes, label ranges.
  - Each sample is described by a card in `test/assets/samples.yaml`: its
    source, licence and expectations. CI fails when a standard dataset or a
    shipped declaration has no sample.
  - `pytest -m realdata` runs the same checks on full copies named by
    `APAIRO_REAL_*` variables, through a stand-in of links, so nothing is
    written next to the data.
  - New real samples: `mini_goose`, 9 scans of the GOOSE archives, and
    `mini_semantic_kitti`, real SemanticKITTI labels with synthetic clouds,
    since KITTI's scans need a registration. Both are rebuilt by
    `fetch_public_samples.py` from the official archives with HTTP range
    requests.
  - A dataset package runs the same check in its own tests.
  - The check validates a shipped declaration against the sample, as
    `apairo check --declare` does.
- **`csv` loader: a text table is a channel, its clock a column.** IMU logs
  and ground-truth trajectories in most SLAM datasets are one table with one
  row per frame and the timestamp in a column -- EuRoC's `imu0/data.csv`, TUM
  RGB-D's `groundtruth.txt`. `loader: csv` reads it in place (comma, tab or
  whitespace separated, `#` comments, names from a header row or from EuRoC /
  TUM style header comments, trailing `[unit]` dropped), and the new
  `key: {column: <index or name>, units: [ns]}` form takes the clock from a
  column, keeping it out of the frame data. An integer nanosecond stamp is
  converted exactly before scaling. `fields` selects columns by name and
  `array_file` names the table (a `.txt`, or one of several); `directory: "."`
  reaches a table at the sequence root. A UTF-8 byte-order mark (Excel's
  "CSV UTF-8") is dropped. `init` detects a directory holding one `.csv`,
  `status` reports its rows, rate and width -- counted without converting a
  cell, 0.3 s for 600,000 rows -- and `check` validates the column key.
- **A directory that holds its data files itself is a dataset.** `init`
  answered "no channels" for a channel directory opened on its own
  (`seq/velodyne_0`) and for a logger's folder of CSV tables. A directory with
  no sub-directory is now a sequence of its own: its frames are one channel
  named after the directory (with its suffixed variants), and each table is one
  channel named after its file -- or after the directory when it is alone --
  all reading from `directory: "."`. Loading, `init` (merging by default), `status`,
  `check` and `declare` accept both entry points; a directory with a
  sub-directory keeps its meaning, so a table beside channel directories is
  not picked up on its own.
- **`declare` suggests a table's clock column.** For a `csv` channel with no
  `timestamps.txt`, the column whose header names a clock (`timestamp`, `time`,
  `t`, ...) and never decreases becomes `key: {column: ...}`, its unit guessed
  from the width of an epoch. On a real KUKA recording (three CSV logs at 100,
  254 and 698 Hz), `init`, `declare` and `status` now give every rate with no
  edit.
- **Dataset guides: TUM RGB-D and EuRoC MAV, read from a declaration only.**
  Two docs pages walk through a well-known SLAM dataset loaded in place by
  `RawDataset` -- no subclass, no conversion: where each clock lives (image
  filenames in seconds or nanoseconds, a column of a text table), the
  `apairo.yaml` that says so, and a `synchronize()` call with what each
  match's offset tells you. The declarations ship with apairo, by name
  (`tum_rgbd`, `euroc_vicon_room`, `euroc_machine_hall`), with
  two runnable examples, `tum_rgbd_associate.py` and `euroc_synchronize.py`.
  All three were checked against real sequences (`freiburg1_xyz`,
  `V1_01_easy`, `MH_05_difficult`); CI runs the examples on synthetic
  miniatures of the layouts (`test/assets/mini_tum`, `mini_euroc`, generated
  by `make_slam_fixtures.py`). The TUM guide compares `synchronize(nearest)`
  with TUM's own `associate.py` on a real sequence: 789 of its 792 pairs are
  identical, and the difference -- per-frame matching against one-to-one --
  is stated rather than glossed over.
- **Three things a first session tries now work.** Found by going through the
  Quickstart on a fresh install, against a real rosbag extraction:
  - `ds[-1]` is the last sample, on every dataset and on a `SequenceView`.
    Below `-len(ds)`, the `IndexError` gives the allowed range. The
    `(sequence, index)` tuple of profiled datasets is unchanged.
  - `print(ds)` shows `RawDataset(n=21236, keys=['imu_data'], root='...')`:
    the length, the number of sequences on a root, the keys and the root. It
    is built from what the dataset already holds and never loads a frame. The
    views keep their own summaries.
  - `sample["lidar"]` is `sample.data["lidar"]`, and `"lidar" in sample`
    works. Channel names are free, so `sample["timestamp"]` reads a channel
    of that name; without one, the `KeyError` points to `sample.timestamp`.
    A `Sample` is still a dataclass, not a mapping, and is not iterable.

### Changed
- **`status` counts what loading reads.** A channel's frame count, shape and
  dtype now come from its format, over the same frame files loading resolves
  (a `key`/`order` regex, a suffixed variant), rather than from the length of
  its `timestamps.txt`; a mismatch between the two is still reported by
  `check`. The shape is read off the frame loading calls frame 0: on an
  export of clouds named `<scene>_<stamp>.pcd`, `status` showed the
  alphabetically first file (45658 points) where loading starts at the
  earliest stamp (48533). A `zarr` channel now shows its shape. On the TUM,
  EuRoC (both halls), KUKA, TartanDrive and evaluation exports at hand,
  `status`, `check` and `declare` are otherwise unchanged, byte for byte.
- **`declare` gives a stacked array a sidecar hint.** A lone `.npy` without a
  `timestamps.txt` used to get a filename `key` regex, which `check` then
  refused on a stacked loader; it now gets a commented `key: {file: ...}`,
  which `check` accepts.
- **A profiled dataset reads its derived channels through their format.**
  SemanticKITTI, Rellis, GOOSE and the other profiled datasets read a
  preprocess output by its file extension. A derived `bin` channel came back
  flat instead of `(N, 4)`, and a derived image channel was not found. It is
  now opened by its format, so every format that writes reads back there too,
  per frame or stacked per sequence. Their raw modalities are unchanged: their
  YAML profiles describe them.
- **Overwrite protection looks at the output channel's directory**, in
  every sequence of a root. `run_preprocess` refuses to write into a channel
  directory that already holds data, whatever the format; it used to look
  for the first frame file of the first sequence.
- **`status -s` reads a profiled sequence as loading reads it.** On a Rellis
  root it showed `?` shapes and left `poses` out; it now gives every
  channel's frames, shape, dtype and the camera clock's rate.
- **`check` needs no `apairo init`.** On a directory without `.apairo` it
  checks the channels loading would detect, with the declarations, and writes
  nothing. It used to report "not initialized" and exit 1, even on a
  directory that loads as it lies (the TUM, EuRoC and KUKA guides open theirs
  without `init`). It now exits 1 only on what loading refuses, such as a
  channel with no clock.
- **Logo.** The two clinking databases are drawn solid, and the wordmark is
  heavier to match. `docs/resources/logo/` holds the avatars and the mark for
  light and dark surfaces; the docs header, which is charcoal, shows the
  light-on-dark mark, where the left database used to vanish. The README does
  the same with the full logo under GitHub's dark theme.
- **Docs.** The installation page has an Ecosystem section: what the
  extractor, transforms, preprocessors and viewers do, the install line that
  works today (from GitHub) and the `apairo` command each adds; the README
  links to it. The tab that held transforms, filtering, caching and
  preprocessing is now "User Guide", and `synchronize()` has its own page
  instead of the end of Async Datasets. The build validates anchors. The
  Command Line page opens on a typical session, from bags to a viewer, and
  its Ecosystem commands section lists `extractor`, `studio`, `rerun` and
  `visu` with an example each. It moved out of Getting Started into a tab of
  its own, and the Quickstart points to it.

### Removed
- `apairo.core.config.KNOWN_LOADERS`: the registry is the list of formats,
  `apairo.core.formats.format_names()`. `apairo.loader.str_to_loader` stays, as
  a read-only view of the registry.

### Fixed
- **A filtered dataset keeps its channels.** `ds.filter(...)` had no `keys`,
  so the README's pipeline (filter, then join) and a concat of filtered
  datasets failed with an `AttributeError`. This bug dates back to 0.8.
- **`split=` is no longer silently ignored.** On SemanticKITTI, whose profile
  declares no split, `"train"`, `"val"` and `"bogus"` all returned every
  sequence. A split a profile does not declare is now refused, naming the
  ones it has.
- **A preprocess output never replaces what it should not.** With 0.8's
  `overwrite=True`, files of the previous output stayed beside the new ones. An
  output could also take a raw channel's name, or an alias, in a sequence
  other than the first. Both now refuse; see "Upgrading from 0.8".
- **GOOSE labels are the class, and GOOSE has a clock.** A GOOSE label holds
  the class in its lower 16 bits and the instance in the upper 16, like
  SemanticKITTI, but the profile did not mask it. On real scans, 13 to 20% of
  the points came back as values up to 18,939,940 instead of a class from 0 to
  59. The tests drew labels from 0 to 63, so they could not see it; the real
  sample's expected range does. The profile also reads each scan's capture
  time from its file name (`<scene>__<frame>_<ns>_vls128.bin`), which GOOSE
  had been loaded without. A tree in the GOOSE format whose files are named
  otherwise stays clockless, as one without its clock source does. The
  clock reads the selected split only, should a scene name recur across
  splits.
- **A clock must hold one timestamp per frame.** The timeline gives a channel
  one slot per timestamp, and nothing checked that this matched its frames: a
  `timestamps.txt` one line short silently dropped the last frame (a gap in
  the middle shifted every later frame onto the wrong timestamp), while a long
  one -- or a `timestamps_from` borrowed from a channel with more frames --
  built fine and died later on a bare `IndexError`. Loading now refuses such a
  channel at construction, naming both counts and where the clock came from.
  Checked on every apairo dataset at hand before landing: none was affected.
- **`check` is quiet on what apairo's own tools write.** Every dataset from
  `apairo_extractor` was reported for `transform: unknown field 'source'` --
  the extractor records the TF topic a transform was read from. `source` is now
  a v1 transform field (provenance, descriptive like the rest). A sidecar
  written before 0.2.1 carried `has_timestamps` on every channel, one warning
  each; it is now reported once per file as deprecated, naming the channels
  and saying to delete the lines. On the local barakuda extractions, `check`
  goes from two warnings to none, and from two to one notice.
- **An index file is not a channel.** Since the `csv` loader, any directory
  holding a `.csv` was detected as a table channel -- EuRoC's `cam0/`, whose
  `data.csv` pairs each stamp with an image filename, became a channel that
  could not load. A `.csv` (or `.txt`) is now detected only when its first rows
  read as a numeric table.
- **`status` shows a suffixed variant's own shape, and a sparse rate.** A
  suffixed channel (`velodyne_0_intensity`) showed the shape of the base
  frames beside it; it now reads its own files. A channel with a frame every
  few seconds printed `0.0 Hz`; it prints `0.021 Hz`.
- **A preprocessor with several inputs runs on an asynchronous dataset.**
  `run_preprocess` iterated the interleaved event timeline, one channel per
  sample, so a preprocessor with two or more `input_keys` died on its first
  frame with a `KeyError` -- every multi-input preprocessor was limited to the
  synchronous profiled datasets. When the inputs share one clock (identical
  timestamps: a channel derived through `timestamps_from`, or derived channels
  with equal `timestamps.txt`), the runner now zips them row for row, for
  frame and sequence preprocessors, on a sequence or a root; the output is
  numbered by row and stamped by that clock. Inputs on different clocks are
  refused before anything is written, naming each channel and its frame
  count: pairing them is a synchronisation, which the runner does not guess.
  Checked on a real TartanDrive sequence with `GroundHeightFromLabels`
  (voxelised cloud + ground labels), which failed on `KeyError:
  'ground_ransac'`.
- **`status` and `check` read the layout through `--declare`.** An external
  declaration was only validated, not applied: a channel whose clock it
  declared showed up without its rate, a table channel it added did not show
  at all, and `check` -- since it reports clockless channels -- called a
  dataset that loads fine with `declare=` broken. Both now merge the file
  last, as loading does, so they describe what `RawDataset(..., declare=...)`
  sees. Found while checking the TUM declaration against a real sequence.
- **`status` shows the rate and the shape of every channel.** A channel whose
  clock is a declared `key` -- parsed from its filenames, or read from a named
  sidecar -- printed `-` for its rate and span, because only a
  `timestamps.txt` was read; `img`, `bin` and `pcd` channels printed `?` for
  their shape, because only `.npy` headers were. The key is now parsed the
  way loading parses it (and ahead of a `timestamps.txt`, as loading does),
  and the shape and dtype come from the channel's first frame. Seen on the TUM
  and EuRoC guides, whose image channels now read `30.0 Hz` and
  `(480, 640, 3) uint8`.
- **`check` sees what loading refuses.** It now reports, without loading
  anything, a channel whose clock does not match its frame count and a
  channel with no clock at all (no `timestamps.txt`, `key` or
  `timestamps_from`) -- both used to pass as `OK -- no issues`.

## [0.8.0] - 2026-09-02

### Added
- **A dataset root's `apairo.yaml` applies to every sequence.** The root file
  is the dataset-wide contract -- typically the union of the sequences'
  channels -- propagated below each sequence's own `apairo.yaml` (per-field
  precedence: `declare=` > sequence file > root file > registry). In
  load-everything mode a sequence skips declared channels it does not hold
  (an explicitly requested missing channel still errors), and `available`
  reflects what is actually on disk. `apairo declare <root>` now writes
  `<root>/apairo.yaml` (one scaffold, every sequence) instead of requiring
  `-o`, and `apairo declare --help` explains the contract, the naming rule
  and the examples. A sequence opened **standalone** inherits its parent's
  `apairo.yaml` automatically (one-level upward look), so entering a dataset
  by a sequence -- `RawDataset(root/"seq")`, `apairo studio root/seq` -- reads
  the same contract as entering by the root; `status` and `init` inherit the
  same way.
- **`CITATION.cff`.** The repository declares how it wants to be cited, so
  GitHub shows a "Cite this repository" box and reference managers read the
  entry directly. The DOI field is filled from the Zenodo archive of this
  release.

### Fixed
- **An empty `channels.yaml` no longer crashes every command.** A truncated or
  stray whitespace-only sidecar (seen on a shared vault) made `yaml.safe_load`
  return `None` and every reader die on `.get` -- `read_config` and
  `load_profile` now read it as `{}`, so `status`/`check` report the malformed
  file as an issue instead of a traceback.
- **`apairo status` now sees what loading sees.** The in-tree declaration is
  merged over the registry before rendering, and a channel enumerated by a
  `key`/`order` regex counts only the loader-extension files whose stem
  matches — colocated schema yamls or archives no longer inflate `frames`
  (a 6-label channel used to report 13). The scaffold's `key:` hint also got
  honest: it inspects only the loader's own files (a stray `.tar.xz` no longer
  hijacks the stem inspection), keeps a literal tail after the epoch in the
  suggested regex (`(\d+)_toaster$`), and is emitted **uncommented** when the
  channel is unloadable without it and the guess is confident — a scaffold
  should load as generated.
- **`directory:` is now honored for plain channels, including nested relative
  paths.** The schema always described `directory` as "the on-disk subdirectory
  the channel's files live in", but the implementation only consumed it for
  `suffix`/`array_file` colocation — on a plain channel it was silently
  ignored. It now points any channel at its directory: another top-level one,
  or a nested relative path (`directory: per_object_gt/pcd` — an annotation
  tool's export tree), resolved from the sequence directory and validated
  against `..`/absolute escapes. No more symlinking nested exports to the top
  level just to load them.

### Added
- **`apairo.yaml` — the human-owned declaration.** Channel metadata used to
  have a single home, `.apairo/channels.yaml`, which mixed two owners: what the
  machine discovers and derives (`kind: raw` scan results, `kind: preprocess`
  provenance) and what only a human can know (a filename `key` regex, a `pcd`
  `fields` contract, an `alias`). That made `init --overwrite` destructive to
  hand-written knowledge, and made the read-time `key` feature — whose promise
  is *zero writes into your data tree* — require a write into that very tree.
  The split is by owner, not by content: `<seq>/apairo.yaml` (visible,
  git-versionable, **never written by apairo**) declares *how to read* a
  directory, while `.apairo/` remains the machine registry of *what exists*.
  A declaration uses the `channels.yaml` version-1 schema minus machine
  provenance (`kind: preprocess`, `sources`, `recipe` are refused — loudly).
  It overlays the registry per channel *and per field*, so declaring a `key`
  does not repeat the loader the registry already knows; a declaration-only
  channel must name its `loader`. `RawDataset(dir, declare=path)` loads a
  declaration from *outside* the tree (precedence: `declare=` >
  `<seq>/apairo.yaml` > `.apairo/channels.yaml`), making fully-featured loading
  of a read-only mount possible; a root propagates `declare=` to every
  sequence. The bootstrap scan respects declarations: a channel whose stems a
  declared `key`/`order` regex explains is not fanned out into spurious
  suffixed sub-channels. `apairo status` validates the in-tree declaration
  (ownership violations, unknown fields, loaders, `key`/`order` specs).
  The in-tree file needs no flag anywhere — its name is a fixed convention,
  auto-discovered like `.apairo/` itself; external files reach the CLI via
  `apairo init/status/check --declare FILE` (respect during the scan,
  validation against the dataset) and the `declare=` parameter on
  `RawDataset.init`. Purely additive: without a declaration nothing changes.
- **`apairo declare` — scaffold a declaration.** The human counterpart of
  `init`: scans a directory and writes a starter `apairo.yaml` (or `-o FILE`,
  `-` for stdout) with every detected channel and its loader, plus commented
  hints — the actual field list read from the first frame's PCD header, and a
  `key:` suggestion with the unit guessed from a trailing digit run in the
  stems (a 19-digit epoch suggests `units: [ns]`). Refuses to overwrite an
  existing declaration; on a root it requires `-o`, since a root-level
  `apairo.yaml` is not auto-discovered.
- **`pcd` — PCL point clouds read in place.** A directory of vendor `.pcd`
  frames is now a channel like any other (`loader: pcd`), for PCD v0.7 `ascii`
  and `binary`. No loader could express this before: `bin` assumes a headerless
  float32 quadruple and would have read the ASCII header as coordinates, and a
  PCD→npy preprocessor would still need a parser while materialising a second
  copy of the vendor's data. No new dependency — numpy alone.
  A PCD header is self-describing, so the field set is a *per-file* property.
  A channel pins it with `fields: [x, y, z, intensity]` in `channels.yaml`: that
  selects those columns in that order, so the channel's width is a declared
  property rather than a per-file accident, and a frame missing one raises
  naming both sets. Without `fields`, every field the file declares is returned
  in header order. The field contract lives in the layout, never in the loader.
  `COUNT > 1` expands to `<name>_<i>` columns; PCL's `_` padding fields are
  dropped but still consume their slot; the result dtype is the smallest type
  holding every selected field exactly (`np.result_type`), so an all-`F4` cloud
  stays float32 while an Ouster `t` (`U4`) promotes to float64 instead of losing
  counts to a float32 mantissa. `DATA binary_compressed` is refused by name
  (it needs an LZF decompressor) rather than mis-parsed into plausible garbage.
  Auto-detection maps a `.pcd` directory to the loader, so `RawDataset.init`
  registers such a channel; a filename `key`/`order` regex works with it.
  Purely additive. Validated against 45 real vendor clouds, bit for bit.

## [0.7.0] - 2026-07-23

### Added
- **Synchronous datasets can carry a per-frame clock; `is_synchronous` is now
  structural.** Synchrony (co-captured frames — `ds[i]` is one sample across all
  channels) and the presence of a timestamp are orthogonal: a synchronous
  dataset may expose a shared per-frame clock in `ds.timestamps` (so
  `sample.timestamp` is that frame's tick), while `is_synchronous` is backed by
  an explicit structural flag rather than `timestamps is None`. The clock's
  origin is a dataset concern, resolved most-specific first: a subclass
  `_clock_provider` callable, a profile-level `clock:` (`{dir, name/units, ext}`
  self-contained, a per-sequence sidecar `{file}`, or `{channel: X}`), or an
  in-band channel `key:`. A profile `clock:` aligns to the selected frames by
  `(sequence, row)`, so the clock source need not be among the loaded keys and
  still lines up under any split; its clock resets per sequence and is validated
  per sequence. Rellis-3D derives its clock from the co-captured camera filenames
  (without loading the camera) and SemanticKITTI from each sequence's `times.txt`.
  Purely additive: a dataset that declares no clock, or whose declared source is
  absent, stays clockless (`timestamps is None`).
- **`array_file` — colocated stacked-`npy` channels.** A directory holding two
  whole stacked arrays (e.g. `gicp_poses/poses.npy` beside `valid_mask.npy`, one
  row per pose) can now expose each as its own `npy` channel: declare
  `array_file: <name>` to name the exact file, and `directory:` to share another
  channel's directory — the whole-array analogue of the per-frame `suffix`
  idiom. Without it, `npy` still loads the sole `.npy` in the directory
  (unchanged). The filename lives in `channels.yaml`, never in the loader;
  `verify_config` checks the file exists and that `array_file` is used only with
  the `npy` loader; `apairo status` resolves the shared directory. Purely
  additive. Auto-detection of such a directory is unchanged (still declare it
  explicitly); no apairo writer yet emits a colocated pair.

### Fixed

An audit (a self-review of the clock/`array_file` changes plus a broad
multi-dimension pass) fixed 35 defects across correctness, crashes, security,
docs and performance.

- **Silent data corruption**
  - Profiled datasets sorted per-frame files lexicographically and used that
    position as the row index into stacked per-sequence files (poses) and sidecar
    clocks (`times.txt`); non-zero-padded names (`0, 1, 10, 2, …`) silently
    misaligned. Discovery now uses a natural (numeric) sort, matching the async
    family — identical for zero-padded names.
  - Stacked loaders (`NPYLoader` / the new `array_file`, `_StackedSequenceLoader`)
    returned views into their persistent cache, so an in-place transform corrupted
    the dataset and two reads aliased; they now return copies, like the per-frame
    loaders.
  - `cache()` dropped the parent's sequence provenance, so `cache().window()` built
    windows across sequence boundaries; `CachedDataset` now snapshots
    `frame_sequence_ids` / `frame_stems` / `frame_channel_ids` / `timestamps`.
  - `SequencePreprocessor` on an asynchronous `RawDataset` root ignored sequence
    boundaries (only `ProfiledDataset` had `_seq_groups`); the root now exposes
    per-sequence groups, so a global preprocessor runs once per sequence, writes
    one output per sequence, and no longer registers a channel whose file exists
    only in the first sequence.
- **Crashes on valid input**
  - `ConcatDataset` misread a synchronous dataset that carries a per-frame clock
    (reported it asynchronous, `IndexError`'d indexing an ndarray clock by channel
    name, and `AttributeError`'d on view children); it now uses the
    `is_synchronous` protocol. `ZipDataset` gained a `timestamps` attribute.
  - A profile `clock:` with no per-frame anchor (`keys=['poses']`) or partial
    per-sequence coverage now stays clockless instead of aborting construction.
  - A `timestamps_from` source whose clock is filename-parsed no longer crashes
    order-dependently — the source's clock is resolved through the same precedence
    (provider / `key` / `timestamps.txt`).
  - `bin` / `zarr` / `npy` channels with a `key` / `order` regex no longer raise a
    bare `TypeError`: `BINLoader` accepts frame-ordered `files=`, and a filename
    key/order on a stacked loader is rejected clearly at `verify_config` time.
  - `synchronize()` no longer collapses to a single frame when a channel has one
    event (a NaN frequency was picked as the reference clock).
  - `IMGLoader` matches `png` / `jpg` / `jpeg` / `bmp` case-insensitively and sorts
    numeric-first with a lexicographic fallback (was case-sensitive `png` / `jpg`
    plus an `int()` sort that crashed on timestamped names).
  - `read_calibration`, `get_end_of_time`, and `BINLoader` / the profiled per-frame
    reshape now fail with a clear entry/channel/file-named error instead of a bare
    `KeyError` / `IndexError` / reshape `ValueError` on a malformed input.
  - `assert`-based invariants in `derived_path` / `_full_anchor_rows` are now
    explicit raises (they survive `python -O`).
- **Security** — a config-supplied path (`directory`, `array_file`, `clock: {file}`,
  a sidecar name) from an untrusted `channels.yaml` / profile is validated: absolute
  paths, drives, root anchors and `..` escapes are rejected under both POSIX and
  Windows rules, so a downloaded dataset cannot read or write outside its own tree.
- **`export()`** — `overwrite=True` now replaces the destination (clears it first)
  instead of silently merging stale sequences into the regenerated manifest, and a
  channel selected by its real name while carrying an alias is no longer dropped.
- **Validation & docs** — `verify_calibration` accepts a null `D` / `R` / `P`;
  `verify_config` no longer flags a self-alias; `_verify_key_order` tolerates a
  non-string `units`. `filter_split()` now supports directory-layer splits (GOOSE),
  and the `filter` / `split` contracts are documented (filter reads the stored
  channel before transforms; `split` re-instantiates, `filter_split` preserves
  transforms). Docs corrected to the numpy (not `torch.Tensor`) sample contract,
  dropping the nonexistent `TartanDataset` / `Torch*Dataset` / `.pt` entries and the
  phantom PyTorch dependency and `apairo[viz]` extra.
- **Performance** — `_full_anchor_rows` is memoized and `frame_sequence_ids` /
  `frame_stems` are cached, avoiding repeated full-tree globs and O(n) rebuilds
  during construction.

## [0.6.2] — 2026-07-21

### Added
- **`key: {units: [...]}` — readable sugar for `scale`.** When every capture
  group of a filename `key` regex is a time field, name the units
  (`s` / `ms` / `us` / `ns`) instead of raw multipliers: `units: [s, ms]`
  compiles to `scale: [1, 0.001]`, self-documenting and steering off the
  default-join footgun for non-zero-padded fractional fields. `units` and
  `scale` are mutually exclusive; unknown units and a length ≠ capture-group
  count are flagged by `verify_config` and at load. Documents the heterogeneous
  `camera_<sec>_<index>` pattern: capture only the key field and let `order` sort
  by the index (an index is not a duration, so it never folds into the key).

## [0.6.1] — 2026-07-21

### Added
- **`run_preprocess(..., reuse=True)` — recipe-addressed idempotency.** Each
  materialized channel now records a `recipe` hash of its producing
  preprocessor's *declared* config (class, declared I/O, scalar constructor
  params -- never code). With `reuse=True`, re-running a preprocessor whose
  output is already on disk under an identical recipe is a no-op, and a *changed*
  scalar parameter regenerates it -- so a branching experiment reuses unchanged
  derived channels and never silently loads output from a different recipe. The
  default is unchanged (an existing output still raises without `overwrite`); the
  new `recipe` sidecar field is additive and provenance-only.

## [0.6.0] — 2026-07-21

### Fixed
- **Loading raw data never requires write access.** Constructing a
  `RawDataset`/`TartanKittiDataset` on a bare tree bootstraps the `.apairo`
  sidecar; on a read-only directory (shared cluster mount, ro container
  volume) that write raised `PermissionError` and the load failed. The
  bootstrapped config now falls back to memory with a warning -- run
  `apairo init` on a writable copy to persist it. The committed test fixtures
  stay bare (`test/assets/**/.apairo/` is ignored) so the smoke tests keep
  exercising the bootstrap path.
- **Datasets with transforms are picklable.** The pipeline steps built by
  `transform(key, fn)` and `transform(preprocessor)` were local closures, so
  any dataset carrying one could not be sent to spawn-based `DataLoader`
  workers (macOS/Windows default). They are now small module-level step
  objects; picklability is locked by a test and by the soak.

### Added
- **Filename-encoded and sidecar keys — an async channel supplies its own
  alignment clock.** A channel in `channels.yaml` can now declare
  `key: {name: <regex>}` to parse its alignment key from each filename's stem
  (one capture group → an integer index, two → `<sec>.<frac>`, or an explicit
  `scale: [...]` unit combine), or `key: {file: <name>}` to read it from a named
  sidecar — generalizing the hardwired `timestamps.txt`. A separate
  `order: {name: <regex>}` sets the enumeration policy (defaulting to the key's
  regex, else the frame-file convention), so filenames carrying a `_` the default
  convention rejects — a Rellis `<epoch>_<ms>` stem — still load. Keys are
  computed in memory at read time; **nothing is ever written** into the source
  tree, so a filename-keyed channel needs no sidecar at all. The parsed key feeds
  `synchronize()` unchanged (nearest/previous/next, tolerance, sparse subsets
  included). Both fields are additive and opt-in — a channel with neither keeps
  today's behavior (`timestamps.txt` / `timestamps_from` / frame position). A
  subclass can override either with `self._key_providers[channel]` /
  `self._order_providers[channel]` callables set before `super().__init__()`.
  Lands the Rellis-3D camera (2847 frames @ 10 Hz plus 1200 sparse image-labels)
  in two lines of `channels.yaml` — ends the "transcode filenames into a
  `timestamps.txt` before apairo can read the channel" workaround. See
  [Bring your own dataset](docs/datasets/bring-your-own-dataset.md).
- **`export()` — materialize a dataset subset to a new self-contained root.**
  `RawDataset(root, keys=[...]).filter_sequences([...]).export(dest)` (and
  `apairo export <src> <dest> --keys ... --sequences ...`) copies a structural
  subset -- whole sequences × whole channels of the asynchronous family -- to a
  fresh root, regenerating the `.apairo` sidecars so the copy is self-contained
  (`apairo status` on it reports exactly the exported channels, unlike an
  `rsync` that leaves them stale). Each channel keeps its own `timestamps.txt`
  and its provenance (`timestamps_from`/`sources`) trimmed to the subset,
  `calibration.yaml` is copied verbatim, third-party sidecars are dropped, and
  `--link` hardlinks data files on the same filesystem (near-free). Re-clocked
  (`synchronize`), cached, windowed or frame-filtered views are rejected -- the
  materializing export stays future work (see `IDEAS.md`). Ends the "rsync a
  subset and get stale sidecars" workaround.
- **Multi-output preprocessors.** A preprocessor can declare
  `output_keys: list[str]` instead of `output_key` (exclusive, validated at
  class definition) and return a `dict` with exactly those keys; one pass
  then materializes N derived channels. `run_preprocess` writes one channel
  per key (same `output_loader`) and registers all of them in `.apairo` with
  shared `timestamps_from`/`sources` provenance, so each stays individually
  selectable. Overwrite protection checks every declared key. The lazy
  preview (`transform(preprocessor)`) publishes every key of the dict;
  `output=` renaming and `keep=False` apply to the whole set (rename is
  rejected, drop covers all keys). Ends the "run the expensive voxelization
  N times or hand-write channels.yaml" workaround.
- **Provenance flows through `ConcatDataset` and `SynchronizedView`.** The
  `frame_info` / `frame_sequence_ids` / `frame_stems` contract, already
  forwarded by `FilteredView`/`ChannelView`/`WindowView`, now covers the two
  remaining views. `ConcatDataset` concatenates its children's ids and stems
  and dispatches `frame_info` to the owning child (ids are forwarded verbatim
  -- two children exposing the same id stay indistinguishable). A
  `SynchronizedView` carries the parent's sequence id when the parent belongs
  to a single sequence; since a root synchronizes per sequence and concats,
  `RawDataset(root).synchronize(...)` now reports sequence identity
  end-to-end. Both keep the availability probe: `AttributeError` when the
  underlying dataset exposes none (or, for a directly-built view, spans
  several sequences). Pure index arithmetic, no data reads.
- **Camera intrinsics in the core calibration.** `calibration.yaml` gains an
  additive `cameras:` section (one entry per physical camera, keyed by its
  frame -- the `CameraInfo` `frame_id`; field names mirror `CameraInfo` so an
  extractor writes them near-verbatim). `ds.calibration.get_intrinsics(cam)`
  returns a `CameraIntrinsics` (`K` 3x3, `distortion`, `model`, size, optional
  `R`/`P`); `register_intrinsics(...)` is the write-side sibling of
  `register_static_transform`, `verify_calibration` validates the section, and
  a root merges per-sequence cameras like it merges extrinsic edges. Same
  split as `get_tf`: the core stores and exposes, applying (projection,
  undistortion) stays in `apairo_transform`. Fixed along the way:
  `register_static_transform` rewrote `calibration.yaml` with only
  `{version, transforms}`, silently dropping any other section.
- **`transform(..., in_place=False)` -- branch instead of mutate.** The
  default stays in place (the statement idiom `ds.transform(...)` keeps
  working); `in_place=False` leaves `self` untouched and returns an
  independent branch -- a lightweight copy sharing loaders and indices but
  owning its pipeline. This closes the `v1 = ds.transform(a); v2 =
  ds.transform(b)` trap where both ended up stacked on the same object.
- **`benchmarks/soak.py` -- intensive-usage soak on synthetic data.** One
  session exercising the whole surface end to end (bootstrap, reload,
  timeline scan, `run_preprocess` persistence, lazy preview, synchronize,
  filter/select/cache/join/window, shuffled epochs, pickle roundtrip), every
  step asserting its contract. Runs in CI at small scale and via `make soak`;
  scale it with `--sequences/--frames/--points`. Complements `bench.py`
  (cost) with a correctness soak. Its first run caught the pickling bug above.
- **PEP 561 `py.typed` marker** -- the type annotations are now visible to
  consumers' type checkers.
- **mypy at zero errors, gated in CI.** The 74-error internal baseline is
  fixed for real (attribute contracts declared on the base class and the
  root mixin, `Literal` for `join(on_collision=)` and precise `FilteredView`
  returns, honest `Path`/`Optional` narrowing in the profiled layout), with
  10 documented `# type: ignore[code]` escapes where the pattern is
  intentionally dynamic (deprecation alias, duck-typed stream loaders,
  property-over-attribute overrides). Along the way `AsyncLayoutDataset.init`
  now returns the written `channels.yaml` path (previously `None`), and two
  malformed-profile cases fail with a clear message instead of an opaque
  `TypeError`.
- **Python 3.13 and 3.14** -- declared in the classifiers and tested in CI,
  alongside new macOS and Windows jobs. Dependency floors are now explicit
  (`numpy>=1.26`, `PyYAML>=6.0`); a dedicated CI job runs the suite against
  the numpy floor.

### Changed
- **CI and lint hardened toward 1.0.** ruff bumped 0.4 -> 0.15 with an
  explicit ruleset (defaults + import sorting `I`, modern syntax `UP`,
  bugbear `B`) and the whole tree reformatted with `ruff format` (now
  enforced with `--check` in CI); coverage is measured with a fail-under of
  85% (currently ~89%). Legacy test helpers writing to a CWD-relative `tmp/`
  (`test/paths.py`) were removed.

## [0.5.0] - 2026-07-06

### Fixed
- **`run_preprocess` on a multi-sequence `RawDataset`/`TartanKittiDataset` root.**
  It crashed in `derived_path` with `AttributeError: _sequence_dir` (a root has
  no single sequence dir). Each frame is now routed to the sub-sequence it
  belongs to via a shared `_locate()` helper on `RootSequenceMixin`, so per-frame
  outputs are written under the right `<sequence>/<key>/` directory, and the
  derived channel is registered in *every* sequence's `channels.yaml` (a single
  root-level registration was unloadable). Reloads at both the sequence and root
  level. Single-sequence and profiled-root datasets are unchanged.
- **`Sample.timestamp` contract corrected.** The docstring claimed
  "synchronous datasets: timestamp is None", but a `synchronize()` result is
  synchronous *and* carries the reference-clock tick (load-bearing:
  `run_preprocess` reads `sample.timestamp` to emit `timestamps.txt`). The
  contract is now stated per *clock*: async event -> its own timestamp;
  synchronous clocked frame (`synchronize()`) -> the reference tick; synchronous
  clockless frame (profiled dataset) -> `None`. No behaviour change.
- **`SynchronizedView.frame_info` documented as composite.** On a synchronised
  frame every channel is backed by a different source event, so `frame_info`
  reports `channel=None` and `row` is the **view index**, not an on-disk row.
  Per-channel provenance lives on `frame_indices`
  (`frame_indices[reference][idx]` is the clock event the tick was resampled
  onto). Behaviour unchanged; the previous fallback docstring implied a
  non-existent single origin.

### Added
- **`ds.transform(preprocessor)` -- lazy preview of a preprocess.** A
  `FramePreprocessor` is now a callable on a `Sample` (same protocol as
  transforms and `Interpolator`), so the same instance runs in both worlds:
  lazily in a pipeline (result published under its `output_key` at access
  time, nothing written -- iterate and visualize before committing) and
  materialized via `run_preprocess` once satisfied. `output=` overrides the
  published key; `keep=False` drops it from the final sample. A
  `SequencePreprocessor` is rejected with a pointer to `run_preprocess`
  (global context cannot run lazily). A missing declared input raises a
  clear `KeyError` instead of failing downstream.
- **`method="next"` matching strategy for `synchronize()`** -- first event with
  `t >= t_ref`, the forward counterpart of `"previous"`. The three built-in
  strategies now name their temporal direction: `"previous"` (past only),
  `"next"` (future only), `"nearest"` (either side, ties favour the earlier
  event).
- **`ds.window(size, stride=1, reduce=, boundary="clip")` -- temporal windowing
  as a lazy view.** Groups each frame with its `size - 1` causal neighbours
  (spaced `stride`), ordered oldest -> newest, and reduces them to one sample via
  the required `reduce` callable (`list[Sample] -> Sample`). Membership is index
  arithmetic computed at construction; windows never cross a sequence boundary
  (`frame_sequence_ids`, with a single-sequence fallback when absent, e.g. after
  `synchronize()`). `boundary="clip"` shrinks windows at sequence starts (one
  output per frame); `"drop"` keeps only full windows. This is the random-access
  counterpart to the stateful `AccumulateFrames` transform -- correct under
  `split`, shuffling and multi-worker `DataLoader`. Exposed as the chainable
  `AbstractDataset.window(...)` and the `WindowView` class.

### Deprecated
- **`Preprocessor.process()` in favour of `__call__`.** Subclasses should
  implement `__call__`; a legacy `process` is aliased to `__call__` with a
  `DeprecationWarning` at class definition, and calling `.process(...)` on a
  new-style instance warns and delegates. The runner now invokes the
  instance directly.

### Changed
- **`synchronize(method="latest")` renamed to `method="previous"`.** The old
  name did not say which direction the match looks in ("latest" relative to
  what?); the new vocabulary follows `pandas.merge_asof`'s
  backward/forward/nearest convention. `"latest"` still works as a deprecated
  alias and emits a `DeprecationWarning`. The semantics are unchanged: last
  event with `t <= t_ref` (zero-order hold).

## [0.4.0] - 2026-06-25

### Added
- **`remove_channel` -- drop a channel declaration** (the inverse of
  `register_channel` / `register_raw_channel`, which had no counterpart). Removes
  a channel from `channels.yaml` so the dataset stops loading it; the on-disk
  files are kept by default (reversible), and `data=True` / `--purge` also deletes
  the channel's directory. Exposed as `apairo.remove_channel(seq, chan)`, the
  class form `Dataset.remove_channel(...)`, and the CLI `apairo channel remove`
  (root-aware). Removing a **raw** (source) channel or deleting data warns and
  asks for confirmation (`--yes` to skip); a still-referenced channel
  (`timestamps_from` / `sources`) lists its now-dangling dependents.
- **Channel aliases honored by `ProfiledDataset`, not just `RawDataset`** -- a
  profiled dataset now resolves a requested key (alias or real name) to its real
  channel for file discovery while exposing loaders and `sample.data` under the
  public alias, mirroring `AsyncLayoutDataset`. Previously `set_alias` was a no-op
  on profiled datasets (a request by alias raised `KeyError`). This lets one
  pipeline unify channel names across heterogeneous datasets.
- **`ds.calibration.get_tf(source, target)`** -- the static-transform tree is now
  *resolved* in the core, not just exposed. `dataset.calibration` returns a
  `Calibration` (a `dict` subclass, fully backward compatible) whose `get_tf`
  walks the `"<parent>_to_<child>"` edges to return the 4x4 mapping a point from
  `source` into `target` (`p_target = T @ p_source`), composing and inverting as
  needed -- identity when the frames match, `KeyError` when no static path
  connects them. Resolution has exactly one canonical form, so it belongs in the
  core; *applying* the matrix to data (points vs poses vs normals) stays in
  `apairo_transform`. The `frames` docs and schema page are updated accordingly.
- **`ds.calibration` on every dataset, not just `RawDataset`** -- the property now
  reads `<root_dir>/.apairo/calibration.yaml` on any dataset with a root, so the
  synchronous profiled datasets (Rellis/Goose/SemanticKITTI) and the async family
  (`TartanKittiDataset`) all resolve their static tree. Each sensor can sit in its
  own frame regardless of how the dataset is loaded; the async family still merges
  per-sequence tables. Datasets without an on-disk root (cached/concat views)
  return an empty `Calibration`.

### Changed
- **`apairo.dataset.kitti` renamed to `apairo.dataset.async_layout`** -- the
  module held only the abstract `AsyncLayoutDataset` primitive (the class was
  renamed long ago; its module never followed) and no real KITTI dataset. Import
  from the new path: `from apairo.dataset.async_layout import AsyncLayoutDataset`.
- **`RawDataset` bootstraps raw data on load** -- pointing it at a sequence or a
  root that has no `.apairo` now infers the channels (loaders from file
  extensions) and writes the sidecar on the spot, instead of raising and asking
  for an explicit `RawDataset.init()`. `init()` still works and is the way to pin
  loaders or a manifest up front; it is just no longer required to read raw data.
- **`TartanKittiDataset` is now a thin `RawDataset` subclass** (247 -> 40 lines).
  TartanDrive was always "a `RawDataset` whose channels are a fixed set", so the
  class now *is* exactly that: it pins the TartanDrive profile (`available_keys`
  plus a profile-pinned `_bootstrap_config`) and inherits all loading, root,
  synchronization and preprocessing behaviour. Public usage
  (`TartanKittiDataset(seq_or_root, keys=[...])`) is unchanged. The previously
  documented lazy mode (`keys=None` -> no loaders, set `ds.keys` later) is gone:
  `keys=None` now loads every present channel, the same as `RawDataset`.

### Removed
- **Deprecated profile field `torch_dtype`** -- it was the old spelling of
  `cast_dtype`, a historical misnomer (it never touched torch, always resolving to
  a NumPy dtype). Every in-repo profile already uses `cast_dtype`; the back-compat
  shim and its warning are gone. Rename any remaining `torch_dtype` to `cast_dtype`.

### Fixed
- **`timestamps_from` is honored on the whole asynchronous family** -- a channel
  declared with `register_channel(..., timestamps_from=...)` (a derived channel
  with no `timestamps.txt` of its own) now loads through `RawDataset` and every
  `AsyncLayoutDataset`, not just `TartanKittiDataset`. The shared loader used to
  ignore the field and consult only a hardcoded replacement map, so such a channel
  raised when loaded generically. Timestamp resolution (own file -> shared
  `timestamps_from` source -> legacy map) now lives once in
  `AsyncLayoutDataset._collect_timestamps`.

## [0.3.0] - 2026-06-24

### Added
- **Brand identity** -- apairo logo and a badge row (PyPI, Python, CI, license,
  docs) on the README and docs home, plus the mkdocs header/favicon. The README
  logo is a PNG referenced by absolute URL so it renders on PyPI.
- **`apairo check`** -- validates the `.apairo` schema (channels, manifest,
  calibration) and reports issues, exiting non-zero on any (CI-friendly). It is
  profile-aware (same reading as `status`) and consumes `verify_config` /
  `verify_manifest` / `verify_calibration`. (`apairo add` stays deferred to
  post-1.0.)
- **`.apairo` schema frozen & documented as `version: 1`** -- a dedicated docs
  page ("The .apairo Schema") specifies `channels.yaml`, `dataset.yaml` and
  `calibration.yaml` as a stable on-disk contract. `dataset.yaml` now carries
  `version: 1` like the other two. `verify_manifest` and `verify_calibration`
  join `verify_config` (all top-level exports); validation is **tolerant** -- an
  unknown field is reported as a warning and otherwise ignored (forward
  compatible) -- and now also checks `kind`, `transform` structure, and the
  4x4 calibration matrices. The manifest and calibration files stay optional.
- **Channel aliases for `RawDataset`** -- a raw channel can carry an `alias` in
  `.apairo/channels.yaml`, the public name it is loaded and exposed under (e.g.
  the on-disk `ouster_points` directory exposed as `lidar`). The directory keeps
  its real name; `keys=[...]`, `sample.data` and `timestamps` use the alias. This
  brings the profile-free loader the canonical-naming ergonomics profiled
  datasets get from their layout. Set it in Python (`apairo.set_alias(seq, chan,
  alias)` or `register_raw_channel(..., alias=...)`) or from the shell
  (`apairo alias <channel> <alias>`, root-aware); `apairo status` surfaces it.
  A clashing alias (one already in use, or shadowing a real directory name) is
  rejected up front -- it would make the dataset unloadable -- with `--force`
  to reassign an alias from its current holder.
- **Profile-aware `apairo status`** -- a directory initialized with
  `init --as <Class>` is now recognized as that dataset: `status` names the class,
  lists its sequences, and resolves canonical channel names (`lidar`) to their
  real nested directories, instead of the profile-unaware generic reading that
  reported spurious "directory not found" / "unknown loader" issues. The dataset
  class is recorded in `.apairo/dataset.yaml` (the root **manifest**) by
  `ProfiledDataset.init`; `status` dispatches on it.
- **`apairo status -s/--sequence <ID>`** -- per-channel detail for one sequence
  addressed by **id** from the dataset root (`status <root> -s 00000`), instead of
  pointing at the nested sequence directory. For profiled datasets this is the
  only way to inspect a sequence with canonical channel names.
- **`ProfiledDataset.inventory(root)`** -- the path-based, tolerant form of
  `describe()`: structural self-description (identity, sequences, channel->layout
  resolution, splits, calibration) without constructing the dataset.
- **`read_manifest` / `write_manifest`** in `apairo.core.config` -- read/write the
  `.apairo/dataset.yaml` root manifest.

### Deprecated
- **`ProfiledDataset(..., sequence_ids=...)` -> `sequences=`** -- the constructor
  argument that restricts loading to a set of sequences is renamed to `sequences`,
  the symmetric counterpart of `split` (both default to "all"). The old
  `sequence_ids=` keyword is still accepted with a `DeprecationWarning`; the 4th
  positional argument is unchanged. The `sequence_ids` *property* (the list of
  available sequence ids) and `frame_sequence_ids` are unaffected.
- **Profile field `torch_dtype` -> `cast_dtype`** -- the YAML modality field that
  drives the post-load `.astype()` cast is renamed to `cast_dtype`, its honest
  name: it has always resolved to a **NumPy** dtype (`apairo` has no torch
  dependency -- deps are numpy + PyYAML). The old `torch_dtype` spelling is still
  accepted with a `DeprecationWarning`; `cast_dtype` wins if both are present.
  Built-in profiles (rellis, goose, semantic_kitti) updated.

### Changed
- **`transform` and `synchronize` fail loud on misuse.** `transform(fn, "key")`
  (arguments reversed) and `transform("key")` (missing function) now raise
  `TypeError` instead of silently doing nothing, and `synchronize(method={a, b})`
  (a `set` instead of `{a: b}`) raises with a clear hint. These were the two ways
  a terse, correct-looking pipeline could quietly do nothing.
- **`ProfiledDataset.describe()`** now returns a richer **structured** dict
  (identity, `sequences`, `splits`, `calibration`, and per-channel
  `loader`/`dir`/`present`) in addition to the existing `raw`/`preprocess` keys;
  the printed human summary is unchanged. Per-frame facts (counts, shapes) stay
  out of `describe` -- they are recoverable from a loaded dataset (`len(ds)`,
  `ds[i].data[key].shape`).
- **`apairo status` / `init` output is now plain ASCII** (no box-drawing rule,
  em-dash header or arrow glyphs), so it pastes cleanly into ASCII-only contexts.
- **Docs** -- the navigation is grouped into sidebar sections, and the
  coordinate-frame page is renamed "Frames & Calibration" (was "Frames &
  Transforms") to stop colliding with the `.transform()` API page "Transforms".

### Removed
- **`MNTDataset`** — removed from core and moved to the downstream
  `apairo_experiments` repo (`core/datasets/mnt`). It is a specific, internal
  dataset; the canonical public loaders shipped in apairo stay
  `SemanticKittiDataset` / `Rellis3DDataset` / `Goose3DDataset` /
  `TartanKittiDataset` / `RawDataset` ("closed core, open collections"). It keeps
  working as a normal apairo consumer (a `SynchronousDataset` subclass). The
  `mnt` optional-dependency group is replaced by a `zarr` extra, since
  `zarr` is a first-class generic loader (used by `RawDataset`), not MNT-specific.
- **`KittiDataset` alias** — removed (it was a transitional alias for
  `AsyncLayoutDataset` introduced in 0.2.0). `AsyncLayoutDataset` is also no
  longer a top-level `apairo` export: it is now an internal base class, reached
  only by subclassing (`from apairo.dataset.kitti import AsyncLayoutDataset`).
  The public asynchronous loaders are `RawDataset` and `TartanKittiDataset`.
- **`npys_img` loader** — removed (schema cleanup toward the frozen `version: 1`).
  It was a no-op alias of `npys` (same `NPYSLoader`, same `.npy` extension); the
  `img` in the name triggered no image decoding. The one user (TartanDrive's
  `depth_left`) now declares `npys`.
- **`has_timestamps` channel field** — removed from the `.apairo` schema. It was
  written but never read (the loader checks the channel directory on disk), and
  carried no information independent of `kind` / sync-vs-async. The
  `has_timestamps` parameter is gone from `register_raw_channel` (top-level and
  `ConfigurableDataset`).

### Toward 1.0

1.0 is the commitment to a stable public API and `.apairo` format. Remaining:

- [x] **Freeze the public API** — `KittiDataset` alias removed and
  `AsyncLayoutDataset` demoted to an internal base class; no pending renames.
- [x] **Freeze & document the `.apairo` schema** (`channels.yaml`,
  `dataset.yaml`, `calibration.yaml`) as a stable `version: 1` contract.
- [x] **Settle the CLI** — `apairo check` shipped; `apairo add` deferred to
  post-1.0 (`status` already surfaces untracked channels, and they register from
  Python or by re-running `init`). `init` / `status` / `alias` / ecosystem
  dispatch locked.
- [x] **Decide Zarr's scope** — **in**, as an optional first-class loader (its
  own `zarr` extra), like `img`/Pillow. It is generic (`RawDataset` reads zarr),
  not tied to any one dataset.
- [ ] **Soak** on real datasets + the ecosystem roundtrip
  (extractor → apairo → transform / preprocess).

## [0.2.0] - 2026-06-16

First feature release.

### Added
- **`RawDataset`** — profile-free, `channels.yaml`-driven loader; single
  sequence or dataset root (auto-detected); loads `apairo-extractor` output.
  `RawDataset.init` is root-aware (writes per-sequence `channels.yaml` + root
  `dataset.yaml`).
- **`AsyncLayoutDataset`** — the abstract asynchronous-layout base of the async
  family; **`RootSequenceMixin`** factors the shared multi-sequence root
  behaviour (flat index, per-sequence `synchronize` + concat).
- **Loaders / formats** — `npy`, `npys`, `bin`, `img`, and **`zarr`**; the
  channel format is orthogonal to the layout. `DatasetLayout` as the on-disk
  single source of truth.
- **Frames & transforms** (descriptive only — no geometry) — per-channel
  `frame`, dynamic-transform channels (`transform: {parent, child}`), and static
  extrinsics in `.apairo/calibration.yaml` (`read_calibration`,
  `register_static_transform`, `RawDataset.calibration`).
- **`apairo` CLI** — `init` (root-aware) and `status` (per-channel table with
  rate / span relative to start / shape / frame / transform, plus `--json`), and
  ecosystem dispatch `apairo <tool>` via the `apairo.cli_plugins` entry-point
  group (e.g. `apairo extractor`, with no dependency on the tool).
- **Datasets** — `SemanticKittiDataset`, `Goose3DDataset`, `Rellis3DDataset`,
  `TartanKittiDataset`, `MNTDataset`, `StreamDataset`.
- **Composition & views** — `ConcatDataset`, `ZipDataset` / `join`, `filter`,
  `select`, `cache`, access-time `transform` (with multi-channel publishers),
  and `split` / `split_sequences` / `filter_sequences`.
- **Synchronization** — `synchronize()` (asynchronous → synchronous), the
  `Interpolator` interface, and external-clock (fixed-rate / distance) resampling.
- **Preprocessing** — `run_preprocess`, `register_channel`, and the `.apairo`
  integrity check (`verify_config`).
- Documentation site (MkDocs), including Async Datasets, Frames & Transforms,
  and Command Line.

### Changed
- Renamed `KittiDataset` → `AsyncLayoutDataset` (no real KITTI dataset used it).
  `KittiDataset` is kept as a backward-compatible alias — no code change needed.
- Extended the `.apairo` schema (still `version: 1`): per-channel `frame` and
  `transform`, plus a `calibration.yaml` for static extrinsics.

### Fixed
- `ConcatDataset`: key intersection and sub-dataset mutation; hardened the view
  chain (`FilteredView`, `ChannelView`) delegation (`frame_sequence_ids`).
- Removed a dead, matplotlib-based test fixture (image I/O standardizes on Pillow).

[Unreleased]: https://github.com/apairo-robotics/apairo/compare/v0.12.0...HEAD
[0.12.0]: https://github.com/apairo-robotics/apairo/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/apairo-robotics/apairo/compare/v0.10.3...v0.11.0
[0.10.3]: https://github.com/apairo-robotics/apairo/compare/v0.10.2...v0.10.3
[0.10.2]: https://github.com/apairo-robotics/apairo/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/apairo-robotics/apairo/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/apairo-robotics/apairo/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/apairo-robotics/apairo/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/apairo-robotics/apairo/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/apairo-robotics/apairo/compare/v0.6.2...v0.7.0
[0.5.0]: https://github.com/apairo-robotics/apairo/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/apairo-robotics/apairo/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/apairo-robotics/apairo/compare/v0.2.1...v0.3.0
[0.2.0]: https://github.com/apairo-robotics/apairo/compare/v0.1.0...v0.2.0
