"""Run the Python snippets of README.md and docs/, so a false one fails CI.

Every ```` ```python ```` block of a page runs, in order, in one namespace, on
copies of the fixtures: the ``/data/...`` paths of the page are rewritten to
them. What a page leaves to the reader (``my_collate``, a user's transform, a
second dataset) is defined in ``PAGES`` below, and so is what a block's prose
promises but running it would not check.

A new block runs by default. When it cannot, list it in ``SKIP`` with the
reason. A block is designated by a piece of its text, which must match exactly
one block of the page, so a stale entry fails too.

torch is not a test dependency: ``DataLoader`` is replaced by a small one that
builds its first batch, and refuses a ``Sample`` without ``collate_fn`` as
torch's does.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "test" / "assets"


def _pages() -> list[str]:
    files = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    return [f.relative_to(ROOT).as_posix() for f in files if _blocks(f)]


def _blocks(path: Path) -> list[tuple[int, str]]:
    """``(line, source)`` of every Python block of a markdown file; a ``.py``
    file is one block."""
    if path.suffix == ".py":
        return [(1, path.read_text(encoding="utf-8"))]
    lines = path.read_text(encoding="utf-8").split("\n")
    found, i = [], 0
    while i < len(lines):
        if re.match(r"\s*```(python|py)\b", lines[i]):
            end = i + 1
            while lines[end].strip() != "```":
                end += 1
            found.append((i + 1, textwrap.dedent("\n".join(lines[i + 1 : end]))))
            i = end
        i += 1
    return found


# ── what cannot run ──────────────────────────────────────────────────────────

SKIP: dict[str, dict[str, str]] = {
    "docs/datasets/adding-a-dataset.md": {
        "class PandaSetDataset(ProfiledDataset)": "a dataset the reader writes",
        "from .dataset import PandaSetDataset": "a line of the package being written",
        "from .pandaset import PandaSetDataset": "a line of the package being written",
        "def pandaset_root(tmp_path)": "the tests of that dataset",
        "check_dataset(MyLabDataset": "the test of the reader's own dataset",
        "PandaSetDataset.run_preprocess": "the same hypothetical dataset",
    },
    "docs/datasets/format-plugins.md": {
        "--8<--": "includes examples/format_plugin, tested on its own",
    },
    "docs/ecosystem/apairo_transform.md": {
        "--8<--": "includes docs_hooks/bev.py, run by the docs build",
    },
    "docs/quickstart.md": {
        "class Sample:": "the shape of Sample, not code to run",
    },
}

# Blocks needing a package the test environment may not have. CI does not
# install the satellites, so these run only where they are installed.
NEEDS: dict[str, dict[str, str]] = {
    "docs/inference.md": {
        "from apairo_transform import RangeFilter": "apairo_transform",
        "other = RawDataset(other_root": "apairo_transform",
        'deployed.save("trav_chain.json")\n\nfrom': "apairo_transform",
    },
    "docs/synchronization.md": {
        "LinearInterp, Se3Interp": "apairo_transform",
        "Se3Interp()},": "apairo_transform",
    },
    "docs/frames.md": {"TransformPoints(T)": "apairo_transform"},
    "docs/preprocessing.md": {
        "TraversabilityFromTrajectory(lidar_key": "apairo_preprocess",
    },
    "docs/datasets/hdf5.md": {
        "frames[100]": "apairo_transform",
        "frames[200]": "apairo_transform",
    },
}

# ── fixtures, built in the page's working directory ──────────────────────────


def _copy(asset: str, dest) -> Path:
    shutil.copytree(
        ASSETS / asset,
        dest,
        ignore=shutil.ignore_patterns(".apairo"),
        dirs_exist_ok=True,
    )
    return Path(dest).resolve()


def _channel(seq: Path, name: str, times, frames=None, stacked=None, ext="npy"):
    """A channel directory: one file per frame, or one stacked array."""
    d = seq / name
    d.mkdir(parents=True, exist_ok=True)
    np.savetxt(d / "timestamps.txt", times)
    if stacked is not None:
        np.save(d / f"{name}.npy", stacked)
    for i, frame in enumerate(frames or []):
        if ext == "png":
            from PIL import Image

            Image.fromarray(frame).save(d / f"{i:06d}.png")
        else:
            np.save(d / f"{i:06d}.{ext}", frame)


def _tartan(seq) -> Path:
    """mini_tartan plus the channels the pages name."""
    seq = _copy("mini_tartan/figure_8", seq)
    t = np.loadtxt(seq / "velodyne_0" / "timestamps.txt")
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    _channel(seq, "image_left", t, [image] * len(t), ext="png")
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    _channel(seq, "gicp_poses", t, stacked=poses)
    odom = np.zeros((len(t), 13))
    odom[:, 0] = np.arange(len(t))  # moving along x
    _channel(seq, "gps_odom", t, stacked=odom)
    return seq


def _rellis(root) -> Path:
    """mini_rellis, five sequences, with a traversability channel."""
    from apairo import FramePreprocessor, Rellis3DDataset

    root = _copy("mini_rellis", root)
    listing = root / "pt_train.lst"
    lines = listing.read_text().splitlines()
    base = root / "Rellis-3D"
    for k in (2, 3, 4):
        shutil.copytree(base / "00000", base / f"{k:05d}")
        lines += [
            line.replace("00000/", f"{k:05d}/")
            for line in lines
            if line.startswith("00000/")
        ]
    listing.write_text("\n".join(lines) + "\n")

    class Half(FramePreprocessor):
        output_key = "trav_gt"
        output_loader = "npys"
        input_keys = ["labels"]
        sources = ["labels"]

        def __call__(self, sample):
            return (np.arange(len(sample.data["labels"])) % 2).astype(np.uint8)

    Rellis3DDataset(root, keys=["labels"]).run_preprocess(Half())
    return root


def _kitti(root) -> Path:
    root = _copy("mini_semantic_kitti", root)
    for seq in ("01", "02"):
        shutil.copytree(root / "sequences" / "00", root / "sequences" / seq)
    return root


def _with_trav(cls, root, key: str) -> None:
    from apairo import FramePreprocessor

    class Trav(FramePreprocessor):
        output_key = key
        output_loader = "npys"
        input_keys = ["labels"]
        sources = ["labels"]

        def __call__(self, sample):
            return (sample.data["labels"] < 10).astype(np.uint8)

    cls(root, keys=["labels"]).run_preprocess(Trav())


def _sequences(root, *names) -> Path:
    """A RawDataset root: lidar, imu, pose and trav_gt in each sequence."""
    for name in names:
        seq = Path(root) / name
        t = np.arange(8) * 0.1
        cloud = np.random.default_rng(0).random((64, 4)).astype(np.float32)
        _channel(seq, "lidar", t, [cloud] * 8)
        _channel(seq, "imu", t, stacked=np.zeros((8, 6)))
        _channel(seq, "pose", t, stacked=np.tile(np.eye(4), (8, 1, 1)))
        _channel(seq, "trav_gt", t, [np.ones(64, dtype=np.uint8)] * 8)
    return Path(root).resolve()


class _NoOp:
    """Stands for a transform of the reader's (``Normalize()``, ...)."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, value):
        return value


def _identity(value):
    return value


def _height(points):
    return points[:, 2]


# ── what each page takes for granted ─────────────────────────────────────────
# "given": imports the page assumes (its snippets start from "import apairo"
# only, so a missing import shows); "paths": literals of the page, rewritten to fixtures; "shorter": indices a
# mini recording is too short for; "setup": run first;
# "before" / "after": run around one block, named by a piece of its text.

_STUBS = """
Normalize = Voxelize = _NoOp
augment_v1 = augment_v2 = drop_robot_points = _identity
expensive_ground_prior = _height
my_collate = list
RangeFilter = _NoOp
"""

PAGES: dict[str, dict] = {
    "README.md": {
        "paths": {"/data/semantic_kitti": "kitti", "/data/goose": "goose"},
        "setup": _STUBS
        + """
_kitti("kitti"); _copy("mini_goose", "goose")
root = _copy("mini_rellis", "rellis")
seq_dir = Path("raw/s0").resolve()
_channel(seq_dir, "camera", [0.0, 1.0], [np.zeros(2)] * 2)
_channel(seq_dir, "labels", [0.0, 1.0], [np.zeros(2)] * 2)
Path("cache").mkdir()
np.save("cache/valid_indices.npy", np.arange(4))
""",
        "before": {
            "# Per-channel": "ds = Rellis3DDataset(root, keys=['lidar', 'labels'])",
            "# Compute and save": "ds = Rellis3DDataset(root, keys=['lidar', 'trav_gt'])",
            "apairo.TartanKittiDataset(seq_dir": "seq_dir = _tartan('tartan')",
            "# ConcatDataset": """
ds_session1 = ds_session2 = apairo.Rellis3DDataset(root, keys=["lidar"])
ds_base = ds_session1
ds_prior = ds_base.transform("lidar", _height, output="gp", in_place=False).select(["gp"])
""",
            "train.inference(": """
# saving a chain needs its steps in an importable module, not in the script
Path("my_robot.py").write_text("def height(points):\\n    return points[:, 2]\\n")
sys.path.insert(0, os.getcwd())
from my_robot import height
train = apairo.Rellis3DDataset(root, keys=["lidar"]).transform(
    "lidar", height, output="trav_pred", in_place=False)
other_recording = apairo.Rellis3DDataset(root, keys=["lidar"])
""",
        },
        "after": {
            "# 4. Drop into DataLoader": """
s = ds_train[0]
assert len({len(s.data[k]) for k in ("lidar", "trav_gt", "ground_prior")}) == 1
""",
        },
    },
    "docs/api/reference.md": {
        "paths": {"/data/output": "output"},
        "setup": "Path('output').mkdir(); my_array = np.zeros(3, dtype=np.float32)",
    },
    "docs/async-datasets.md": {
        "given": "import numpy as np",
        "paths": {
            "/data/tartan/2024-01-01_forest": "tartan/2024-01-01_forest",
            "/data/tartan": "tartan",
            "/data/my_dataset": "my_dataset",
            "/data/barakuda": "barakuda",
            "/data/my_recording": "recording",
            "/path/to/my_profile.yaml": "my_profile.yaml",
        },
        "setup": """
_tartan("tartan/2024-01-01_forest")
_sequences("my_dataset", "seq_a", "seq_b")
for name in ("ouster_points", "dlio_odom_node_odom"):
    _channel(Path("barakuda/seq_a"), name, [0.0, 1.0], [np.zeros(3)] * 2)
apairo.RawDataset.init("barakuda/seq_a")  # an extractor's output has one
_sequences("recording", ".")
Path("eval").mkdir()
Path("eval/my_dataset.yaml").write_text("version: 1\\nchannels: {}\\n")
Path("my_profile.yaml").write_text("lidar: npys\\nimu: npy\\n")
__file__ = str(Path("my_dataset.py").resolve())
i = 0
ds = apairo.TartanKittiDataset("tartan/2024-01-01_forest", keys=["velodyne_0"])
""",
        "before": {
            "RawDataset.init(": "shutil.rmtree('my_dataset/seq_a/.apairo')",
            "keep = {(s, t)": """
_channel(Path("cam/s"), "camera", [0.0, 1.0], [np.zeros(3)] * 2)
ds = apairo.RawDataset("cam")
eval_set = set(zip(ds.frame_sequence_ids, ds.frame_stems))
""",
            'key="my_channel"': """
shutil.copytree("tartan/2024-01-01_forest/velodyne_0",
                "tartan/2024-01-01_forest/my_channel")
""",
            "streams = StreamDataset(": """
img_timestamps = lidar_timestamps = odom_timestamps = np.arange(5.0)
img_msgs = lidar_msgs = odom_msgs = list("abcde")
clock = np.arange(1.0, 4.0)
""",
        },
        "after": {
            "class MyDataset(": """
mine = _sequences("mine", ".")
assert len(MyDataset(mine)) == 8
assert MyDataset(mine, keys=["lidar"]).keys == ["lidar"]
""",
        },
    },
    "docs/cli.md": {
        "paths": {"/data/barakuda": "barakuda"},
        "setup": """
import apairo
for name, alias in (("ouster_points", "lidar"), ("odom", "pose")):
    _channel(Path("barakuda"), name, [0.0, 1.0], [np.zeros(3)] * 2)
apairo.RawDataset.init("barakuda")
apairo.set_alias("barakuda", "ouster_points", "lidar")
apairo.set_alias("barakuda", "odom", "pose")
""",
    },
    "docs/combining.md": {
        "paths": {
            "/data/kitti_drive1": "kitti",
            "/data/kitti_drive2": "kitti",
            "/data/kitti/drive_": "drives/drive_",
            "/data/GOOSE_3D": "goose",
            "/data/tartan/seq": "tartan",
            "/data/kitti": "kitti",
        },
        "setup": _STUBS
        + """
import apairo
from apairo import Rellis3DDataset, ZipDataset
root = _rellis("rellis")
_kitti("kitti"); _copy("mini_goose", "goose"); _tartan("tartan")
for i in range(10):
    _kitti(f"drives/drive_{i:02d}")
""",
        "before": {
            "ZipDataset(ds_a, ds_b)": """
ds_a = Rellis3DDataset(root, keys=["lidar"])
ds_b = Rellis3DDataset(root, keys=["labels"])
""",
            "ZipDataset(ds_base, ds_prior, ds_extra)": """
ds_extra = Rellis3DDataset(root, keys=["labels"])
""",
            "ds1.concat(ds2, ds3)": "ds3 = ds2",
        },
    },
    "docs/concepts.md": {
        "paths": {"/data/goose": "goose"},
        "setup": """
from apairo import Goose3DDataset as _Goose
from apairo.core.profiled_dataset import ProfiledDataset
_copy("mini_goose", "goose")
_with_trav(_Goose, "goose", "trav_label")
seq = _sequences("raw", "s0") / "s0"
""",
        "before": {"ds = Goose3DDataset(": "Goose3DDataset = _Goose"},
    },
    "docs/datasets/apairo-schema.md": {
        "setup": """
import apairo
root = _sequences("barakuda", "s0")
Path("eval").mkdir()
Path("eval/barakuda.yaml").write_text("version: 1\\nchannels: {}\\n")
""",
    },
    "docs/datasets/bring-your-own-dataset.md": {
        "given": "import numpy as np",
        "setup": """
import apairo
from apairo import RawDataset
root = Path("mine").resolve()
_channel(root, "camera", [0.0, 1.0, 2.0], [np.zeros(3)] * 3)
_channel(root, "seg", [1.0, 2.0], [np.zeros(3)] * 2)
Path("eval").mkdir()
Path("eval/my_dataset.yaml").write_text("version: 1\\nchannels: {}\\n")
rellis_seq = _copy("mini_rellis/Rellis-3D/00000", "rellis_seq")
labels = rellis_seq / "pylon_camera_node_label_id"
labels.mkdir()
from PIL import Image
for image in (rellis_seq / "pylon_camera_node").iterdir():
    Image.new("RGB", (4, 4)).save(image)  # the fixture's images are empty stubs
for image in sorted((rellis_seq / "pylon_camera_node").iterdir())[::2]:
    shutil.copy(image, labels / image.name)
(rellis_seq / "apairo.yaml").write_text(
    "version: 1\\nchannels:\\n"
    "  pylon_camera_node: {loader: img, key: {name: 'frame\\\\d+-(\\\\d+)_(\\\\d+)'}}\\n"
    "  pylon_camera_node_label_id: {loader: img, key: {name: 'frame\\\\d+-(\\\\d+)_(\\\\d+)'}}\\n"
)
def parse_epoch(name):
    return float(name.split(".")[0])
def exotic_listing(directory):
    return [p.name for p in Path(directory).glob("*.npy")]
""",
        "after": {
            "class MyDataset(RawDataset)": """
assert len(MyDataset(root, keys=["camera"])) == 3
""",
        },
    },
    "docs/datasets/euroc.md": {
        "setup": "_copy('mini_euroc/V1_01_easy', 'V1_01_easy')",
    },
    "docs/datasets/format-plugins.md": {
        "setup": """
sys.path.insert(0, str(ROOT / "examples" / "format_plugin"))
from apairo.core.formats import Format
from apairo.core.abstract_loader import AbstractLoader
class JsonlLoader(AbstractLoader):
    pass
""",
        "after": {
            "def test_xyz_follows_the_contract": """
Path("xyz").mkdir()
test_xyz_follows_the_contract(Path("xyz"))
""",
        },
    },
    "docs/datasets/hdf5.md": {
        "setup": "_copy('mini_reassemble', 'demos/2025-01-11-14-43-37')",
        "shorter": {"frames[100]": "frames[10]", "frames[200]": "frames[11]"},
    },
    "docs/datasets/index.md": {
        "paths": {
            "/data/semantic_kitti": "kitti",
            "/data/goose": "goose",
            "/data/rellis": "rellis",
        },
        "setup": """
_kitti("kitti"); _copy("mini_goose", "goose"); _copy("mini_rellis", "rellis")
""",
    },
    "docs/datasets/kuka-ft-imu.md": {
        "setup": "_copy('mini_kuka_ft_imu', 'kuka_logs')",
    },
    "docs/datasets/tum-rgbd.md": {
        "setup": "_copy('mini_tum/rgbd_dataset_freiburg1_xyz', 'rgbd_dataset_freiburg1_xyz')",
    },
    "docs/examples/cross_dataset_concat.md": {
        "paths": {
            "/data/RELLIS": "rellis",
            "/data/GOOSE_3D/train": "goose",
            "/data/semantic_kitti": "kitti",
        },
        "setup": """
from apairo import Goose3DDataset, SemanticKittiDataset
_rellis("rellis"); _copy("mini_goose", "goose"); _kitti("kitti")
_with_trav(SemanticKittiDataset, "kitti", "trav_gt")
_with_trav(Goose3DDataset, "goose", "trav_label")
""",
        "after": {
            "ds_train = ds_rellis.repeat(3)": """
assert ds_train.keys == ["lidar", "trav_gt"], ds_train.keys
assert sorted(ds_train[len(ds_train) - 1].data) == ["lidar", "trav_gt"]
assert sorted(ds_train[3 * len(ds_rellis)].data) == ["lidar", "trav_gt"]
""",
        },
    },
    "docs/examples/join_cached_prior.md": {
        "paths": {"/data/RELLIS": "rellis"},
        "setup": "_rellis('rellis')",
        "after": {
            "ds_train = ds_live.join(ds_cached)": """
for i in range(3):
    s = ds_train[i]
    n = {k: len(s.data[k]) for k in ("lidar", "trav_gt", "ground_prior")}
    assert len(set(n.values())) == 1, n
assert len(s.data["lidar"]) < len(ds_cached[i].data["ground_prior"])  # dropout
""",
        },
    },
    "docs/examples/sequence_kfold.md": {
        "paths": {"/data/RELLIS": "rellis"},
        "setup": "_rellis('rellis'); Path('kfold_indices').mkdir(); collate = list",
        "after": {"for fold_idx, val_order": "assert fold_idx == k - 1"},
    },
    "docs/filter.md": {
        "given": "import numpy as np",
        "setup": _STUBS
        + """
from torch.utils.data import DataLoader
from apairo import Rellis3DDataset
root = _rellis("rellis")
ds = Rellis3DDataset(root, keys=["lidar", "trav_gt"])
fn = lambda sample: True
key = "trav_gt"
indices = [0, 1]
scores = np.linspace(0, 1, len(ds))
Path("cache").mkdir()
np.save("cache/valid_indices.npy", np.arange(4))
folds = [(["00000"], ["00001"])]
""",
        # the signature block and the per-key one pass a whole Sample / a value
        "before": {
            "ds.filter(key, fn)": "fn = lambda value: True",
        },
        "after": {
            "train = DataLoader(view": "assert len(view) > 0",
        },
    },
    "docs/frames.md": {
        "setup": """
import apairo
from apairo.core.config import register_static_transform
seq = _sequences("raw", "s0") / "s0"
register_static_transform(seq, "base_link", "lidar", np.eye(4))
ds = apairo.RawDataset(seq, keys=["lidar"])
K, D = np.eye(3), np.zeros(5)
""",
        "before": {"register_intrinsics(seq": "ds = apairo.RawDataset(seq)"},
    },
    "docs/index.md": {
        "paths": {
            "/data/semantic_kitti": "kitti",
            "/data/tartan/2024-01-01_forest": "tartan",
        },
        "setup": "_kitti('kitti'); _tartan('tartan')",
    },
    "docs/inference.md": {
        "setup": """
from apairo import RawDataset
root = _sequences("train_root", "s0", "s1")
other_root = _sequences("other_root", "s0")
val_ids = ["s1"]
Path("my_robot.py").write_text(
    "class TravModel:\\n"
    "    input_keys = ['vox']\\n"
    "    output_keys = ['trav_pred']\\n"
    "    def __init__(self, ckpt): self.ckpt = ckpt\\n"
    "    def get_config(self): return {'ckpt': self.ckpt}\\n"
    "    def __call__(self, sample):\\n"
    "        sample.data['trav_pred'] = sample.data['vox'][:, 0]\\n"
    "        return sample\\n"
)
sys.path.insert(0, os.getcwd())
from my_robot import TravModel
ckpt = "model.pt"
load = lambda ckpt: None
""",
        "before": {
            "load_chain(": "source = RawDataset(other_root, keys=['lidar', 'pose'])"
        },
    },
    "docs/installation.md": {},
    "docs/preprocessing.md": {
        "paths": {"/data/goose": "goose", "/data/tartan/seq_001": "tartan"},
        "shorter": {"preview[42]": "preview[4]"},
        "setup": """
import apairo
from apairo import (FramePreprocessor, Goose3DDataset, RawDataset,
                    SequencePreprocessor, TartanKittiDataset)
_copy("mini_goose", "goose"); _tartan("tartan")
seq = _sequences("raw", "s0") / "s0"
shutil.copytree(seq / "lidar", seq / "velodyne_0")
register_icp = lambda points: np.eye(4)
voxelize = lambda clouds: (clouds, clouds)

def _stage(name, sources):
    class Stage(FramePreprocessor):
        output_key, output_loader = name, "npys"
        input_keys = sources

        def __init__(self, **kwargs):
            self.sources = sources

        def __call__(self, sample):
            return sample.data[sources[0]][:, :3]
    return Stage

VoxelisePointCloud = _stage("voxelised", ["velodyne_0"])
GroundSegmentationRANSAC = _stage("ground_ransac", ["voxelised"])
GroundHeightFromLabels = _stage("ground_height", ["voxelised", "ground_ransac"])
labels = np.zeros(3, dtype=np.uint8)
mask = np.zeros((4, 4), dtype=np.uint8)
t = 0.0
""",
        "before": {
            "class GICPPoses": "shutil.rmtree('tartan/gicp_poses')",
            "TraversabilityFromTrajectory(lidar_key": "_tartan('tartan')",
            "ds.run_preprocess(prep, sync=view)": """
_tartan("tartan"); raw_seq, seq = seq, "tartan"
prep = _stage("near", ["velodyne_0", "image_left"])()
""",
            # the preview comes before anything was written
            "preview = ds.transform(p": """
shutil.rmtree("goose"); _copy("mini_goose", "goose")
""",
            'preprocessor, "goose", overwrite=True': "preprocessor = TraversabilityLabel()",
            'ChannelWriter(seq_dir, "ground_truth"': """
seq_dir = seq
shutil.copytree(seq / "lidar", seq / "ouster_points")
""",
            'ChannelWriter(seq_dir, "road_mask"': """
_channel(seq_dir, "camera", [0.0], [mask], ext="png")
""",
        },
        "after": {"ds.run_preprocess(prep, sync=view)": "seq = raw_seq"},
    },
    "docs/quickstart.md": {
        "paths": {
            "/data/semantic_kitti": "kitti",
            "/data/goose": "goose",
            "/data/rellis": "rellis",
            "/data/tartan/2024-01-01_forest": "tartan",
        },
        "setup": """
import apairo
_kitti("kitti"); _copy("mini_goose", "goose"); _copy("mini_rellis", "rellis")
_tartan("tartan")
process = lambda points: None
""",
        "before": {
            'sample["lidar"]       #': """
sample = apairo.SemanticKittiDataset("kitti", keys=["lidar", "labels"])[0]
""",
            "for sample in ds:": "ds = apairo.SemanticKittiDataset('kitti', keys=['lidar'])",
        },
    },
    "docs/synchronization.md": {
        "shorter": {'"image_left", 42)': '"image_left", 4)'},
        "setup": _STUBS
        + """
from apairo import RawDataset, TartanKittiDataset
seq = seq_dir = _tartan("tartan")
TartanKittiDataset(seq)  # writes the registry the next line adds to
TartanKittiDataset.register_channel(seq, key="gicp_poses", loader="npy")
""",
        "before": {
            'method={"lidar": "nearest"': """
_channel(Path("rig"), "camera", [0.0, 1.0], [np.zeros(3)] * 2)
_channel(Path("rig"), "lidar", [0.0, 1.0], [np.zeros(3)] * 2)
_channel(Path("rig"), "poses", [0.0, 1.0], stacked=np.tile(np.eye(4), (2, 1, 1)))
ds = RawDataset("rig")
""",
            "latest_within_100ms(ts": "ds = TartanKittiDataset(seq_dir, keys=['velodyne_0', 'cmd'])",
            'ds_sync.load("image_left"': """
ds = TartanKittiDataset(seq_dir, keys=["velodyne_0", "image_left"])
ds_sync = ds.synchronize(reference="velodyne_0")
""",
        },
    },
    "docs/transform.md": {
        "setup": _STUBS
        + """
from apairo import FramePreprocessor, Rellis3DDataset
root = _copy("mini_rellis", "rellis")
base = Rellis3DDataset(root, keys=["lidar", "labels"])
ds = base.select(["lidar", "labels"])
RangeFilter = _NoOp
key, fn = "lidar", _identity
raw_points = np.zeros((4, 4))
compute_mask_fn = lambda points: points[:, 0] > -np.inf
def apply_mask(sample, name):
    mask = sample.data[name]
    for k in ("lidar", "labels"):
        sample.data[k] = sample.data[k][mask]
    return sample

class _Half(FramePreprocessor):
    output_key, output_loader = "half", "npys"
    input_keys = sources = ["labels"]

    def __call__(self, sample):
        return sample.data["labels"] // 2

preprocessor = _Half()
""",
        "before": {
            "def range_filter(sample)": "ds = base.select(['lidar', 'labels'])",
            "# step 1": "ds = base.select(['lidar', 'labels'])",
            'output="lidar_f")': "ds = base.select(['lidar', 'labels'])",
        },
    },
    "docs/views.md": {
        "setup": _STUBS
        + """
from apairo import Rellis3DDataset
root = _rellis("rellis")
HasMinPositives = lambda n: (lambda labels: True)
min_pos = voxel_size = 1
SparseAugment = _NoOp
""",
        "before": {
            "ds_train_base = (": "ds = Rellis3DDataset(root, keys=['lidar', 'trav_gt'])",
        },
    },
}


# The scripts those two example pages are the prose of: same fixtures, same
# promises (test_examples.py only checks that they exit).
_CONCAT = PAGES["docs/examples/cross_dataset_concat.md"]
PAGES["examples/cross_dataset_concat.py"] = {
    "paths": {**_CONCAT["paths"], "/data/goose/GOOSE_3D/train": "goose"},
    "setup": _CONCAT["setup"],
    "shorter": {'"03", "04", "05", "06", "07", "09", "10"': '"08"'},
    "after": {
        "ds_train = ds_rellis": _CONCAT["after"]["ds_train = ds_rellis.repeat(3)"]
    },
}
PAGES["examples/join_cached_prior.py"] = {
    "setup": "os.environ['APAIRO_RELLIS_ROOT'] = str(_rellis('rellis'))",
    "after": {
        "ds_train = ds_live": """
n = {k: len(v) for k, v in ds_train[0].data.items()}
assert len(set(n.values())) == 1, n
"""
    },
}


# ── the runner: one process per page ─────────────────────────────────────────


def _fake_torch() -> None:
    class DataLoader:
        def __init__(self, dataset, batch_size=1, collate_fn=None, **_):
            self.dataset, self.size = dataset, batch_size
            self.collate = collate_fn or self._default
            next(iter(self))  # a loader that cannot make a batch is false

        @staticmethod
        def _default(batch):
            if not isinstance(batch[0], (Mapping, np.ndarray, int, float)):
                raise TypeError(f"default collate: cannot batch {type(batch[0])}")
            return batch

        def __iter__(self):
            if isinstance(self.dataset, IterableDataset):
                items = iter(self.dataset)
            else:
                items = (self.dataset[i] for i in range(len(self.dataset)))
            batch = [item for _, item in zip(range(self.size), items, strict=False)]
            yield self.collate(batch)

    class IterableDataset:
        pass

    torch = ModuleType("torch")
    utils = ModuleType("torch.utils")
    data = ModuleType("torch.utils.data")
    data.DataLoader, data.IterableDataset = DataLoader, IterableDataset
    torch.from_numpy = lambda array: array
    torch.utils, utils.data = utils, data
    sys.modules.update({"torch": torch, "torch.utils": utils, "torch.utils.data": data})


def _one(blocks, marker: str, page: str) -> int:
    hits = [i for i, (_, src) in enumerate(blocks) if marker in src]
    assert len(hits) == 1, f"{page}: {marker!r} matches {len(hits)} blocks, not one"
    return hits[0]


def _run_page(page: str) -> None:
    _fake_torch()
    config = PAGES.get(page, {})
    blocks = _blocks(ROOT / page)
    paths = config.get("paths", {})

    def rewrite(source: str) -> str:
        for old in sorted(paths, key=len, reverse=True):
            source = source.replace(f'"{old}', f'"{paths[old]}')
        for old, new in config.get("shorter", {}).items():
            source = source.replace(old, new)
        return source

    blocks = [(line, rewrite(src)) for line, src in blocks]

    def at(table: dict) -> dict:
        found = {_one(blocks, rewrite(m), page): v for m, v in table.items()}
        assert len(found) == len(table), f"{page}: two entries name the same block"
        return found

    skip = at(SKIP.get(page, {}))
    needs = at(NEEDS.get(page, {}))
    before, after = at(config.get("before", {})), at(config.get("after", {}))

    ns: dict = {"__name__": "snippets"}

    def run(source: str, where: str) -> None:
        """A block of the page: it sees only what the page has made."""
        exec(compile(source, where, "exec"), ns)

    def lend(source: str, where: str) -> None:
        """Code of this file (setup, before, after): it may use this module's
        names, and the page gets what it binds, not the module's imports."""
        own = globals()
        scope = {**own, **ns}
        exec(compile(source, where, "exec"), scope)
        ns.update({k: v for k, v in scope.items() if k not in own or v is not own[k]})

    run("import apairo\n" + config.get("given", ""), f"{page} given")
    lend(config.get("setup", ""), f"{page} setup")
    for i, (line, source) in enumerate(blocks):
        if i in skip or (i in needs and importlib.util.find_spec(needs[i]) is None):
            continue
        lend(before.get(i, ""), f"{page}:{line} before")
        run(source, f"{page}:{line}")
        lend(after.get(i, ""), f"{page}:{line} after")


SCRIPTS = [page for page in PAGES if page.endswith(".py")]


@pytest.mark.parametrize("page", _pages() + SCRIPTS)
def test_the_snippets_of_a_page_run(page: str, tmp_path: Path) -> None:
    for module in ("h5py", "av", "PIL", "zarr"):
        pytest.importorskip(module)
    env = {**os.environ, "PYTHONUTF8": "1"}
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), page],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]


def test_the_lists_name_existing_pages() -> None:
    assert not (set(PAGES) | set(SKIP) | set(NEEDS)) - set(_pages() + SCRIPTS)


if __name__ == "__main__":
    _run_page(sys.argv[1])
