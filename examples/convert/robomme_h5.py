"""Convert RoboMME's HDF5 training files to a BRCD dataset.

    python examples/convert/robomme_h5.py H5_DIR OUT --workers 8

H5_DIR holds the unpacked `record_dataset_<Env>.h5` files of https://huggingface.co/datasets/Yinpei/robomme_data_h5
(its card says how to unpack them; a file is about 20 GB). OUT is a new directory, read afterwards with
`RobotDataset.open(OUT)`.

The files already have steps, so there is no clock to choose. What makes them a format to convert, not to train
from, is the layout: one HDF5 group per step (`episode_<N>/timestep_<K>/{obs,action,info}/<field>`), every array
uncompressed. This script walks the steps for their fields and turns each field into a stream under its own path:

- arrays and scalars become step streams with the file's dtype and shape (`obs/*_rgb` images, `action/*` actions, the
  rest of `obs/*` states, anything else a source field);
- text written at every step (the subgoals, `action/choice_action`) becomes records, one per run of equal values;
- `setup/` becomes the episode's row in the episode table; its `task_goal` also an `annotation.tasks` record.

Nothing is dropped unnoticed: a step whose fields or shapes differ from the first step's is an error, and the 16-bit
depth images, left out unless `--depth` is given (they are stored uncompressed, 131 KB a step for each camera), are
named in the receipt. The file states no step rate, so none is claimed.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from epishelf import DataError, Episode, Record, RecordStream, RobotDataset, Stream, StreamSpec

_RUNS = "one record per run of equal values of a field written at every step"


def _fields(group):
    """{path: dataset} of every dataset below a group."""
    found = {}
    group.visititems(lambda key, value: found.update({key: value}) if isinstance(value, h5py.Dataset) else None)
    return found


def _number(name):
    return int(name.rsplit("_", 1)[1])


def _env(path):
    return path.stem.removeprefix("record_dataset_")


def _plain(value):
    """An HDF5 value as JSON-compatible Python: bytes decoded, arrays as lists."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


class RoboMME:
    """The episodes of every `record_dataset_<Env>.h5` in a directory, as `<Env>/episode_<N>`."""

    def __init__(self, directory, depth=False, episodes=None):
        self.depth, self.episodes, self._files, self._last = depth, [], {}, (None, None)
        for path in sorted(Path(directory).glob("record_dataset_*.h5")):
            with h5py.File(path) as f:
                self.episodes += [(path, name) for name in sorted(f, key=_number)]
        if not self.episodes:
            raise DataError(f"{directory}: no record_dataset_<Env>.h5 files")
        if episodes is not None:
            known = {f"{_env(path)}/{name}": (path, name) for path, name in self.episodes}
            if missing := [e for e in episodes if e not in known]:
                raise DataError(f"{directory}: no episode {missing[0]}")
            self.episodes = [known[e] for e in episodes]

    def __len__(self):
        return len(self.episodes)

    def __getstate__(self):  # an open file stays with the process that opened it
        return {**self.__dict__, "_files": {}, "_last": (None, None)}

    def _group(self, index):
        path, name = self.episodes[index]
        if path not in self._files:
            self._files[path] = h5py.File(path)
        return _env(path), name, self._files[path][name]

    def depth_fields(self):
        """The depth images' paths, from the first step of each file's first episode."""
        firsts = {path: name for path, name in reversed(self.episodes)}
        groups = [self._group(self.episodes.index(item))[2] for item in firsts.items()]
        return sorted({key for group in groups for key in _fields(group["timestep_0"]) if key.endswith("_depth")})

    def _row(self, index):
        env, name, group = self._group(index)
        setup = {key: _plain(value[()]) for key, value in _fields(group["setup"]).items()}
        return {"id": f"{env}/{name}", "env_id": env, "source_file": f"record_dataset_{env}.h5", **setup}

    def episode_metadata(self):
        """One row per episode from `setup/` (no step is read); lists as JSON text, the episode table's columns
        being scalars."""
        rows = [self._row(e) for e in range(len(self))]
        return [{k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()} for row in rows]

    def __getitem__(self, index):
        index = range(len(self))[index]
        if self._last[0] != index:  # a conversion asks for an episode more than once
            self._last = (index, self._episode(index))
        return self._last[1]

    def _episode(self, index):
        env, name, group = self._group(index)
        steps = len(group) - 1
        if set(group) != {"setup", *(f"timestep_{i}" for i in range(steps))}:
            raise DataError(f"{env}/{name}: expected setup and timestep_0..{steps - 1}")
        layout, dtypes = None, {}  # every step must hold the same fields with the same shapes
        for i in range(steps):
            fields = _fields(group[f"timestep_{i}"])
            if layout is None:
                layout = {key: value.shape for key, value in fields.items()}
            if {key: value.shape for key, value in fields.items()} != layout:
                raise DataError(f"{env}/{name}: timestep_{i} does not hold the fields of timestep_0")
            for key, value in fields.items():
                dtypes.setdefault(key, set()).add(value.dtype)
        streams = {}
        for key, shape in layout.items():
            # A field's dtype may change between steps (VideoUnmask's waypoint_action is float32 on some steps,
            # float64 on others): the stream takes the one that holds every value exactly.
            dtype = np.result_type(*dtypes[key])
            if len(dtypes[key]) > 1 and {d.kind for d in dtypes[key]} != {"f"}:  # only float widths widen exactly
                raise DataError(f"{env}/{name}: {key} is {sorted(d.name for d in dtypes[key])} on different steps")
            if dtype.kind == "O":
                values = [group[f"timestep_{i}/{key}"][()].decode() for i in range(steps)]
                starts = [i for i in range(steps) if i == 0 or values[i] != values[i - 1]]
                provenance = {"source": f"timestep_<K>/{key}", "availability": "unknown; a value per step"}
                records = [
                    Record(f"{key}/{k}", lo, hi, {"text": values[lo]}, provenance=provenance)
                    for k, (lo, hi) in enumerate(zip(starts, [*starts[1:], steps], strict=True))
                ]
                streams[key] = RecordStream(key, records, semantics={"records": _RUNS})
                continue
            if key.endswith("_depth") and not self.depth:
                continue
            kind, units = "source", None
            if key.endswith("_rgb"):
                kind = "image"
            elif key.endswith("_depth"):
                kind, units = "depth", "mm"  # the unit is from the benchmark's doc/h5_data_format.md
            elif key.startswith("action/"):
                kind = "action"
            elif key.startswith("obs/"):
                kind = "state"
            semantics = {"source": f"timestep_<K>/{key}"}
            if len(dtypes[key]) > 1:
                semantics["source_dtypes"] = sorted(d.name for d in dtypes[key])
            spec = StreamSpec(key, kind, dtype.name, shape, units=units, semantics=semantics)
            read = lambda i, key=key, dtype=dtype: np.asarray(group[f"timestep_{i}/{key}"][()], dtype)  # noqa: E731
            streams[key] = Stream(spec, steps, read)
        row = self._row(index)
        provenance = {"source": "setup/task_goal", "availability": "unknown; the task's possible language goals"}
        streams["annotation.tasks"] = RecordStream(
            "annotation.tasks", [Record("task_goal", 0, steps, {"tasks": row["task_goal"]}, provenance=provenance)]
        )
        return Episode(row["id"], streams, row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="a directory of unpacked record_dataset_<Env>.h5 files")
    parser.add_argument("destination", type=Path, help="a new directory for the BRCD dataset")
    parser.add_argument("--depth", action="store_true", help="also convert the depth images")
    parser.add_argument("--episodes", nargs="+", metavar="ENV/episode_N", help="default: every episode")
    parser.add_argument("--encoding", default="mp4/h264:crf=18:gop=10")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    reader = RoboMME(args.source, depth=args.depth, episodes=args.episodes)
    spec = {
        "converter": "examples/convert/robomme_h5.py",
        "format": "RoboMME HDF5 (https://huggingface.co/datasets/Yinpei/robomme_data_h5)",
        "files": sorted({path.name for path, _ in reader.episodes}),
        "not_converted": [] if args.depth else reader.depth_fields(),
    }
    receipt = RobotDataset(reader, spec=spec).convert(args.destination, encoding=args.encoding, workers=args.workers)
    print(json.dumps({k: receipt.get(k) for k in ("episodes", "seconds", "verification")}, indent=1))
    return receipt


if __name__ == "__main__":
    main()
