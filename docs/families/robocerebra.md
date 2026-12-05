# RoboCerebra

Benchmark · simulation · [paper](https://arxiv.org/abs/2506.06677) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Long-horizon household manipulation demonstrations recorded in simulation, published as native HDF5 cases grouped by
scene. Here they expose state and action recordings, not verified synchronized camera media.

## Start here

Use `official`, the authors' training set. Its one collection, `all`, is a collection of case files: download one case
with `include=` and `local_dir=`, or read a local mirror and select cases with the same `include=`.

```python
import epishelf

release = epishelf.families["robocerebra"].release("official")
path = "data/robocerebra"
release.download(["all"], local_dir=path, episodes=[0], include=["coffee_table/case1/demo.hdf5"])
dataset = release.load("all", path=path)
cases = release.load("all", include=["coffee_table/case1/demo.hdf5"])  # from the local mirror
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official` | hdf5 | `all` | [qiukingballball/RoboCerebra](https://huggingface.co/datasets/qiukingballball/RoboCerebra/tree/5d2e1e361bf65aabbe4d18179515f5a10936cc96/RoboCerebra_trainset) | [sampled](#checks) | — |

- `official`: The RoboCerebra training set: one HDF5 file per case. External video alignment is unknown.
<!-- /generated:releases -->

Case files are named `<scene>/<case>/demo.hdf5` (for example `kitchen_table/case1/demo.hdf5`); an episode is one demo
inside a case. Without `include=`, the reader opens every compatible case present locally, which can be more than the
sampled cases.

## Caveats

- `capture` is `teleop`: the [paper](https://arxiv.org/abs/2506.06677) (Section 3.2) has human operators perform the
  tasks in simulation, without naming the interface.
- Native `states` and `actions` are read with unknown alignment.
- [Cortex](cortex.md) labels (`robocerebra/train`) are an optional overlay, not proof that the separately released
  video has the same temporal extent. One checked video is shorter than its annotation extent; the reader does not
  force the join.

## Checks

<!-- generated:checks -->
- `official`: Coffee-table and kitchen-table HDF5 cases read. [Report](../../reports/preparation-lifecycle.json).
<!-- /generated:checks -->
