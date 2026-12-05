# CALVIN

Benchmark · simulation · [paper](https://arxiv.org/abs/2112.03227) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

Language-conditioned, long-horizon manipulation recordings from CALVIN's official NPZ downloads, one archive per
training/evaluation protocol (D→D, ABC→D, ABCD→D) and a small debug archive.

## Start here

Choose the protocol first: `d_d`, `abc_d` or `abcd_d`. `debug` is a small integration dataset, not a substitute for a
benchmark training split.

```python
import epishelf

release = epishelf.families["calvin"].release("official")
path = release.prepare("debug/validation", "data/calvin-debug", episodes=[0])
dataset = release.load("debug/validation", path=path)  # trust_pickle=True also loads the language pickle
```

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official` | calvin-npz | 8: `debug/training`, `debug/validation`, `d_d/training`, `d_d/validation`, `abc_d/training`, … | 4 repositories ([document](https://github.com/mees/calvin)) | [sampled](#checks) | fine-tuning |

- `official`: Official NPZ recordings, prepared by bounded ZIP range reads. The language pickle is kept but never loaded without trust_pickle=True.
<!-- /generated:releases -->

Collections are `<protocol>/<partition>`: protocols `debug`, `d_d`, `abc_d` and `abcd_d` (upstream archives
`calvin_debug_dataset`, `task_D_D`, `task_ABC_D`, `task_ABCD_D`), each with `training` and `validation`. RGB, state,
absolute and relative actions, and language are source-native. Task labels are not a replacement for the recording
boundaries. Tactile channels are retained natively, not labeled RGB.

## Caveats

- Upstream HTTP has no authenticated checksum or revision. A local copy is identified by the ETag recorded when it was
  prepared; `release.select(...)` needs it as `revision=`.
- Load the language pickle (`trust_pickle=True`) only from files you trust.
- Relative action clipping is not invertible.
- Protocols must not be interchanged.

## Published use and results

[Match strength](../catalog.md#match-strength) describes how closely the named data corresponds to a release, not
score reproduction.

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [Official CALVIN baselines](https://github.com/mees/calvin#-evaluation-the-calvin-challenge) | `official` | `d_d/training`, `abc_d/training` or `abcd_d/training`, with the matching validation collection | Source | Long-horizon evaluation; no particular score is mapped here | Official download source, but no experiment-to-artifact revision match. `debug` is not a substitute. |

## Checks

<!-- generated:checks -->
- `official` (`debug/validation`): One complete 1,675-frame debug validation recording prepared; every action/state triple matches the official derivation. [Report](../../reports/calvin-complete-recording.json).
<!-- /generated:checks -->
