# LIBERO-Plus

Benchmark · simulation · [project](https://github.com/sylvestf/LIBERO-plus) ·
[all families](../catalog.md) · [usage](../usage.md) · [evidence](../catalog.md#evidence)

LIBERO-Plus evaluates policies on perturbed LIBERO tasks. The releases here are the authors' **additional training
corpus**, not the benchmark's standard training data and not evaluation assets.

## Start here

The corpus is additional data: load it to reproduce the authors' post-training experiment, not as the default training
set of the benchmark ([standard training data](#standard-training-data)).

```python
import epishelf

dataset = epishelf.load("libero-plus/official/all")  # from the local mirror; or prepare selected episodes first
```

## Standard training data

| | Data | Source |
| --- | --- | --- |
| Standard | [LIBERO's demonstrations](libero.md#standard-training-data), no release of this family. The benchmark's rows are public checkpoints fine-tuned on LIBERO (`pi0_libero`, `pi0_fast_libero`, `univla-7b-224-sft-libero`, `openvla-7b-oft-finetuned-libero-spatial`, ...), evaluated on the perturbed tasks. | [paper, Table 6](https://arxiv.org/html/2510.13626v3#A2.SS1) |
| Held out | The 10,030 perturbed tasks: "the final test-only benchmark". They are task definitions and assets, not demonstrations. | [paper, Appendix C.1](https://arxiv.org/html/2510.13626v3#A3.SS1) |
| Additional | `official` and `lerobot`: the authors' "generalized training dataset" of over 20,000 trajectories, replayed from LIBERO's demonstrations in new environments generated to avoid overlap with the test set. The model post-trained on it is a separate leaderboard row, OpenVLA-OFT+ ("mix-sft on LIBERO-plus dataset"). | [paper, §6.2](https://arxiv.org/html/2510.13626v3#S6.SS2), [Appendix D](https://arxiv.org/html/2510.13626v3#A4.SS2); [README](https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/README.md#-libero-plus-benchmark-leaderboard) |
| Not stated | The authors give no rule on training data. A result trained on this corpus corresponds to their OpenVLA-OFT+ row, not to the LIBERO-trained rows. | — |

## Releases

<!-- generated:releases -->
| Release | Format | Collections | Source | Evidence | Maintained |
| --- | --- | --- | --- | --- | --- |
| `official` | lerobot-v2.1 | `all` | [Sylvest/libero_plus_lerobot](https://huggingface.co/datasets/Sylvest/libero_plus_lerobot/tree/22c57433fef692b5b9ecc0795344daac7fa867a5) | [sampled](#checks) | — |
| `lerobot` | lerobot-v3.0 | `all` | [lerobot/libero_plus](https://huggingface.co/datasets/lerobot/libero_plus/tree/f3f49f426d75030177b18778374005bc12ccd588) | [sampled](#checks) | — |

- `official`: Additional training demonstrations published by the LIBERO-Plus authors; separate from vanilla LIBERO and from the evaluation assets.
- `lerobot`: LeRobot's v3.0 export of LIBERO-Plus; equivalence to the authors' export is not verified.
<!-- /generated:releases -->

Suite membership stays source-native: neither release has a per-suite collection.

## Caveats

- `capture` is `teleop`: the [paper](https://arxiv.org/abs/2510.13626) builds the training data by replaying the
  original LIBERO demonstrations' (state, action) pairs, which people teleoperated, in new environments, keeping the
  successful ones.

## Published use and results

| Project / experiment | Release | Collections | Match | Reported result | Limits |
| --- | --- | --- | --- | --- | --- |
| [OpenVLA-OFT+, Plus authors](https://github.com/sylvestf/LIBERO-plus) | `official` | `all` | Family | Additional Plus data, mix-SFT → 79.6% Plus success | Authors' corpus; the experiment's RLDS data and this export are not verified equivalent. |
| [OpenVLA-OFT+, Plus authors](https://github.com/sylvestf/LIBERO-plus) | `lerobot` | `all` | Family | The same experiment, not an additional result | Alternative export of the corpus; equivalence to the experiment unverified. |

A checkpoint named "Libero Plus" need not have been trained on the Plus corpus.

## Checks

<!-- generated:checks -->
- `official`: Episode 0 prepared (4.4 MB); all declared streams read and numeric values equal the source. [Report](../../reports/real-and-plus-sources.json).
- `lerobot`: Episode 0 prepared (488.8 MB); all declared streams read and numeric values equal the source. [Report](../../reports/real-and-plus-sources.json).
<!-- /generated:checks -->
