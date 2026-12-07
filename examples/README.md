# Examples

Code to copy and adapt, not part of the library: nothing here is imported by Epishelf or covered by its API.

## Converting a format Epishelf does not read

Epishelf reads datasets whose files can be addressed as published, and unpacks plain packaging when it downloads
([design](../docs/design.md#formats-packaging-and-readers)). Recording and logging formats (MCAP, rosbag, a vendor's
own logs) get no reader: a log is not made of steps, and deciding what a step is belongs to whoever converts it. Such
data is converted once to a BRCD dataset and read from there. A conversion is your code; these show its shape.

| File | What it shows |
| --- | --- |
| [`convert/minimal.py`](convert/minimal.py) | The whole pattern in one screen, on synthetic recordings: pick a clock, describe each episode as lazily read streams, `RobotDataset(...).convert(out)` |
| [`convert/egosuite.py`](convert/egosuite.py) | A full conversion of [EgoSuite](../docs/families/egosuite.md)'s MCAP episodes: H.264 packets and protobuf messages, resampling by a named rule, provenance written with the output, parallel workers. Checked against an independent read ([report](../reports/egosuite-sources.json)) |
| [`convert/robomme_h5.py`](convert/robomme_h5.py) | A dump that already has steps but is laid out for writing, not reading: [RoboMME](https://huggingface.co/datasets/Yinpei/robomme_data_h5)'s HDF5 files, one group per step. Fields walked instead of listed, per-step text as records, a field whose dtype changes between steps, what is left out named in the receipt. Checked against the authors' LeRobot export ([report](../reports/robomme-h5.json)) |

Writing your own:

1. **Read the source with its own library.** Keep that dependency in your script (`egosuite.py` declares its own with
   `uv run`), not in Epishelf.
2. **Choose the clock and state the rule.** Which stream's samples are the steps, and how every other stream is taken
   at a step (latest at or before, nearest, interpolated). Put the rule in the stream's `semantics`: a reader of
   the result must be able to tell what was resampled. Streams of one step share one `TimeIndex`, the clock stream's
   timestamps; where the original time of each selected sample matters, keep it as a stream of its own.
3. **Do not invent meaning.** Name streams as the source names them, keep units and frames as given, and leave out
   "action" unless the recording has one.
4. **Build episodes when they are asked for** (a sequence with `__len__` and `__getitem__`, as `minimal.py`'s
   `Recordings`), with lazily read streams, and call `convert`. Choose streams and an encoding
   ([formats](../docs/formats.md)); `copy` keeps existing video files as they are, the others re-encode.
5. **Check it.** Read the same files without your converter and compare values and frames at sampled steps, as
   `scripts/checks/egosuite.py` does, or compare with another export of the same episodes, as
   `scripts/checks/robomme_h5.py` does.
