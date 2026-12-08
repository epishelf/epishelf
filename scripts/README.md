# Scripts

Maintainer tools, not package setup. Run them in the project's uv environment (a script that needs a package Epishelf
does not depend on states it inline and runs with `uv run <script>`); checks that read local mirrors use
`$EPISHELF_DATA_ROOT`. Preparation checks download bounded subsets (see each script's budget) into `artifacts/` and
write reports under `reports/`, headed by the script, its arguments, the commit and library versions. Unit tests under
`tests/` need none of this.

| Script | Reports | What it does |
| --- | --- | --- |
| `checks/robochallenge.py SOURCE_ROOT BRCD_DESTINATION` | `robochallenge-sources` | One UR5 episode from each of nine RoboChallenge repositories: BRCD copy, every numeric value, labels, boundaries, metadata, MP4 hashes, PTS and decoded frames |
| `checks/samples.py <check>...` | `calvin-complete-recording`, `pusht-prepared`, `cortex-beta-prepared`, `cortex-galaxea-prepared`, `preparation-lifecycle`, `robotwin-task-selectors`, `profile-regression` | One check per report: bounded preparations, sampled reads of every stream, source derivations, batch and worker equality. Its `semantics` and `batches` checks also write `semantic-time-preparation` and `batch-equivalence`, not kept here because nothing cites them |
| `checks/libero_frames.py` | `libero-frames` | Every frame of both cameras of every episode of LIBERO's four suites decoded, in ipec-no-noops and libero/epishelf (excluded episodes kept), and every failing step |
| `checks/brcd_releases.py` | `brcd-releases` | Maintained releases against their BRCD conversions on the Hub: file count and size, training-window throughput (1 and 16 processes, random access, reads only), equality of 100 windows; download times and selected-episode downloads measured beside it |
| `checks/robotwin_starvla.py` | `robotwin-starvla-clean` | StarVLA's clean RoboTwin export against the authors' clean archives, every task: episodes paired by joint vectors, state and action relations, instructions, sampled frames (about 28 GB) |
| `checks/vlact.py` | `vlact-sources` | The releases added for VLAct: preparations, values against the source Parquet, state/action probes, StarVLA RoboTwin against native episodes (about 6 GB) |
| `checks/molmoact2.py` | `molmoact2-sources` | MolmoAct2's exports and sampled SO-100/101 repositories (about 12 GB) |
| `checks/molmobot.py` | `molmobot-sources` | MolmoBot-Data: houses of four Franka and DoorOpening val splits and RBY1Pick train parts 0 and 2 downloaded with `include` (unpacked) and compared with an independent read (range reads, the zstd tool, tarfile, h5py, PyAV): unpacked files byte for byte, episode sets, trajectory index, every HDF5 value and JSON key, task records, video frames; then FrankaPickOmniCamConfig/val downloaded whole, converted with `copy` and H.264, timed and read (about 2 GB) |
| `checks/robodojo.py` | `robodojo-prepared` | RoboDojo exports against the native HDF5 trajectory, camera alignment |
| `checks/real_sources.py --root DATA_ROOT` | `real-and-plus-sources` | ABC-130K, DROID, LIBERO-Plus and AgiBot 2026: reads, source values, batch equality, declared workloads |
| `checks/droid_rlds.py` | `droid-rlds` | DROID cadene-1.0.0 episodes against the RLDS 1.0.0 records: lengths, state/action relations, instructions, which RLDS camera each camera matches (about 200 MB) |
| `checks/egosuite.py --root DATA_ROOT` | `egosuite-sources` | `examples/convert/egosuite.py` on real episodes against the same files read with the mcap library and PyAV alone: the ticks and the frame each takes, every pose, calibration and flag at those frames, the frames (PSNR). Run with `uv run scripts/checks/egosuite.py`: it states the MCAP packages for itself |
| `checks/humanoid_umi_ego.py` | `humanoid-umi-ego-sources` | UnifoLM-WBT, HIW-500 and HiFi-UMI-2K: preparations, values against the source Parquet, state/action relations, published totals; HIW-500's MCAP release and Egocentric-100K by range reads (MCAP summaries, per-task counts, tar headers), two Hy-Embodied Lance files. Run with `uv run scripts/checks/humanoid_umi_ego.py`: it states the MCAP and Lance packages for itself (about 36 GB) |
| `checks/rlds.py` | | Helper: single RLDS records range-read from GCS and parsed without TensorFlow |
| `checks/libero_video.py` | `libero-nvidia-video-scan` | Every video packet of nvidia's LIBERO suites decoded; undecodable packets located and re-read |
| `bench/performance.py` | | Helper: declared-workload read benchmarks and budgets (`Budgets`, `benchmark`), imported by `checks/real_sources.py` |
| `bench/stream_sizes.py` | `stream-sizes` | A camera at native size and as a 128x128 derived history stream, on a synthetic BRCD store |
| `bench/encodings.py` | `encodings` | Size, quality, encode CPU and random-read time of the lossy encodings (needs scipy) |
| `maintenance/pin_hub_manifests.py` | `src/epishelf/catalog/manifests/*.json` | Re-pin the InternData-A1, RoboCOIN, SO-100/101, UnifoLM-WBT and HiFi-UMI-2K listings |

`maintenance/render_docs.py` writes the documentation blocks generated from the catalog (`make docs`).
