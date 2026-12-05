# /// script
# requires-python = ">=3.11"
# dependencies = ["epishelf", "mcap", "mcap-ros2-support", "pylance"]
#
# [tool.uv.sources]
# epishelf = { path = "../..", editable = true }
# ///
"""The releases added for UnifoLM-WBT, HIW-500, HiFi-UMI-2K, Egocentric-100K and Hy-Embodied-0.5-VLA-Data, read from
their pinned sources.

    uv run scripts/checks/humanoid_umi_ego.py --destination artifacts/humanoid-umi-ego \
        --report reports/humanoid-umi-ego-sources.json

LeRobot releases: an episode or two prepared, reopened offline and read back with the per-episode checks of
common.check, and state/action relations. Published totals: every pinned info.json summed. Reference releases, by
range reads only: HIW-500's MCAP summaries and first messages for two episodes, every episode's info.json and its
per-task counts against the LeRobot conversion's; Egocentric-100K's tar headers and clip JSON in three shards and the
first clip's video header and first frame. One HIW-500 MCAP episode (190 MB) is read whole and compared row by row,
head frames included, with the LeRobot episode of the same length. Hy-Embodied: every table's metadata, and two Lance data files read whole
with pylance (0.9 GB). HiFi-UMI-2K's smallest folder alone is about 20 GB: about 35 GB of
downloads in all.
"""

import argparse
import bisect
import io
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common import check, header, next_state, prepared, stack
from huggingface_hub import HfApi, get_session, hf_hub_download, hf_hub_url
from huggingface_hub.hf_api import RepoFile
from huggingface_hub.utils import build_hf_headers
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from PIL import Image

import epishelf
from epishelf.catalog import egocentric100k, hiw500, hy_embodied

GB = 1 << 30
RUNS = (  # address, episodes, byte budget
    ("unifolm-wbt/unitree/G1_WBT_Brainco_Adjust_Sickbed", [0], 3 * GB),  # wrist IR cameras
    ("unifolm-wbt/unitree/G1_WBT_Inspire_Sort_Fruit", [0], 3 * GB),
    ("unifolm-wbt/unitree/G1_WBT_Dex1_Put_Clothes_into_Washing_Machine", [0], 3 * GB),
    ("unifolm-wbt/unitree/G1_WBT_Inspire_Take_Plates_Into_Dishwasher", [0], 3 * GB),  # older layout
    ("unifolm-wbt/unitree/G1_WBT_Inspire_Pickup_Pillow_MainCamOnly", [0], 3 * GB),  # older layout, in a subfolder
    ("hiw-500/bitrobot-lerobot/all", [0, 23742], 12 * GB),
    ("hifi-umi-2k/simpleai/chunk-0397", [0], 24 * GB),  # the smallest folder
)
UNIFOLM_PAIRS = {  # action feature: the observation.state feature of the same quantity, where one exists
    "waist_action_joint": "waist_state_joint",
    "action_torso": "state_torso",
    "action_d435": "state_d435",
    "action_base_pose": "state_base_pose",
    "action_base_rot": "state_base_rot_quat",
    "hand_cmd": "hand_state",
    "ee_action": "ee_state",
    "robot_q_desired": "robot_q_current",
}
EGO_SHARDS = (
    "factory001/worker001/part000.tar",
    "factory105/worker154/part14983.tar",
    "factory238/worker021/part29965.tar",
)
HIW_PILLOW = "Move-The-Pillow-To-The-Sofa-From-Floor/episode_2026-05-26_12-59-54/episode_0007/episode_0007.mcap"
HIW_MCAP_SAMPLES = ("Clean-Up-The-Room/episode_2026-02-25_10-16-03/episode_0001/episode_0001.mcap", HIW_PILLOW)
HIW_PAIR = (17776, HIW_PILLOW)  # the only LeRobot episode of its task with as many rows as the MCAP has head images
HIW_FRAME_STRIDE = 10
HY_FILES = (  # the two smallest Lance data files, of two tables
    "table_014/table_014.lance/data/1010100011100010101001109aa264408fb3a4dc198a2d072d.lance",
    "table_008/table_008.lance/data/0000100110001111010000115dfa3c4134968d598578117fe6.lance",
)


class HubFile(io.RawIOBase):
    """A pinned Hub file read by HTTP range requests; `read_bytes` counts what was fetched."""

    def __init__(self, repo, revision, path, size):
        self.url = hf_hub_url(repo, path, repo_type="dataset", revision=revision)
        self.size, self.pos, self.read_bytes = size, 0, 0
        self.headers, self.session = build_hf_headers(), get_session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        data = _get(self.url, {**self.headers, "Range": f"bytes={self.pos}-{self.pos + n - 1}"}, self.session, 206)
        buffer[: len(data)] = data
        self.pos += len(data)
        self.read_bytes += len(data)
        return len(data)


def _get(url, headers, session, status=200, attempts=9):
    for attempt in range(attempts):
        response = session.get(url, headers=headers, timeout=120, follow_redirects=True)
        if response.status_code == status:
            return response.content
        if response.status_code not in {429, 500, 502, 503, 504}:
            break
        time.sleep(min(300, 5 * 2**attempt))  # rate limit or server error
    raise RuntimeError(f"{url}: HTTP {response.status_code}")


def _tree(repo, revision):
    entries = HfApi().list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True)
    return {e.path: e.size for e in entries if isinstance(e, RepoFile)}


def _info(repo, revision, path=""):
    file = str(PurePosixPath(path, "meta/info.json")) if path else "meta/info.json"
    return json.loads(Path(hf_hub_download(repo, file, repo_type="dataset", revision=revision)).read_text())


def probe(family, collection, episode):
    keys = set(episode.streams)
    if family == "unifolm-wbt":
        out = {}
        for key in sorted(k for k in keys if k.startswith("action.")):
            name = key.removeprefix("action.")
            state = "observation.state." + UNIFOLM_PAIRS.get(name, name)
            if state not in keys:
                continue
            a, s = stack(episode, key), stack(episode, state)
            if a.shape != s.shape:
                out[name] = {"shapes": [list(a.shape[1:]), list(s.shape[1:])]}
                continue
            out[name] = {
                "state": state,
                "action_t_equals_state_t": f"{int((np.abs(a - s).max(axis=1) == 0).sum())}/{len(a)}",
                "action_t_vs_state_t_plus_1": next_state(a, s),
                "action_minus_state_max_abs": float(np.abs(a - s).max()),
            }
        if "observation.infrared_valid" in keys:
            out["infrared_valid"] = (
                f"{int(stack(episode, 'observation.infrared_valid').sum())}/{len(episode['observation.infrared_valid'])}"
            )
        return out
    if family == "hiw-500":
        action, wbc = stack(episode, "action"), stack(episode, "observation.state.wbc")
        return {
            "action_equals_state_wbc": f"{int((np.abs(action - wbc).max(axis=1) == 0).sum())}/{len(action)}",
            "action_t_vs_state_wbc_t_plus_1": next_state(action, wbc),
            "trigger_squeeze_range": [
                np.round(action[:, 19:].min(0), 3).tolist(),
                np.round(action[:, 19:].max(0), 3).tolist(),
            ],
            "language_persistent_first": str(episode["language_persistent"][0])[:200],
            "language_events_distinct": len(
                {str(v) for v in episode["language_events"].read_many(range(len(episode["language_events"])))}
            ),
        }
    if family == "hifi-umi-2k":
        state, action = stack(episode, "observation.state"), stack(episode, "action")
        valid = stack(episode, "valid.frame").reshape(-1)
        return {
            "action_t_vs_state_t_plus_1": next_state(action, state),
            "last_action_equals_last_state": bool(np.array_equal(action[-1], state[-1])),
            "valid_frames": f"{int(valid.sum())}/{len(valid)}",
            "state_valid_all": f"{int(stack(episode, 'observation.state_valid').all(axis=1).sum())}/{len(valid)}",
            "action_valid_all": f"{int(stack(episode, 'action_valid').all(axis=1).sum())}/{len(valid)}",
            "gripper_rad_range": [float(state[:, [9, 19]].min()), float(state[:, [9, 19]].max())],
            "rot6d_row_norms": np.round(np.linalg.norm(state[:, 3:9].reshape(-1, 2, 3), axis=2).mean(0), 4).tolist(),
        }
    return {}


def unifolm_totals():
    release = epishelf.release("unifolm-wbt/unitree")
    per_repo, layouts = {}, Counter()
    for name, source in release.sources.items():
        info = _info(source.repo, source.revision, source.path)
        per_repo[name] = {
            "robot_type": info["robot_type"],
            "episodes": info["total_episodes"],
            "frames": info["total_frames"],
            "fps": info["fps"],
        }
        layouts[json.dumps(sorted(k for k in info["features"] if k.startswith(("observation", "action"))))] += 1
    frames = sum(r["frames"] for r in per_repo.values())
    return {
        "repositories": len(per_repo),
        "episodes": sum(r["episodes"] for r in per_repo.values()),
        "frames": frames,
        "hours_at_30fps": round(frames / 30 / 3600, 1),
        "fps": sorted({r["fps"] for r in per_repo.values()}),
        "robot_types": dict(Counter(r["robot_type"] for r in per_repo.values())),
        "feature_layouts": [{"repositories": n, "features": json.loads(k)} for k, n in layouts.most_common()],
        "per_repository": per_repo,
    }


def hifi_totals():
    release = epishelf.release("hifi-umi-2k/simpleai")
    with ThreadPoolExecutor(8) as pool:
        infos = list(pool.map(lambda s: _info(s.repo, s.revision, s.path), release.sources.values()))
    return {
        "folders": len(infos),
        "episodes": sum(i["total_episodes"] for i in infos),
        "frames": sum(i["total_frames"] for i in infos),
        "hours": round(sum(i["total_frames"] / i["fps"] for i in infos) / 3600, 1),
        "fps": sorted({i["fps"] for i in infos}),
        "robot_types": sorted({i["robot_type"] for i in infos}),
        "feature_sets": len({json.dumps(i["features"], sort_keys=True) for i in infos}),
        "video_codecs": sorted({i["video_processing"]["codec"] for i in infos}),
        "face_anonymization": sorted({i["video_processing"]["face_anonymization"]["enabled"] for i in infos}),
    }


def mcap_sample(repo, revision, path, size):
    """The summary of one MCAP file and the first head-camera and whole-body command messages, by range reads."""
    file = HubFile(repo, revision, path, size)
    reader = make_reader(io.BufferedReader(file, 1 << 20), decoder_factories=[DecoderFactory()])
    summary = reader.get_summary()
    stats = summary.statistics
    seconds = (stats.message_end_time - stats.message_start_time) / 1e9
    out = {"path": path, "duration_s": round(seconds, 3), "channels": {}}
    for channel_id, channel in sorted(summary.channels.items(), key=lambda c: c[1].topic):
        count = stats.channel_message_counts.get(channel_id, 0)
        out["channels"][channel.topic] = {
            "schema": summary.schemas[channel.schema_id].name,
            "messages": count,
            "rate_hz": round(count / seconds, 2),
        }
    for _, channel, _, decoded in reader.iter_decoded_messages(topics=["/camera/head/image/compressed"]):
        with Image.open(io.BytesIO(bytes(decoded.data))) as image:
            out["head_first_message"] = {"format": decoded.format, "decoded": [image.format, *image.size]}
        break
    for _, channel, _, decoded in reader.iter_decoded_messages(topics=["/wbc_lerobot"]):
        out["wbc_lerobot_first_message"] = decoded.data[:600]
        break
    out["read_bytes"] = file.read_bytes
    return out


def hiw_raw(cache):
    repo, revision = hiw500._RAW
    tree = _tree(repo, revision)
    mcaps = sorted((p, s) for p, s in tree.items() if p.endswith(".mcap"))
    infos = sorted(p for p in tree if p.endswith("/info.json") and p.count("/") == 3)
    session, headers = get_session(), build_hf_headers()

    def info(path):  # kept under `cache`: 23,074 small requests are slow under the Hub's rate limit
        local = cache / path
        if not local.is_file():
            data = _get(hf_hub_url(repo, path, repo_type="dataset", revision=revision), headers, session)
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
        data = json.loads(local.read_text())
        return data["task"], data["duration_sec"]

    with ThreadPoolExecutor(8) as pool:
        episodes = list(pool.map(info, infos))
    hours = defaultdict(float)
    for task, seconds in episodes:
        hours[task] += seconds / 3600
    raw_counts = Counter(task for task, _ in episodes)
    converted, pin = hiw500._LEROBOT
    names = sorted(p for p in _tree(converted, pin) if p.startswith("meta/episodes/"))
    meta = pa.concat_tables(
        [pq.read_table(hf_hub_download(converted, n, repo_type="dataset", revision=pin)) for n in names]
    )
    lerobot_counts, lerobot_hours = Counter(), defaultdict(float)
    for tasks, length in zip(meta["tasks"].to_pylist(), meta["length"].to_pylist(), strict=True):
        lerobot_counts[tasks[0]] += 1
        lerobot_hours[tasks[0]] += length / 30 / 3600
    sizes = dict(mcaps)
    return {
        "mcap_files": len(mcaps),
        "mcap_bytes": sum(s for _, s in mcaps),
        "episodes_with_info": len(episodes),
        "hours_by_info_duration": round(sum(hours.values()), 1),
        "per_task": {
            task: {
                "mcap_episodes": raw_counts.get(task, 0),
                "mcap_hours": round(hours.get(task, 0.0), 1),
                "lerobot_episodes": lerobot_counts.get(task, 0),
                "lerobot_hours": round(lerobot_hours.get(task, 0.0), 1),
            }
            for task in sorted(set(raw_counts) | set(lerobot_counts))
        },
        "lerobot_episodes": meta.num_rows,
        "lerobot_hours": round(sum(lerobot_hours.values()), 1),
        "lerobot_length_of_episode_0": meta["length"][0].as_py(),
        "mcap_samples": [mcap_sample(repo, revision, p, sizes[p]) for p in HIW_MCAP_SAMPLES],
    }


def hiw_pair(destination):
    """One MCAP episode against the LeRobot episode of the same length: each row against the head image of the same
    rank, the joint state logged nearest to it and the whole-body command message nearest to it; the converted head
    frames, read through Epishelf, against the MCAP's head images at ranks k - 1, k and k + 1 (PSNR)."""
    episode, path = HIW_PAIR
    repo, revision = hiw500._RAW
    local = hf_hub_download(repo, path, repo_type="dataset", revision=revision, local_dir=destination / "mcap")
    head, images, low, wbc = [], [], [], []
    topics = ["/camera/head/image/compressed", "/stamped/lowstate", "/wbc_lerobot"]
    with open(local, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages(topics=topics):
            if channel.topic == topics[0]:
                head.append(message.log_time)
                images.append(bytes(decoded.data))
            elif channel.topic == topics[1]:
                low.append((message.log_time, [m.q for m in decoded.data.motor_state[:29]]))
            else:
                wbc.append((message.log_time, json.loads(decoded.data)))
    converted, pin = hiw500._LEROBOT
    names = sorted(p for p in _tree(converted, pin) if p.startswith("meta/episodes/"))
    rows = [
        r
        for n in names
        for r in pq.read_table(hf_hub_download(converted, n, repo_type="dataset", revision=pin)).to_pylist()
        if r["episode_index"] == episode
    ]
    file = f"data/chunk-{rows[0]['data/chunk_index']:03d}/file-{rows[0]['data/file_index']:03d}.parquet"
    table = pq.read_table(hf_hub_download(converted, file, repo_type="dataset", revision=pin))
    table = table.filter(np.asarray(table["episode_index"].to_numpy() == episode))

    def column(key):
        return np.array(table[key].to_pylist(), dtype=np.float32)

    def nearest(times, at):
        i = bisect.bisect_left(times, at)
        return min((j for j in (i - 1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j] - at))

    def grips(w):
        g = w["gripper_controls"]
        return [g["left_trigger"], g["left_squeeze"], g["right_trigger"], g["right_squeeze"]]

    joints = np.array([q for _, q in low], dtype=np.float32)[[nearest([t for t, _ in low], t) for t in head]]
    command = [w for _, w in wbc]
    at = [nearest([t for t, _ in wbc], t) for t in head]
    action = np.array([command[i]["pivot"] + command[i]["ee_action"] + grips(command[i]) for i in at], np.float32)
    state = np.array([command[i]["pivot"] + command[i]["ee_state"] + grips(command[i]) for i in at], np.float32)

    release = epishelf.release("hiw-500/bitrobot-lerobot")
    local = prepared(f"{release.address}/all", destination / "lerobot", episodes=[episode], max_bytes=12 * GB)
    frames = release.load("all", path=local)[0]["observation.images.head"]

    def psnr(a, b):
        mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
        return float(10 * np.log10(255**2 / mse)) if mse else float("inf")

    ranks = range(1, len(images) - 1, HIW_FRAME_STRIDE)
    scores = []
    for k in ranks:
        converted_frame = frames[k]
        scores.append(
            [
                psnr(converted_frame, np.asarray(Image.open(io.BytesIO(images[j])).convert("RGB")))
                for j in (k - 1, k, k + 1)
            ]
        )
    scores = np.array(scores)

    def exact(a, b):
        return f"{int((np.abs(a - b).max(axis=1) == 0).sum())}/{len(a)}" if a.shape == b.shape else "shapes differ"

    return {
        "lerobot_episode": episode,
        "mcap": path,
        "lerobot_rows": table.num_rows,
        "head_images": len(head),
        "head_interval_median_ms": round(float(np.median(np.diff(head))) / 1e6, 2),
        "mcap_head_span_s": round((head[-1] - head[0]) / 1e9, 3),
        "lerobot_last_timestamp_s": round(float(table["timestamp"][-1].as_py()), 3),
        "state_equals_lowstate_q_nearest_each_head_image": exact(column("observation.state"), joints),
        "action_equals_wbc_pivot_ee_action_grippers": exact(column("action"), action),
        "state_wbc_equals_wbc_pivot_ee_state_grippers": exact(column("observation.state.wbc"), state),
        "head_frames_compared": len(scores),
        "head_psnr_median_at_rank_k_minus_1_k_k_plus_1": np.round(np.median(scores, axis=0), 2).tolist(),
        "head_frames_closest_to_rank_k": f"{int((scores.argmax(axis=1) == 1).sum())}/{len(scores)}",
    }


def hy_embodied_sources(destination):
    """Every table's published totals and episode lengths; two Lance data files read whole: their columns, the
    placeholder images, all-zero states, action against the state's gripper values, steps and episode lengths."""
    from lance.file import LanceFileReader

    repo, revision = hy_embodied._REPO

    def download(name):
        return hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=destination)

    tables = pq.read_table(download("tables.parquet")).to_pylist()
    infos = {
        t["table_name"]: json.loads(Path(download(f"{t['table_name']}/meta/info.json")).read_text()) for t in tables
    }
    lengths = {}
    for name in infos:
        for row in pq.read_table(download(f"{name}/meta/episodes/chunk-000/file-000.parquet")).to_pylist():
            lengths[(name, row["episode_index"])] = row["length"]
    out = {
        "tables": len(tables),
        "episodes": sum(i["total_episodes"] for i in infos.values()),
        "frames": sum(i["total_frames"] for i in infos.values()),
        "hours": round(sum(i["total_frames"] / i["fps"] for i in infos.values()) / 3600, 1),
        "fps": sorted({i["fps"] for i in infos.values()}),
        "codebase_versions": sorted({i["codebase_version"] for i in infos.values()}),
        "tables_parquet_agrees": all(
            (infos[t["table_name"]]["total_episodes"], infos[t["table_name"]]["total_frames"])
            == (t["total_episodes"], t["total_frames"])
            for t in tables
        ),
        "episode_rows_in_meta": len(lengths),
        "files": [],
    }
    for name in HY_FILES:
        table_name = name.split("/")[0]
        table = LanceFileReader(download(name)).read_all().to_table()
        state = np.array(table["observation_state"].to_pylist(), dtype=np.float32)
        action = np.array(table["action"].to_pylist(), dtype=np.float32)
        episode = table["episode_index"].to_numpy()
        frame = table["frame_index"].to_numpy()
        stamp = table["timestamp"].to_numpy()
        same = episode[1:] == episode[:-1]
        complete = [
            e
            for e in np.unique(episode)
            if frame[episode == e].min() == 0 and frame[episode == e].max() + 1 == (episode == e).sum()
        ]
        images = {}
        for key in (c for c in table.column_names if c.startswith("observation_images_")):
            values = table[key].to_pylist()
            real = [v for v in values if len(v) > 1]
            with Image.open(io.BytesIO(real[0])) as image:
                decoded = [image.format, image.size[1], image.size[0]]
            images[key] = {"placeholder_rows": len(values) - len(real), "first_decoded": decoded}
        out["files"].append(
            {
                "file": name,
                "rows": table.num_rows,
                "columns": table.column_names,
                "episodes": len(np.unique(episode)),
                "episodes_complete_in_file": len(complete),
                "complete_lengths_equal_meta": all(
                    (episode == e).sum() == lengths[(table_name, int(e))] for e in complete
                ),
                "images": images,
                "all_zero_state_rows": int((np.abs(state).max(axis=1) == 0).sum()),
                "action_equals_state_grippers": f"{int((action == state[:, [7, 15]]).all(axis=1).sum())}/{len(action)}",
                "action_minus_state_grippers_abs_quantiles_50_90_99_100": np.quantile(
                    np.abs(action - state[:, [7, 15]]), [0.5, 0.9, 0.99, 1]
                )
                .round(4)
                .tolist(),
                "action_equals_next_state_grippers": f"{int((action[:-1] == state[1:, [7, 15]]).all(axis=1)[same].sum())}/{int(same.sum())}",
                "gripper_range": [float(state[:, [7, 15]].min()), float(state[:, [7, 15]].max())],
                "step_s_within_episodes": sorted({round(float(d), 4) for d in np.diff(stamp)[same]})[:5],
            }
        )
    return out


def egocentric():
    repo, revision = egocentric100k._REPO
    tree = _tree(repo, revision)
    tars = {p: s for p, s in tree.items() if p.endswith(".tar")}
    out = {
        "tar_shards": len(tars),
        "tar_bytes": sum(tars.values()),
        "factories": len({p.split("/")[0] for p in tars}),
        "workers": len({str(PurePosixPath(p).parent) for p in tars}),
        "intrinsics_files": sum(p.endswith("/intrinsics.json") for p in tree),
        "shards": {},
    }
    import tarfile

    for shard in EGO_SHARDS:
        file = HubFile(repo, revision, shard, tars[shard])
        offset, members = 0, []
        while True:
            file.seek(offset)
            block = file.read(512)
            if block == b"\0" * 512:
                break
            member = tarfile.TarInfo.frombuf(block, "utf-8", "surrogateescape")
            entry = {"name": member.name, "size": member.size, "offset": offset + 512}
            if member.name.endswith(".json"):
                entry["json"] = json.loads(file.read(member.size))
            members.append(entry)
            offset += 512 + (member.size + 511) // 512 * 512
        clips = [m["json"] for m in members if "json" in m]
        out["shards"][shard] = {
            "members": len(members),
            "clips": len(clips),
            "hours": round(sum(c["duration_sec"] for c in clips) / 3600, 3),
            "json_keys": sorted({k for c in clips for k in c}),
            "formats": sorted({f"{c['width']}x{c['height']} {c['fps']} fps {c['codec']}" for c in clips}),
            "first_members": [m["name"] for m in members[:2]],
            "read_bytes": file.read_bytes,
        }
        if shard == EGO_SHARDS[0]:
            first = members[0]
            file.seek(first["offset"])
            with av.open(io.BytesIO(file.read(first["size"]))) as container:
                stream = container.streams.video[0]
                frame = next(container.decode(stream)).to_ndarray(format="rgb24")
                out["first_clip_video"] = {
                    "codec": stream.codec_context.name,
                    "size": [stream.codec_context.width, stream.codec_context.height],
                    "average_rate": float(stream.average_rate),
                    "frames": stream.frames,
                    "first_frame_shape": list(frame.shape),
                }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--report")
    args = parser.parse_args()
    results = []
    for address, episodes, budget in RUNS:
        try:
            results.append(check(address, episodes, budget, args.destination / address, probe))
        except Exception as error:  # record and go on
            results.append({"address": address, "error": f"{type(error).__name__}: {error}"})
        print(json.dumps(results[-1])[:300], flush=True)
    report = {
        **header(__file__),
        "purpose": "Bounded preparations, published totals and range reads of the releases added for UnifoLM-WBT, "
        "HIW-500, HiFi-UMI-2K and Egocentric-100K",
        "releases": results,
        "unifolm_wbt_totals": unifolm_totals(),
        "hifi_umi_2k_totals": hifi_totals(),
        "hiw_500": hiw_raw(args.destination / "hiw-500/bitrobot-info"),
        "hiw_500_pair": hiw_pair(args.destination / "hiw-500/pair"),
        "egocentric_100k": egocentric(),
        "hy_embodied": hy_embodied_sources(args.destination / "hy-embodied"),
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "releases"})[:2000])


if __name__ == "__main__":
    main()
