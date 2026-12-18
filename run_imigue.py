# -*- coding: utf-8 -*-
"""Run Zero-MELO (Qwen2.5-VL-7B-Instruct) on the iMiGUE test set.

Each output line holds one clip with its ground truth and the description-only
label scores of the global view and of every cue view, calibrated against the
blank and frozen reference videos.  Final predictions and metrics come from
evaluate.py.
"""
import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import queue
import sys
import traceback
import warnings
from pathlib import Path

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root))

warnings.filterwarnings("ignore")
import torch
from tqdm import tqdm

from zero_melo.qwen_model import ZoomModelQwenVL
from zero_melo.pipeline import (
    get_routeb_v2_response,
)


IMIGUE_LABEL_LIST = [
    "Turtle neck",
    "Bulging face, deep breath",
    "Touching hat",
    "Touching or scratching head",
    "Touching or scratching forehead",
    "Covering face",
    "Rubbing eyes",
    "Touching or scratching facial parts",
    "Touching ears",
    "Biting nails",
    "Touching jaw",
    "Touching or scratching neck",
    "Playing or adjusting hair",
    "Buckle button, pulling shirt collar, adjusting tie",
    "Touching or covering suprasternal notch",
    "Scratching back",
    "Folding arms",
    "Dusting off clothes",
    "Putting arms behind body",
    "Moving torso",
    "Sitting straightly",
    "Scratching or touching arms",
    "Rubbing or holding hands",
    "Crossing fingers",
    "Minaret gesture",
    "Playing or manipulating objects",
    "Hold back arms",
    "Head up",
    "Pressing lips",
    "Arms akimbo",
    "Shaking shoulders",
    "Illustrative BLs",
]

QUESTION = (
    "Which micro-gesture best describes the person in this video clip? When deciding, "
    "pay attention to visible cues from: hands, fingers, face, mouth, eyes, head, neck, "
    "shoulders, arms, torso."
)


def build_question():
    lines = [QUESTION, "", "Candidate labels:"]
    lines += [f"{i:02d}. {label}" for i, label in enumerate(IMIGUE_LABEL_LIST, 1)]
    lines += ["", "Respond with exactly one label from the candidate list."]
    return "\n".join(lines)


def setup_logger(name):
    logger = logging.getLogger(f"ZeroMELO.{name}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
        logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_test_video_ids(protocol_csv):
    """The test split is the set of video_id values in the protocol CSV."""
    with open(protocol_csv, "r", encoding="utf-8-sig", newline="") as f:
        return {int(float(row["video_id"])) for row in csv.DictReader(f) if row.get("video_id")}


def load_test_clips(data_root, protocol_csv, logger):
    """Read <video_id>/sample_clips.txt of every test video.

    Each line is: start_frame,end_frame,label_index(0-based),mp4_path,...
    The released annotations list five test clips twice with conflicting
    labels (4539 lines, 4534 clips); the first occurrence is kept, which is
    the ground truth used in the paper.
    """
    test_ids = load_test_video_ids(protocol_csv)
    clips, seen, dropped = [], set(), []
    for video_dir in sorted(Path(data_root).iterdir()):
        if not (video_dir.is_dir() and video_dir.name.isdigit() and int(video_dir.name) in test_ids):
            continue
        ann_path = video_dir / "sample_clips.txt"
        for line in ann_path.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            start, end, label_idx = int(parts[0]), int(parts[1]), int(parts[2])
            clip_name = f"{video_dir.name}_{start}-{end}"
            if clip_name in seen:
                dropped.append(clip_name)
                continue
            seen.add(clip_name)
            clips.append(
                {
                    "clip_name": clip_name,
                    "video_path": str(video_dir / "clips" / f"{start}-{end}.mp4"),
                    "gt_label": IMIGUE_LABEL_LIST[label_idx],
                }
            )
    logger.info(f"[Data] {len(clips)} test clips from {len(test_ids)} videos; duplicates dropped: {dropped}")
    return clips


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def to_jsonable(obj):
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def infer_clip(zoom_model, clip, logger):
    video_path = clip["video_path"]
    response = get_routeb_v2_response(
        zoom_model=zoom_model,
        annotation={
            "input_video": video_path,
            "question": build_question(),
            "options": IMIGUE_LABEL_LIST,
            "answer_type": "logits_match",
        },
        pop_limit=lambda max_depth: max_depth * 3,
        threshold_descrease=[0.1, 0.1, 0.2],
        answering_confidence_threshold_lower=0.0,
        answering_confidence_threshold_upper=0.6,
        split_num=4,
        T=16,
        motion_win_frames=48,
        motion_stride_frames=2,
        logger=logger,
    )
    # The paper fuses the description-only scores (Sec. 3.3).
    global_scores = response["step2_global_all_label_scores_by_text_mode"]["desc_only"]
    cue_scores = {
        cue: modes["desc_only"]
        for cue, modes in response["step2_per_cue_all_label_scores_by_text_mode"].items()
    }
    cue_boxes = {
        cue: {"bbox_xywh": stats.get("union_bbox"), "used_root": stats.get("used_root")}
        for cue, stats in (response.get("cue_stats") or {}).items()
    }
    return {
        "clip_name": clip["clip_name"],
        "video_path": video_path,
        "gt_label": clip["gt_label"],
        "temporal_window": response.get("temporal_window"),
        "cue_boxes": cue_boxes,
        "step2_global_all_label_scores": global_scores,
        "step2_per_cue_all_label_scores": cue_scores,
        "forward_times": (response.get("forward_times_stage") or {}).get("routeb_total"),
    }


def run_worker(clips, out_jsonl, gpu_id, model_path):
    logger = setup_logger(f"gpu{gpu_id}")
    torch.cuda.set_device(gpu_id)
    zoom_model = ZoomModelQwenVL(
        model_path=model_path,
        device=f"cuda:{gpu_id}",
        torch_dtype=torch.bfloat16,
    )
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for clip in tqdm(clips, desc=f"gpu{gpu_id}"):
            if not os.path.isfile(clip["video_path"]):
                raise FileNotFoundError(clip["video_path"])
            zoom_model.clear_runtime_caches()
            record = infer_clip(zoom_model, clip, logger)
            f.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")
            f.flush()


def mp_worker(clips, out_jsonl, gpu_id, model_path, errors):
    try:
        run_worker(clips, out_jsonl, gpu_id, model_path)
    except Exception:
        errors.put(f"gpu {gpu_id}:\n{traceback.format_exc()}")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model_path", required=True, help="Qwen2.5-VL-7B-Instruct directory")
    parser.add_argument("--data_root", required=True, help="iMiGUE_processed_data directory")
    parser.add_argument("--test_protocol_csv", default="",
                        help="Default: <data_root>/labels_test_protocol2.csv")
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--gpu_ids", default="0", help="Comma-separated GPU ids, one model replica per GPU")
    parser.add_argument("--num_nodes", type=int, default=1, help="Split the test set over this many processes")
    parser.add_argument("--node_rank", type=int, default=0, help="Index of this process in [0, num_nodes)")
    parser.add_argument("--max_samples", type=int, default=0, help="Only the first N clips (0 = all)")
    args = parser.parse_args()

    logger = setup_logger(f"main.r{args.node_rank}")
    protocol_csv = args.test_protocol_csv or os.path.join(args.data_root, "labels_test_protocol2.csv")
    clips = load_test_clips(args.data_root, protocol_csv, logger)
    if args.max_samples > 0:
        clips = clips[: args.max_samples]
    # Round-robin split over nodes, then over the GPUs of this node.
    clips = clips[args.node_rank :: args.num_nodes]

    out_jsonl = args.out_jsonl
    if args.num_nodes > 1:
        stem, ext = os.path.splitext(out_jsonl)
        out_jsonl = f"{stem}.node{args.node_rank:02d}{ext or '.jsonl'}"
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    logger.info(f"[Run] {len(clips)} clips -> {out_jsonl}")

    gpu_ids = [int(x) for x in args.gpu_ids.split(",") if x.strip()]
    if len(gpu_ids) == 1:
        run_worker(clips, out_jsonl, gpu_ids[0], args.model_path)
        return

    ctx = mp.get_context("spawn")
    errors = ctx.Queue()
    stem, ext = os.path.splitext(out_jsonl)
    shard_paths = [f"{stem}.gpu{g}{ext or '.jsonl'}" for g in gpu_ids]
    procs = [
        ctx.Process(target=mp_worker, args=(clips[i :: len(gpu_ids)], shard_paths[i], g, args.model_path, errors))
        for i, g in enumerate(gpu_ids)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    failures = []
    while True:
        try:
            failures.append(errors.get_nowait())
        except queue.Empty:
            break
    if failures or any(p.exitcode != 0 for p in procs):
        raise RuntimeError("GPU worker(s) failed:\n" + "\n".join(failures))
    with open(out_jsonl, "w", encoding="utf-8") as out:
        for path in shard_paths:
            out.write(Path(path).read_text(encoding="utf-8"))
    logger.info(f"[Run] merged {len(shard_paths)} GPU shards into {out_jsonl}")


if __name__ == "__main__":
    main()
