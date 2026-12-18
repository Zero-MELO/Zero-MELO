#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final iMiGUE multi-cue fusion and metrics for the predictions of run_imigue.py:
  1. read the saved all-label dloss_blank / dloss_frozen scores,
  2. combine blank and frozen references with dual softmin,
  3. center-normalize global and per-cue score vectors,
  4. fuse compatible cue residuals with fixed cue-family weights,
  5. apply the final near-tie per-cue refinement,
  6. report top1/top5 and mean-class acc@1/@5.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


LABEL_LIST = [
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

LABEL_TO_CUES_V3 = {
    "Turtle neck": ["neck"],
    "Bulging face, deep breath": ["face"],
    "Touching hat": ["head-hand"],
    "Touching or scratching head": ["head-hand"],
    "Touching or scratching forehead": ["head-hand", "face"],
    "Covering face": ["head-hand", "face"],
    "Rubbing eyes": ["head-hand", "face"],
    "Touching or scratching facial parts": ["face", "head-hand"],
    "Touching ears": ["head-hand", "face"],
    "Biting nails": ["head-hand", "mouth"],
    "Touching jaw": ["mouth", "head-hand", "face"],
    "Touching or scratching neck": ["neck", "head-hand"],
    "Playing or adjusting hair": ["head-hand", "face"],
    "Buckle button, pulling shirt collar, adjusting tie": ["body-hand"],
    "Touching or covering suprasternal notch": ["body-hand", "neck"],
    "Scratching back": ["body-hand"],
    "Folding arms": ["body-hand", "arms"],
    "Dusting off clothes": ["body-hand", "arms"],
    "Putting arms behind body": ["arms"],
    "Moving torso": ["torso"],
    "Sitting straightly": ["torso"],
    "Scratching or touching arms": ["arms", "hands"],
    "Rubbing or holding hands": ["hands"],
    "Crossing fingers": ["fingers", "hands"],
    "Minaret gesture": ["fingers", "hands"],
    "Playing or manipulating objects": ["hands"],
    "Hold back arms": ["arms"],
    "Head up": ["neck", "face"],
    "Pressing lips": ["mouth", "face"],
    "Arms akimbo": ["arms"],
    "Shaking shoulders": ["shoulders", "torso"],
    "Illustrative BLs": [],
}

HEAD_CUES = {"head", "face", "mouth", "eyes", "neck"}
HAND_CUES = {"hands", "arms", "fingers", "head-hand", "body-hand"}
TORSO_CUES = {"torso", "shoulders", "upper torso"}

FINAL_PARAMS = {
    "tau_dual": 0.9,
    "global_pi_blank": 0.5,
    "cue_pi_blank": 0.5,
    "head_lambda": 0.2,
    "hand_lambda": 1.0,
    "torso_lambda": 0.2,
    "other_lambda": 0.5,
    "near_tie_eps": 0.005,
    "near_tie_alpha": 0.2,
}

LABEL_TO_IDX = {" ".join(label.strip().lower().split()): idx for idx, label in enumerate(LABEL_LIST)}


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def safe_float(value: Any) -> float:
    try:
        x = float(value)
        return x if math.isfinite(x) else math.inf
    except Exception:
        return math.inf


def norm_label(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def gt_label_to_idx(gt_label: str) -> Optional[int]:
    return LABEL_TO_IDX.get(norm_label(gt_label))


def pack_to_vec(pack: dict, key: str, n_cls: int) -> List[float]:
    out = [math.inf] * n_cls
    if not isinstance(pack, dict):
        return out
    idxs = pack.get("label_indices")
    vals = pack.get(key)
    if not isinstance(idxs, list) or not isinstance(vals, list):
        return out
    for idx_raw, val_raw in zip(idxs, vals):
        try:
            idx = int(idx_raw)
        except Exception:
            continue
        if 0 <= idx < n_cls:
            out[idx] = safe_float(val_raw)
    return out


def softmin2(a: float, b: float, tau: float, pi: float) -> float:
    if math.isinf(a) and math.isinf(b):
        return math.inf
    if math.isinf(a):
        return b
    if math.isinf(b):
        return a
    tau = max(float(tau), 1e-6)
    pi = min(max(float(pi), 1e-6), 1.0 - 1e-6)
    x = -(a / tau) + math.log(pi)
    y = -(b / tau) + math.log(1.0 - pi)
    m = max(x, y)
    return -tau * (m + math.log(math.exp(x - m) + math.exp(y - m)))


def order_from_vec(vec: List[float]) -> List[int]:
    scored = [(safe_float(value), idx) for idx, value in enumerate(vec)]
    scored.sort(key=lambda item: (item[0], item[1]))
    return [idx for _, idx in scored]


def build_raw_score_vectors(sample: dict, n_cls: int) -> Tuple[List[float], List[float], Dict[str, List[float]], Dict[str, List[float]]]:
    gpack = sample.get("step2_global_all_label_scores", {}) or {}
    per_cue = sample.get("step2_per_cue_all_label_scores", {}) or {}

    global_blank = pack_to_vec(gpack, "dloss_blank", n_cls)
    global_frozen = pack_to_vec(gpack, "dloss_frozen", n_cls)

    cue_blank: Dict[str, List[float]] = {}
    cue_frozen: Dict[str, List[float]] = {}
    if isinstance(per_cue, dict):
        for cue_name, cue_pack in per_cue.items():
            if not isinstance(cue_pack, dict):
                continue
            cue_blank[str(cue_name)] = pack_to_vec(cue_pack, "dloss_blank", n_cls)
            cue_frozen[str(cue_name)] = pack_to_vec(cue_pack, "dloss_frozen", n_cls)
    return global_blank, global_frozen, cue_blank, cue_frozen


def combine_blank_frozen(blank_score: float, frozen_score: float, *, tau_dual: float, pi_blank: float) -> float:
    return softmin2(safe_float(blank_score), safe_float(frozen_score), tau=tau_dual, pi=pi_blank)


def build_global_scores(sample: dict) -> List[float]:
    n_cls = len(LABEL_LIST)
    global_blank, global_frozen, _, _ = build_raw_score_vectors(sample, n_cls)
    return [
        combine_blank_frozen(
            global_blank[idx],
            global_frozen[idx],
            tau_dual=FINAL_PARAMS["tau_dual"],
            pi_blank=FINAL_PARAMS["global_pi_blank"],
        )
        for idx in range(n_cls)
    ]


def build_per_cue_scores(sample: dict) -> Dict[str, List[float]]:
    n_cls = len(LABEL_LIST)
    _, _, cue_blank, cue_frozen = build_raw_score_vectors(sample, n_cls)
    cue_names = sorted(set(cue_blank.keys()) | set(cue_frozen.keys()))
    inf_vec = [math.inf] * n_cls
    out: Dict[str, List[float]] = {}
    for cue_name in cue_names:
        blank_vec = cue_blank.get(cue_name, inf_vec)
        frozen_vec = cue_frozen.get(cue_name, inf_vec)
        out[cue_name] = [
            combine_blank_frozen(
                blank_vec[idx],
                frozen_vec[idx],
                tau_dual=FINAL_PARAMS["tau_dual"],
                pi_blank=FINAL_PARAMS["cue_pi_blank"],
            )
            for idx in range(n_cls)
        ]
    return out


def center_normalize(values: List[float]) -> List[float]:
    finite = [safe_float(v) for v in values if math.isfinite(safe_float(v))]
    if not finite:
        return [math.inf] * len(values)
    mean_value = sum(finite) / len(finite)
    return [(safe_float(v) - mean_value) if math.isfinite(safe_float(v)) else math.inf for v in values]


def center_normalize_all(global_scores: List[float], per_cue_scores: Dict[str, List[float]]) -> Tuple[List[float], Dict[str, List[float]]]:
    return center_normalize(global_scores), {cue: center_normalize(scores) for cue, scores in per_cue_scores.items()}


def cue_family(cue_name: str) -> str:
    cue = str(cue_name).strip().lower()
    if cue in HEAD_CUES:
        return "head"
    if cue in HAND_CUES:
        return "hand"
    if cue in TORSO_CUES:
        return "torso"
    return "other"


def cue_weight(cue_name: str) -> float:
    family = cue_family(cue_name)
    if family == "head":
        return float(FINAL_PARAMS["head_lambda"])
    if family == "hand":
        return float(FINAL_PARAMS["hand_lambda"])
    if family == "torso":
        return float(FINAL_PARAMS["torso_lambda"])
    return float(FINAL_PARAMS["other_lambda"])


def pairwise_cue_margin(label_idx_a: int, label_idx_b: int, per_cue_scores: Dict[str, List[float]]) -> float:
    label_name_a = LABEL_LIST[label_idx_a]
    label_name_b = LABEL_LIST[label_idx_b]
    common_cues = sorted(set(LABEL_TO_CUES_V3.get(label_name_a, []) or []) & set(LABEL_TO_CUES_V3.get(label_name_b, []) or []))
    if not common_cues:
        return math.inf

    weighted_margin_sum = 0.0
    total_weight = 0.0
    for cue_name in common_cues:
        cue_vec = per_cue_scores.get(cue_name)
        if cue_vec is None:
            continue
        score_a = safe_float(cue_vec[label_idx_a])
        score_b = safe_float(cue_vec[label_idx_b])
        if not (math.isfinite(score_a) and math.isfinite(score_b)):
            continue
        weight = cue_weight(cue_name)
        if weight <= 0.0:
            continue
        weighted_margin_sum += weight * (score_b - score_a)
        total_weight += weight
    if total_weight <= 0.0:
        return math.inf
    return weighted_margin_sum / total_weight


def apply_near_tie_refinement(fused_scores: List[float], per_cue_scores: Dict[str, List[float]]) -> List[float]:
    order = order_from_vec(fused_scores)
    if len(order) < 2:
        return list(fused_scores)

    top1_idx, top2_idx = order[0], order[1]
    top1_score = safe_float(fused_scores[top1_idx])
    top2_score = safe_float(fused_scores[top2_idx])
    if not (math.isfinite(top1_score) and math.isfinite(top2_score)):
        return list(fused_scores)

    fused_gap = top2_score - top1_score
    if fused_gap > float(FINAL_PARAMS["near_tie_eps"]):
        return list(fused_scores)

    cue_gap = pairwise_cue_margin(top1_idx, top2_idx, per_cue_scores)
    if not math.isfinite(cue_gap):
        return list(fused_scores)

    mix = float(FINAL_PARAMS["near_tie_alpha"])
    refined_gap = (1.0 - mix) * fused_gap + mix * cue_gap
    pair_mean = 0.5 * (top1_score + top2_score)
    out = list(fused_scores)
    out[top1_idx] = pair_mean - 0.5 * refined_gap
    out[top2_idx] = pair_mean + 0.5 * refined_gap
    return out


def final_multicue_scores(sample: dict) -> Tuple[List[float], List[float]]:
    global_scores = build_global_scores(sample)
    per_cue_scores = build_per_cue_scores(sample)
    global_scores, per_cue_scores = center_normalize_all(global_scores, per_cue_scores)

    fused_scores = list(global_scores)
    for label_idx, label_name in enumerate(LABEL_LIST):
        base_score = safe_float(global_scores[label_idx])
        if not math.isfinite(base_score):
            continue

        used_cues: List[str] = []
        for cue_name in LABEL_TO_CUES_V3.get(label_name, []) or []:
            cue_vec = per_cue_scores.get(cue_name)
            if cue_vec is None:
                continue
            cue_score = safe_float(cue_vec[label_idx])
            if math.isfinite(cue_score):
                used_cues.append(cue_name)
        if not used_cues:
            continue

        weighted_delta_sum = 0.0
        total_weight = 0.0
        for cue_name in used_cues:
            cue_score = safe_float(per_cue_scores[cue_name][label_idx])
            weight = cue_weight(cue_name)
            if weight <= 0.0:
                continue
            weighted_delta_sum += weight * (cue_score - base_score)
            total_weight += weight

        if total_weight > 0.0:
            fused_scores[label_idx] = base_score + weighted_delta_sum / (1.0 + total_weight)

    fused_scores = apply_near_tie_refinement(fused_scores, per_cue_scores)
    return global_scores, fused_scores


def build_per_class_rows(
    class_indices: List[int],
    class_total: Dict[int, int],
    class_top1_correct: Dict[int, int],
    class_top5_correct: Dict[int, int],
    class_wrong_top1_pred: Dict[int, Counter],
) -> List[dict]:
    rows = []
    for idx in class_indices:
        total = int(class_total.get(idx, 0))
        c1 = int(class_top1_correct.get(idx, 0))
        c5 = int(class_top5_correct.get(idx, 0))
        wrong = class_wrong_top1_pred.get(idx, Counter())
        if wrong:
            wrong_idx, wrong_count = max(wrong.items(), key=lambda item: (item[1], -item[0]))
            wrong_label = LABEL_LIST[wrong_idx]
        else:
            wrong_idx, wrong_count, wrong_label = -1, 0, "NA"
        rows.append(
            {
                "idx": idx,
                "label": LABEL_LIST[idx],
                "total": total,
                "top1_correct": c1,
                "top1_acc": f"{(c1 / total) if total else 0.0:.6f}",
                "top5_correct": c5,
                "top5_acc": f"{(c5 / total) if total else 0.0:.6f}",
                "most_wrong_top1_idx": wrong_idx,
                "most_wrong_top1_label": wrong_label,
                "most_wrong_top1_count": wrong_count,
            }
        )
    return rows


def save_per_class_csv(rows: List[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "idx",
        "label",
        "total",
        "top1_correct",
        "top1_acc",
        "top5_correct",
        "top5_acc",
        "most_wrong_top1_idx",
        "most_wrong_top1_label",
        "most_wrong_top1_count",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_jsonl(jsonl_path: Path, *, include_all_classes: bool) -> Tuple[dict, List[dict]]:
    total_lines = 0
    parsed = 0
    eval_n = 0
    skip_reasons = Counter()

    top1 = 0
    top5 = 0
    global_top1 = 0
    global_top5 = 0
    class_total = defaultdict(int)
    class_top1_correct = defaultdict(int)
    class_top5_correct = defaultdict(int)
    class_wrong_top1_pred = defaultdict(Counter)

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            total_lines += 1
            line = raw.strip()
            if not line:
                skip_reasons["blank_line"] += 1
                continue
            try:
                sample = json.loads(line)
            except Exception:
                skip_reasons["bad_json"] += 1
                continue
            parsed += 1
            if not isinstance(sample, dict):
                skip_reasons["non_object"] += 1
                continue

            gt_idx = gt_label_to_idx(sample.get("gt_label", ""))
            if gt_idx is None:
                skip_reasons["unknown_gt_label"] += 1
                continue

            global_scores, fused_scores = final_multicue_scores(sample)
            global_order = order_from_vec(global_scores)
            fused_order = order_from_vec(fused_scores)
            if not global_order or not fused_order:
                skip_reasons["empty_order"] += 1
                continue

            eval_n += 1
            class_total[gt_idx] += 1

            if global_order[0] == gt_idx:
                global_top1 += 1
            if gt_idx in global_order[:5]:
                global_top5 += 1

            pred_idx = fused_order[0]
            if pred_idx == gt_idx:
                top1 += 1
                class_top1_correct[gt_idx] += 1
            else:
                class_wrong_top1_pred[gt_idx][pred_idx] += 1
            if gt_idx in fused_order[:5]:
                top5 += 1
                class_top5_correct[gt_idx] += 1

    if eval_n == 0:
        raise SystemExit("No valid evaluation samples.")

    if include_all_classes:
        class_indices = list(range(len(LABEL_LIST)))
    else:
        class_indices = [idx for idx in range(len(LABEL_LIST)) if class_total.get(idx, 0) > 0]

    per_class_top1 = []
    per_class_top5 = []
    for idx in class_indices:
        total = class_total.get(idx, 0)
        if total == 0:
            per_class_top1.append(0.0)
            per_class_top5.append(0.0)
        else:
            per_class_top1.append(class_top1_correct.get(idx, 0) / total)
            per_class_top5.append(class_top5_correct.get(idx, 0) / total)

    rows = build_per_class_rows(class_indices, class_total, class_top1_correct, class_top5_correct, class_wrong_top1_pred)
    metrics = {
        "total_lines": total_lines,
        "parsed": parsed,
        "eval": eval_n,
        "skip_reasons": dict(skip_reasons),
        "global_top1": global_top1 / eval_n,
        "global_top5": global_top5 / eval_n,
        "top1": top1 / eval_n,
        "top5": top5 / eval_n,
        "macro1": sum(per_class_top1) / len(per_class_top1) if per_class_top1 else 0.0,
        "macro5": sum(per_class_top5) / len(per_class_top5) if per_class_top5 else 0.0,
    }
    return metrics, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final iMiGUE multi-cue fusion and metrics.")
    parser.add_argument("--jsonl", type=str, required=True, help="Predictions written by run_imigue.py.")
    parser.add_argument("--include_all_classes", type=str2bool, default=False, help="Mean-class over all 32 classes instead of GT-present classes.")
    parser.add_argument("--per_class_csv", type=str, default="", help="Optional path to save per-class metrics.")
    parser.add_argument("--show_per_class", action="store_true", help="Print per-class metrics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jsonl_path = Path(args.jsonl)
    if not jsonl_path.is_file():
        raise SystemExit(f"Input jsonl not found: {jsonl_path}")

    metrics, rows = evaluate_jsonl(jsonl_path, include_all_classes=bool(args.include_all_classes))

    print(f"[file] {jsonl_path}")
    print("[method] final_multicue_posterior")
    print("[mapping] v3")
    print(f"[samples] total_lines={metrics['total_lines']} parsed={metrics['parsed']} eval={metrics['eval']}")
    print(
        "[config] "
        f"tau_dual={FINAL_PARAMS['tau_dual']} "
        f"global_pi_blank={FINAL_PARAMS['global_pi_blank']} "
        f"cue_pi_blank={FINAL_PARAMS['cue_pi_blank']}"
    )
    print(
        "[config] "
        f"head_lambda={FINAL_PARAMS['head_lambda']} "
        f"hand_lambda={FINAL_PARAMS['hand_lambda']} "
        f"torso_lambda={FINAL_PARAMS['torso_lambda']} "
        f"other_lambda={FINAL_PARAMS['other_lambda']}"
    )
    print("[config] cue_agg=sum score_norm=center near_tie=hard")
    print(f"[global_metric] top1-acc={metrics['global_top1']:.6f} ({metrics['global_top1'] * 100:.2f}%)")
    print(f"[global_metric] top5-acc={metrics['global_top5']:.6f} ({metrics['global_top5'] * 100:.2f}%)")
    print(f"[metric] top1-acc={metrics['top1']:.6f} ({metrics['top1'] * 100:.2f}%)")
    print(f"[metric] top5-acc={metrics['top5']:.6f} ({metrics['top5'] * 100:.2f}%)")
    print(f"[metric] mean-class-acc@1={metrics['macro1']:.6f} ({metrics['macro1'] * 100:.2f}%)")
    print(f"[metric] mean-class-acc@5={metrics['macro5']:.6f} ({metrics['macro5'] * 100:.2f}%)")
    if metrics["skip_reasons"]:
        print("[skip] " + ", ".join(f"{k}={v}" for k, v in sorted(metrics["skip_reasons"].items())))

    if args.per_class_csv:
        out_csv = Path(args.per_class_csv)
        save_per_class_csv(rows, out_csv)
        print(f"[per_class_csv] {out_csv}")

    if args.show_per_class:
        print("[per_class]")
        for row in rows:
            print(
                f"  idx={row['idx']:2d} label={row['label']} total={row['total']:4d} "
                f"top1={row['top1_acc']} top5={row['top5_acc']} "
                f"most_wrong={row['most_wrong_top1_label']}({row['most_wrong_top1_count']})"
            )


if __name__ == "__main__":
    main()
