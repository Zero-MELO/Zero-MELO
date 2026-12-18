# Adapted from ZoomEye (https://github.com/om-ai-lab/ZoomEye),
# Copyright 2024 Hangzhou Om AI Technology Ltd., Apache License 2.0.
# Modified for Zero-MELO, Copyright 2026 Chengyan Wang, Hanliang Xie, Yueyi Yang,
# Haoyu Chen. Licensed under the Apache License, Version 2.0; see LICENSE and NOTICE.
"""
Zero-MELO RouteB (training-free cue-centric zoom search + calibrated label scoring)
for video micro-gesture recognition with the Qwen2.5-VL wrapper (ZoomModelQwenVL).

Entry point: get_routeb_v2_response.
"""
import json
import logging
import math
import os
import tempfile
from copy import deepcopy
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from zero_melo.tree import ImageTree, Node


def _xywh_to_xyxy_local(bb):
    x, y, w, h = bb
    x1 = float(x)
    y1 = float(y)
    x2 = x1 + float(w)
    y2 = y1 + float(h)
    return (x1, y1, x2, y2)


def _clip_xyxy_local(b, W, H):
    x1, y1, x2, y2 = b
    x1 = max(0.0, min(x1, float(W - 1)))
    y1 = max(0.0, min(y1, float(H - 1)))
    x2 = max(x1 + 1.0, min(x2, float(W)))
    y2 = max(y1 + 1.0, min(y2, float(H)))
    return (x1, y1, x2, y2)


def _make_stable_local_pil_key(video_path: Optional[str], pos_list, local_T: int, anchor_idx: Optional[int] = None):
    """Stable cache key for a decoded local window, reusable across different cues."""
    vp = os.path.abspath(video_path) if video_path is not None else None
    try:
        pos_key = tuple(int(p) for p in pos_list)
    except Exception:
        pos_key = tuple(pos_list) if pos_list is not None else None
    return ("routeb_local_window", vp, pos_key, int(local_T), None if anchor_idx is None else int(anchor_idx))


def _iou_xyxy_local(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return float(inter / (area_a + area_b - inter + 1e-9))


def _cluster_xyxy_by_iou(boxes_xyxy, iou_thr=0.2):
    n = len(boxes_xyxy)
    if n <= 1:
        return [list(range(n))]

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if _iou_xyxy_local(boxes_xyxy[i], boxes_xyxy[j]) >= float(iou_thr):
                union(i, j)

    clusters = {}
    for i in range(n):
        r = find(i)
        clusters.setdefault(r, []).append(i)
    return list(clusters.values())


def _union_xyxy_local(boxes_xyxy):
    xs1 = [b[0] for b in boxes_xyxy]
    ys1 = [b[1] for b in boxes_xyxy]
    xs2 = [b[2] for b in boxes_xyxy]
    ys2 = [b[3] for b in boxes_xyxy]
    return (min(xs1), min(ys1), max(xs2), max(ys2))


def _robust_union_bboxes_xywh(
    bboxes,
    W,
    H,
    *,
    pad_ratio: float = 0.05,          # padding relative to bbox size (NOT image size)
    iou_cluster_thr: float = 0.2,     # cluster by IoU to drop outlier anchors
    min_cluster_size: int = 2,        # with 3 anchors, 2 is a good default
):
    """
    Robust union for your tube:
      - convert to xyxy
      - cluster by IoU and keep the largest cluster (>=min_cluster_size), to remove outlier anchor boxes
      - union the remaining boxes
      - pad by pad_ratio * (bbox_w/h)
    Return (x,y,w,h) or None.
    """
    boxes = []
    for bb in (bboxes or []):
        if bb is None:
            continue
        boxes.append(_clip_xyxy_local(_xywh_to_xyxy_local(bb), W, H))

    if len(boxes) == 0:
        return None

    # cluster and keep dominant cluster
    if (iou_cluster_thr is not None) and (len(boxes) >= 2):
        clusters = _cluster_xyxy_by_iou(boxes, iou_thr=iou_cluster_thr)

        def _cluster_score(idxs):
            union = _union_xyxy_local([boxes[i] for i in idxs])
            area = (union[2] - union[0]) * (union[3] - union[1])
            return (len(idxs), -float(area))  # prefer larger cluster, then smaller union

        best = max(clusters, key=_cluster_score)
        if len(best) >= int(min_cluster_size):
            boxes = [boxes[i] for i in best]

    # union
    x1, y1, x2, y2 = _union_xyxy_local(boxes)

    # pad relative to bbox size
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    pr = float(max(0.0, pad_ratio))
    x1 -= pr * w
    x2 += pr * w
    y1 -= pr * h
    y2 += pr * h

    x1, y1, x2, y2 = _clip_xyxy_local((x1, y1, x2, y2), W, H)
    return (x1, y1, x2 - x1, y2 - y1)


class _BBoxNode:
    """A lightweight node carrying only the fields the Qwen wrapper reads (bbox, is_root, depth)."""
    def __init__(self, bbox=None, is_root=False):
        self.is_root = bool(is_root)
        self.state = SimpleNamespace(bbox=bbox)
        self.depth = 0 if self.is_root else 1
        self.children = []
        self.is_leaf = True


def _bbox_area_ratio(bbox, W, H):
    if bbox is None:
        return 1.0
    _, _, w, h = bbox
    return float(w * h) / float(W * H + 1e-9)


IMIGUE_LABEL_TO_CUES = {
    "Turtle neck": ["head"],
    "Bulging face, deep breath": ["head"],
    "Touching hat": ["head-hand"],
    "Touching or scratching head": ["head-hand"],
    "Touching or scratching forehead": ["head-hand"],
    "Covering face": ["head-hand"],
    "Rubbing eyes": ["head-hand"],
    "Touching or scratching facial parts": ["head-hand"],
    "Touching ears": ["head-hand"],
    "Biting nails": ["head-hand"],
    "Touching jaw": ["head-hand"],
    "Touching or scratching neck": ["body-hand"],
    "Playing or adjusting hair": ["body-hand"],
    "Buckle botton, pulling shirt collar, adjusting tie": ["body-hand"],
    "Buckle button, pulling shirt collar, adjusting tie": ["body-hand"],
    "Touching or covering suprasternal notch": ["body-hand"],
    "Scratching back": ["body-hand"],
    "Folding arms": ["body-hand"],
    "Dustoffing clothes": ["body-hand"],
    "Dusting off clothes": ["body-hand"],
    "Putting arms behind body": ["body-hand"],
    "Moving torso": ["upper torso"],
    "Siting straightly": ["upper torso"],
    "Sitting straightly": ["upper torso"],
    "Scratching or touching arms": ["hands"],
    "Rubbing or holding hands": ["hands"],
    "Crossing fingers": ["hands"],
    "Minaret gesture": ["hands"],
    "Playing or manipulating objects": ["hands"],
    "Hold back arms": ["hands"],
    "Head up": ["head"],
    "Pressing lips": ["head"],
    "Arms akimbo": ["hands"],
    "Shaking shoulders": ["upper torso"],
    "Illustrative BLs": [],
}


# Refined cue assignment: overrides the coarse table above.
IMIGUE_LABEL_TO_CUES.update({
    # body-hand -> interaction cue
    "Playing or adjusting hair": ["head-hand"],
    "Touching or scratching neck": ["head-hand"],
    "Touching or scratching facial parts": ["face"],
    "Bulging face, deep breath": ["face"],

    # body-hand -> posture / arm configuration
    "Putting arms behind body": ["arms"],

    # hands -> arm posture
    "Hold back arms": ["arms"],
    "Arms akimbo": ["arms"],

    # head -> finer region
    "Turtle neck": ["neck"],
    "Head up": ["neck"],
    "Pressing lips": ["mouth"],
    "Crossing fingers": ["fingers"],
    "Minaret gesture": ["fingers"],

    # upper torso -> finer region
    "Moving torso": ["torso"],
    "Siting straightly": ["torso"],
    "Sitting straightly": ["torso"],
    "Shaking shoulders": ["shoulders"],
})


IMIGUE_LABEL_TO_SHORT_DESCRIPTION = {
    "Turtle neck": "The movement of drawing the head and neck inward toward the shoulders, making the neck appear shortened.",
    "Bulging face, deep breath": "The movement of taking a noticeable deep breath with visible expansion around the face and upper chest.",
    "Touching hat": "The movement of bringing the hand close to and touching or adjusting the hat or its brim.",
    "Touching or scratching head": "The movement of bringing the hand close to and touching or scratching the scalp or top of the head.",
    "Touching or scratching forehead": "The movement of bringing the hand close to and touching or scratching the forehead.",
    "Covering face": "The movement of covering a large portion of the face with one or both hands.",
    "Rubbing eyes": "The movement of bringing the hand close to and rubbing the area around one or both eyes.",
    "Touching or scratching facial parts": "The movement of touching or scratching a local facial area such as the cheek or side of the face.",
    "Touching ears": "The movement of bringing the hand close to and touching, holding, or rubbing the ear.",
    "Biting nails": "The movement of bringing the fingers close to the mouth and biting the nails.",
    "Touching jaw": "The movement of bringing the hand close to and touching the jaw.",
    "Touching or scratching neck": "The movement of bringing the hand close to and touching or scratching the side or front of the neck.",
    "Playing or adjusting hair": "The movement of manipulating, smoothing, or rearranging the hair rather than merely touching the scalp.",
    "Buckle botton, pulling shirt collar, adjusting tie": "The movement of manipulating clothing near the neck or upper chest, such as buttoning, pulling the collar, or adjusting a tie.",
    "Buckle button, pulling shirt collar, adjusting tie": "The movement of manipulating clothing near the neck or upper chest, such as buttoning, pulling the collar, or adjusting a tie.",
    "Touching or covering suprasternal notch": "The movement of touching or covering the hollow at the base of the neck between the collarbones.",
    "Scratching back": "The movement of reaching to and scratching the back or rear upper-body area.",
    "Folding arms": "The movement of bringing the arms across the front of the torso in a folded or crossed posture.",
    "Dustoffing clothes": "The movement of brushing or patting the clothing surface to remove dust or lint.",
    "Dusting off clothes": "The movement of brushing or patting the clothing surface to remove dust or lint.",
    "Putting arms behind body": "The movement of moving one or both arms behind the torso and keeping them there.",
    "Moving torso": "The movement of the upper body shifting, swaying, leaning, or rotating in place.",
    "Siting straightly": "The dynamic process of straightening the back and upper body into an upright seated posture.",
    "Sitting straightly": "The dynamic process of straightening the back and upper body into an upright seated posture.",
    "Scratching or touching arms": "The movement of bringing one hand close to and touching or scratching the other arm or forearm.",
    "Rubbing or holding hands": "The movement of the two hands contacting each other by rubbing, clasping, or holding.",
    "Crossing fingers": "The movement of crossing or interlacing the fingers, typically with the hands held together.",
    "Minaret gesture": "The movement of bringing the fingertips of both hands together in a steeple-like gesture while the palms remain apart.",
    "Playing or manipulating objects": "The movement of handling, fiddling with, or adjusting an external object in the hands.",
    "Hold back arms": "The movement of holding the arms back in a restrained posture close to or behind the torso.",
    "Head up": "The movement of raising the head upward, typically as a single motion.",
    "Pressing lips": "The movement of pressing the lips tightly together, usually without hand contact.",
    "Arms akimbo": "The movement of placing one or both hands on the hips with the elbows angled outward.",
    "Shaking shoulders": "The movement of the shoulders shaking or repeatedly moving up and down.",
    "Illustrative BLs": "Communicative hand or arm gestures that accompany speech rather than self-touching or object-focused movements.",
}


# Refined descriptions: sharper contrast between sibling labels.
IMIGUE_LABEL_TO_SHORT_DESCRIPTION.update({
    # -------- hand-hand family: narrow the sink, enlarge sibling contrast --------
    "Rubbing or holding hands":
        "Both hands stay in direct contact by rubbing, clasping, or holding each other, without clear finger crossing, steepling, or visible object use.",

    "Crossing fingers":
        "The fingers of the two hands are visibly crossed or interlaced while the hands stay together.",

    "Minaret gesture":
        "The fingertips of both hands meet in a steeple-like shape while the palms remain apart.",

    "Playing or manipulating objects":
        "One or both hands visibly handle or adjust an external object held in the hands.",

    "Scratching or touching arms":
        "One hand reaches across to touch or scratch the other arm or forearm.",

    # -------- head-hand family: make contact target sharper --------
    "Touching or scratching facial parts":
        "The hand touches or scratches a local facial area such as the cheek or side of the face, not the forehead, ear, or jawline.",

    "Touching ears":
        "The hand contacts or rubs the ear or earlobe at the side of the head.",

    "Touching jaw":
        "The hand contacts the jawline or chin below the mouth.",

    "Touching or scratching neck":
        "The hand contacts the front or side of the neck below the jaw.",

    "Playing or adjusting hair":
        "The hand manipulates or rearranges visible hair strands instead of only touching the scalp or ear.",

    # -------- clothing / chest family --------
    "Buckle botton, pulling shirt collar, adjusting tie":
        "The hand pinches or adjusts clothing near the collar, buttons, tie, or upper chest.",
    "Buckle button, pulling shirt collar, adjusting tie":
        "The hand pinches or adjusts clothing near the collar, buttons, tie, or upper chest.",

    "Dustoffing clothes":
        "The hand brushes or pats the clothing surface to remove dust or lint rather than adjusting the collar or tie.",
    "Dusting off clothes":
        "The hand brushes or pats the clothing surface to remove dust or lint rather than adjusting the collar or tie.",

    "Touching or covering suprasternal notch":
        "The hand touches the small hollow at the base of the neck between the collarbones.",
})


def _clean_desc(desc: Optional[str]) -> Optional[str]:
    if desc is None:
        return None
    s = " ".join(str(desc).strip().split())
    if not s:
        return None
    # only normalize whitespace and the trailing period; nothing is prepended
    if s.endswith("."):
        s = s[:-1]
    return s


def _ensure_sentence(desc: Optional[str]) -> Optional[str]:
    s = _clean_desc(desc)
    if not s:
        return None
    if s[-1] not in ".!?":
        s = s + "."
    return s


def _build_label_textmode_groups(
    labels: List[str],
    label_to_desc: Optional[Dict[str, str]] = None,
    require_desc: bool = True,
    vm_label_prior: float = 0.5,
    vm_desc_prior: float = 0.5,
) -> Tuple[List[str], List[Dict]]:
    """
    Expand each label into:
      - label verbalizer: the raw label string
      - desc verbalizer : the pure description string (NO label prefix)

    Returns:
      expanded_options: flattened [label_0, desc_0, label_1, desc_1, ...]
      groups: metadata for aggregating three modes:
          - label_only
          - desc_only
          - vm
    """
    a = float(vm_label_prior)
    b = float(vm_desc_prior)
    if a < 0 or b < 0 or (a + b) <= 0:
        raise ValueError("vm_label_prior and vm_desc_prior must be non-negative and sum to > 0")

    expanded_options: List[str] = []
    groups: List[Dict] = []

    for lab in labels:
        lab = str(lab)
        desc = _ensure_sentence((label_to_desc or {}).get(lab, None))

        if require_desc and not desc:
            raise KeyError(f"Missing description for label: {lab}")

        label_idx = len(expanded_options)
        expanded_options.append(lab)

        desc_idx = None
        if desc is not None:
            desc_idx = len(expanded_options)
            expanded_options.append(desc)

        vm_indices = [label_idx]
        vm_weights = [a]
        if desc_idx is not None:
            vm_indices.append(desc_idx)
            vm_weights.append(b)

        s = sum(vm_weights)
        vm_weights = [float(w) / float(s) for w in vm_weights]

        groups.append(
            {
                "label": lab,
                "label_text": lab,
                "desc_text": desc,
                "label_idx": label_idx,
                "desc_idx": desc_idx,
                "vm_indices": list(vm_indices),
                "vm_weights": list(vm_weights),
            }
        )

    return expanded_options, groups


def _safe_logsumexp(xs: List[float]) -> float:
    finite = [float(x) for x in xs if math.isfinite(float(x))]
    if len(finite) == 0:
        return float("-inf")
    m = max(finite)
    return m + math.log(sum(math.exp(x - m) for x in finite))


def _group_indices_and_weights(g: Dict, mode: str) -> Tuple[List[int], List[float]]:
    if mode == "label_only":
        return [int(g["label_idx"])], [1.0]

    if mode == "desc_only":
        di = g.get("desc_idx", None)
        if di is None:
            return [], []
        return [int(di)], [1.0]

    if mode == "vm":
        return list(g.get("vm_indices", [])), list(g.get("vm_weights", []))

    raise ValueError(f"Unknown text mode: {mode}")


def _aggregate_loss_vector_by_mode(loss_vec: List[float], groups: List[Dict], mode: str) -> List[float]:
    """
    Aggregate expanded verbalizer-level losses into label-level losses for one mode.
    """
    out: List[float] = []

    for g in groups:
        idxs, ws = _group_indices_and_weights(g, mode)
        terms: List[float] = []

        for idx, w in zip(idxs, ws):
            if idx is None or idx >= len(loss_vec):
                continue
            try:
                lv = float(loss_vec[idx])
            except Exception:
                continue
            if not math.isfinite(lv):
                continue
            terms.append(math.log(max(float(w), 1e-12)) - lv)

        if len(terms) == 0:
            out.append(float("inf"))
        else:
            out.append(float(-_safe_logsumexp(terms)))

    return out


def _aggregate_mc_pack_single_mode(pack: Dict, groups: List[Dict], mode: str) -> Dict:
    """
    IMPORTANT:
    Aggregate branch losses first, then recompute dloss_* (dual calibration: blank / frozen).
    """
    out = {}
    out["losses_video"] = _aggregate_loss_vector_by_mode(pack["losses_video"], groups, mode)

    out["losses_blank"] = _aggregate_loss_vector_by_mode(pack["losses_blank"], groups, mode)
    out["dloss_blank"] = [
        float(v - b) for v, b in zip(out["losses_video"], out["losses_blank"])
    ]

    out["losses_frozen"] = _aggregate_loss_vector_by_mode(pack["losses_frozen"], groups, mode)
    out["dloss_frozen"] = [
        float(v - f) for v, f in zip(out["losses_video"], out["losses_frozen"])
    ]

    return out


def _aggregate_mc_pack_all_modes(pack: Dict, groups: List[Dict]) -> Dict[str, Dict]:
    return {
        "label_only": _aggregate_mc_pack_single_mode(pack, groups, "label_only"),
        "desc_only": _aggregate_mc_pack_single_mode(pack, groups, "desc_only"),
        "vm": _aggregate_mc_pack_single_mode(pack, groups, "vm"),
    }


def multiple_choices_inference_vm_multi_textmode(
    zoom_model,
    video_path,
    question,
    options,
    searched_nodes=None,
    label_to_desc: Optional[Dict[str, str]] = None,
    vm_label_prior: float = 0.8,
    vm_labeldesc_prior: float = 0.2,
    require_desc: bool = True,
    **mc_kwargs,
):
    """
    One expanded-options forward pass, producing THREE label-level score families:
      (1) label_only
      (2) desc_only
      (3) vm = marginalize(label, desc)

    Each label is expanded into its name and its description; all expanded options are
    scored in the same calls, then the raw branch losses are aggregated per text mode.

    Returns {"label_only": pack, "desc_only": pack, "vm": pack}.
    """
    expanded_options, groups = _build_label_textmode_groups(
        labels=list(options),
        label_to_desc=label_to_desc,
        require_desc=require_desc,
        vm_label_prior=vm_label_prior,
        vm_desc_prior=vm_labeldesc_prior,
    )

    raw = zoom_model.multiple_choices_inference(
        video_path=video_path,
        question=question,
        options=expanded_options,
        searched_nodes=searched_nodes,
        **mc_kwargs,
    )

    return _aggregate_mc_pack_all_modes(raw, groups)


def _format_score_pack_for_save(pack: Dict, label_indices: List[int], labels: List[str]) -> Dict:
    """
    Standardize one aggregated pack for JSON saving.
    """
    out = {
        "label_indices": [int(i) for i in label_indices],
        "labels": [str(x) for x in labels],
    }
    field_map = {
        "losses_video": "loss",
        "losses_blank": "loss_blank",
        "losses_frozen": "loss_frozen",
        "dloss_blank": "dloss_blank",
        "dloss_frozen": "dloss_frozen",
    }
    if not isinstance(pack, dict):
        return out

    for src, dst in field_map.items():
        vec = pack.get(src, None)
        if isinstance(vec, list):
            out[dst] = [float(x) for x in vec]

    return out


def _format_text_mode_outputs_for_save(
    mode_outputs: Dict[str, Dict],
    label_indices: List[int],
    labels: List[str],
) -> Dict[str, Dict]:
    out = {}
    if not isinstance(mode_outputs, dict):
        return out
    for mode_name, pack in mode_outputs.items():
        out[str(mode_name)] = _format_score_pack_for_save(pack, label_indices, labels)
    return out


# -------------------------------
# Cue semantics used in the search prompts
# -------------------------------
_REGION_CUE_TEXT = {
    "torso": "torso or upper-body region",
    "shoulders": "shoulders region",
    "head": "head region",
    "neck": "neck region",
    "hands": "hands region",
    "arms": "arms region",
    "legs": "legs region",
    "feet": "feet region",
    "body": "body or upper-body region",
    "upper body": "upper-body region",
    "upper torso": "upper-torso region",
    "mouth": "mouth or lips region",
    "fingers": "fingers region",
    "face": "face region",
}


_INTERACTION_CUE_TEXT = {
    "body-hand": ("hands", "upper body"),
    "head-hand": ("hands", "head or face"),
    "leg-hand": ("hands", "legs or feet"),
    "hands and arms": ("hand", "arm"),
    "legs and feet": ("leg", "foot"),
}


def _cue_kind(cue: str) -> str:
    if cue in _REGION_CUE_TEXT:
        return "region"
    if cue in _INTERACTION_CUE_TEXT:
        return "interaction"
    raise KeyError(f"Unknown cue: {cue}")


def _read_forward_times(zoom_model) -> Optional[int]:
    v = getattr(zoom_model, "forward_times", None)
    try:
        return int(v)
    except Exception:
        return None


def _forward_delta(before: Optional[int], after: Optional[int]) -> int:
    if before is None or after is None:
        return 0
    return int(max(0, int(after) - int(before)))


def _make_temp_image_for_tree(pil_img: Image.Image) -> str:
    # ImageTree needs an image path: write the frame to a temp file.
    f = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    pil_img.save(f.name, quality=95)
    f.close()
    return f.name


def is_root_node(n):
    # Nodes without an is_root attribute: depth == 0 means root.
    if hasattr(n, "is_root"):
        return bool(n.is_root)
    return getattr(n, "depth", 1) == 0


def _bbox_iou_xywh(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ax, ay, aw, ah = [float(x) for x in a]
    bx, by, bw, bh = [float(x) for x in b]
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(1e-12, aw * ah + bw * bh - inter)
    return float(inter / union)


def zoom_eye_search_type1(
        zoom_model,
        pop_limit: Union[int, Callable],
        num_intervel: int,
        threshold_descrease: List[float],
        depth_limit: int,
        question: str,
        visual_cue: str,
        answering_confidence_threshold_lower: float,
        answering_confidence_threshold_upper: float,
        image_tree: ImageTree = None,
        logger=None,
        stop_confidence_type="judge",
        # pre-decoded local window frames (the search never decodes the video itself)
        pil_frames=None,
        pil_key=None,
        sample_fps=None,
        root_anyres: bool = True,
        # priority: batched existence/latent Yes/No queries over the queue
        priority_batch_size: int = 16,
        priority_depth_latent_max: int = 1,
        # ---- stop-then-tighten ----
        # After a node satisfies the stopping criterion, search a shallow subtree
        # under it to find a smaller patch that still meets a (slightly relaxed)
        # confidence threshold, then overwrite the stop-node bbox in-place.
        tighten_after_stop: bool = True,
        tighten_depth_delta: int = 2,
        tighten_conf_margin: float = 0.1,
        tighten_trigger_area_ratio: float = 0.15,
        candidate_diverse_iou_thr: float = 0.25,
    ):
    """
    Confidence-guided best-first zoom search over an ImageTree for one visual cue.

    Nodes are popped in order of their priority confidence (latent question for
    shallow nodes, existence question for deeper ones). A popped node stops the
    search once its stopping confidence for `question` reaches the upper
    threshold; after every `pop_limit` pops without stopping, the threshold is
    lowered by `threshold_descrease` and already visited nodes are re-checked.

    Returns (candidates, num_pop, num_zoom_in, num_zoom_out); candidates holds at
    most one node.
    """
    exist_q = _cue_priority_question(visual_cue, "existence")
    latent_q = _cue_priority_question(visual_cue, "latent")
    max_depth = min(image_tree.max_depth, depth_limit)
    pop_num_limit = pop_limit(max_depth) if callable(pop_limit) else pop_limit
    Q = []
    root_node = image_tree.root
    root_node.answering_confidence = -1
    Q.append(root_node)
    pop_trace = []
    num_pop = 0
    candidates = []
    temp_threshold_descrease = deepcopy(threshold_descrease)

    # ----------------------------
    # Yes/No confidence on the pre-decoded local frames
    # ----------------------------
    def _get_conf(node: Node, *, confidence_type: str, input_ele):
        return zoom_model.get_confidence_value_from_pil_frames(
            node=node,
            pil_frames=pil_frames,
            confidence_type=confidence_type,
            input_ele=input_ele,
            sample_fps=sample_fps,
            root_anyres=root_anyres,
            pil_key=pil_key,
            logger=logger,
        )

    def _get_conf_batch(nodes: List[Node], *, confidence_type: str, input_ele, batch_size: int):
        """Batched confidences aligned with `nodes`; falls back to one node at a time if the batch call fails."""
        if nodes is None or len(nodes) == 0:
            return []
        bs = int(max(1, int(batch_size)))
        try:
            return zoom_model.get_confidence_values_from_pil_frames_batch(
                nodes=nodes,
                pil_frames=pil_frames,
                confidence_type=confidence_type,
                input_ele=input_ele,
                sample_fps=sample_fps,
                root_anyres=root_anyres,
                pil_key=pil_key,
                batch_size=bs,
                logger=logger,
            )
        except Exception:
            pass
        out = []
        for n in nodes:
            try:
                out.append(float(_get_conf(n, confidence_type=confidence_type, input_ele=input_ele)))
            except Exception:
                out.append(-1.0)
        return out

    # ----------------------------
    # geometry helpers (xywh)
    # ----------------------------
    def _bbox_area_xywh(bbox_xywh) -> int:
        """Area for bbox in xywh."""
        try:
            return int(bbox_xywh[2]) * int(bbox_xywh[3])
        except Exception:
            return 0

    _root_bbox_xywh = getattr(getattr(root_node, "state", None), "bbox", None)
    _root_area = float(_bbox_area_xywh(_root_bbox_xywh)) if _root_bbox_xywh is not None else 0.0
    if _root_area <= 0:
        _root_area = 1.0

    def _area_ratio_of_node(node) -> float:
        """area(node_bbox) / area(root_bbox) (xywh)."""
        try:
            b = node.state.bbox
            if b is None:
                return 1.0
            return float(_bbox_area_xywh(b)) / _root_area
        except Exception:
            return 1.0

    def _collect_descendants_upto_delta(node, depth_delta: int) -> List:
        if node is None:
            return []
        dd = int(max(0, int(depth_delta)))
        if dd <= 0:
            return []
        base_d = int(getattr(node, "depth", 0))
        out = []
        frontier = [node]
        for _ in range(dd):
            nxt = []
            for n in frontier:
                if getattr(n, "is_leaf", False):
                    continue
                children = getattr(n, "children", None)
                if children is None:
                    try:
                        children = n.get_children()
                    except Exception:
                        children = []
                for ch in (children or []):
                    if int(getattr(ch, "depth", base_d + 1)) <= base_d + dd:
                        nxt.append(ch)
            if not nxt:
                break
            out.extend(nxt)
            frontier = nxt
        return out

    # ----------------------------
    # stop-then-tighten
    # ----------------------------
    def _tighten_bbox_after_stop_inplace(stop_node):
        """Stop-then-tighten (in-place bbox overwrite)."""
        if not tighten_after_stop:
            return stop_node
        if stop_node is None:
            return stop_node
        if getattr(stop_node, "is_leaf", False):
            return stop_node
        if int(tighten_depth_delta) <= 0:
            return stop_node

        # Trigger only when the stop bbox is "large".
        try:
            if _area_ratio_of_node(stop_node) < float(tighten_trigger_area_ratio):
                return stop_node
        except Exception:
            return stop_node

        # Tighten threshold: slightly relaxed.
        tighten_thr = float(answering_confidence_threshold_upper) - float(tighten_conf_margin)
        tighten_thr = max(tighten_thr, float(answering_confidence_threshold_lower))
        tighten_thr = max(-1.0, min(1.0, tighten_thr))

        # Collect descendants up to depth_delta.
        descendants = _collect_descendants_upto_delta(stop_node, int(tighten_depth_delta))
        if not descendants:
            return stop_node

        # Compute stop-confidence for descendants.
        confs = _get_conf_batch(descendants, confidence_type=stop_confidence_type, input_ele=question, batch_size=int(max(1, int(priority_batch_size))))
        for n, c in zip(descendants, confs):
            try:
                n.answering_confidence = float(c)
            except Exception:
                n.answering_confidence = -1.0

        # Pick smallest-area descendant among those meeting tighten_thr.
        best = None
        best_area = None
        best_conf = None
        for n in descendants:
            c = float(getattr(n, "answering_confidence", 0.0) or 0.0)
            if c < tighten_thr:
                continue
            b = getattr(n.state, "bbox", None)
            if b is None:
                continue
            area = _bbox_area_xywh(b)
            if best is None:
                best, best_area, best_conf = n, area, c
                continue
            if area < best_area or (area == best_area and c > best_conf):
                best, best_area, best_conf = n, area, c

        if best is None:
            return stop_node

        # Overwrite bbox in-place (state.bbox is a list).
        try:
            stop_node.state.bbox[:] = list(best.state.bbox)
        except Exception:
            pass

        return stop_node

    # ----------------------------
    # stopping criterion
    # ----------------------------
    def stopping_criterion(cur_node) -> bool:
        cur_answering_confidnce = _get_conf(cur_node, confidence_type=stop_confidence_type, input_ele=question)
        cur_node.answering_confidence = cur_answering_confidnce
        if cur_node.answering_confidence >= answering_confidence_threshold_upper:
            _tighten_bbox_after_stop_inplace(cur_node)
        return cur_answering_confidnce >= answering_confidence_threshold_upper

    def _candidate_is_diverse(cur_node, selected_nodes) -> bool:
        if cur_node is None:
            return False
        bb = getattr(getattr(cur_node, "state", None), "bbox", None)
        if bb is None:
            return False
        if len(selected_nodes) == 0:
            return True
        for old in selected_nodes:
            bbo = getattr(getattr(old, "state", None), "bbox", None)
            if bbo is None:
                continue
            if _bbox_iou_xywh(bb, bbo) >= float(candidate_diverse_iou_thr):
                return False
        return True

    # ----------------------------
    # Priority: depth-gated existence/latent (one of the two)
    #   - depth <= priority_depth_latent_max: only latent
    #   - depth  > priority_depth_latent_max: only existence
    # ----------------------------
    def _priority_conf_type(node: Node) -> str:
        d = int(getattr(node, "depth", 0))
        return "latent" if d <= int(priority_depth_latent_max) else "existence"

    def _fill_queue_priority_fast_confidence(queue_nodes: List[Node]):
        if queue_nodes is None or len(queue_nodes) == 0:
            return

        need = []
        for n in queue_nodes:
            if getattr(n, "fast_confidence", None) is None:
                need.append(n)
        if len(need) == 0:
            return

        latent_nodes = [n for n in need if _priority_conf_type(n) == "latent"]
        exist_nodes = [n for n in need if _priority_conf_type(n) == "existence"]

        bs = int(max(1, int(priority_batch_size)))

        if len(latent_nodes) > 0:
            latent_confs = _get_conf_batch(latent_nodes, confidence_type="judge", input_ele=latent_q, batch_size=bs)
            for n, c in zip(latent_nodes, latent_confs):
                try:
                    cf = float(c)
                except Exception:
                    cf = -1.0
                n.fast_confidence = cf
                n.fast_confidence_details = {
                    "mode": "latent_only",
                    "latent": cf,
                    "depth": int(getattr(n, "depth", 0)),
                }

        if len(exist_nodes) > 0:
            exist_confs = _get_conf_batch(exist_nodes, confidence_type="judge", input_ele=exist_q, batch_size=bs)
            for n, c in zip(exist_nodes, exist_confs):
                try:
                    cf = float(c)
                except Exception:
                    cf = -1.0
                n.fast_confidence = cf
                n.fast_confidence_details = {
                    "mode": "existence_only",
                    "existence": cf,
                    "depth": int(getattr(n, "depth", 0)),
                }

    def update_candidates(
        new_answering_threshold: float,
        pop_trace: List[Tuple[int, Node]],
        candidates: List[Node],
        num_candidates: int,
    ):
        cap = int(max(1, num_candidates))

        for _, node in pop_trace:
            conf = getattr(node, "answering_confidence", None)
            if conf is None:
                continue
            if conf < new_answering_threshold:
                continue
            if node in candidates:
                continue
            if not _candidate_is_diverse(node, candidates):
                continue
            candidates.append(node)
        if len(candidates) > cap:
            candidates.sort(key=lambda x: float(getattr(x, "answering_confidence", -1e9)), reverse=True)
            del candidates[cap:]

    depth_of_last_node = -1
    num_zoom_in = 0
    num_zoom_out = 0

    while len(Q) > 0:
        cur_node = Q.pop(0)

        if depth_of_last_node == -1:
            pass
        elif cur_node.depth > depth_of_last_node:
            num_zoom_in += 1
        elif cur_node.depth < depth_of_last_node:
            num_zoom_out += 1
        depth_of_last_node = cur_node.depth
        num_pop += 1
        pop_trace.append((0, cur_node))
        if stopping_criterion(cur_node):
            if _candidate_is_diverse(cur_node, candidates):
                candidates.append(cur_node)
            break
        else:
            if num_pop >= pop_num_limit:
                # Pop budget exhausted: relax the threshold and re-check visited nodes.
                answering_confidence_threshold_upper -= temp_threshold_descrease[0]
                if len(temp_threshold_descrease) > 1:
                    _ = temp_threshold_descrease.pop(0)
                pop_num_limit += num_intervel
                update_candidates(
                    answering_confidence_threshold_upper,
                    pop_trace,
                    candidates,
                    num_candidates=1,
                )
                if len(candidates) > 0:
                    # A candidate admitted by the relaxed threshold is tightened as well.
                    _tighten_bbox_after_stop_inplace(candidates[0])
                    break
                if answering_confidence_threshold_upper < answering_confidence_threshold_lower :
                    break
        if not (cur_node.is_leaf or cur_node.depth == max_depth):
            Q.extend(cur_node.children)

        _fill_queue_priority_fast_confidence(Q)
        Q.sort(key=lambda x: float(getattr(x, "fast_confidence", -1e9)), reverse=True)
    return candidates, num_pop, num_zoom_in, num_zoom_out


def _cue_priority_question(cue: str, mode: str) -> str:
    """
    mode in {"existence", "latent"}
    existence: current patch already contains visible evidence for this cue
    latent: current patch may contain the cue but it is too small / blurred, so zooming may help
    """
    assert mode in {"existence", "latent"}
    kind = _cue_kind(cue)

    if kind == "region":
        name = _REGION_CUE_TEXT[cue]
        if mode == "existence":
            return (
                f"Is there a {name} in the current view? Answer Yes or No."
            )
        else:
            return (
                f"In the current view, is the {name} at least partially visible but too small or blurred, "
                f"so that zooming in would likely make it clearer? Answer Yes or No."
            )

    a, b = _INTERACTION_CUE_TEXT[cue]
    if mode == "existence":
        return (
            f"Are there the {a} and the {b} in the current view? Answer Yes or No."
        )
    else:
        return (
            f"In the current view, are the {a} and the {b} at least partially visible in the same local area "
            f"but too small or blurred, so that zooming in would likely make their contact or relative movement clearer? "
            f"Answer Yes or No."
        )


def _cue_search_question(cue: str) -> str:
    """Stopping question of the cue search: is the cue large enough in the zoom view to follow its motion?"""
    kind = _cue_kind(cue)

    if kind == "region":
        name = _REGION_CUE_TEXT[cue]
        return (
            f"In the zoomed-in view (Video 2), is the {name} clearly visible and large enough "
            f"to follow its motion over time? Answer Yes or No."
        )

    a, b = _INTERACTION_CUE_TEXT[cue]
    return (
        f"In the zoomed-in view (Video 2), are the {a} and the {b} both visible in the same local area, "
        f"and is that local area large enough to follow possible contact or relative movement over time? "
        f"Answer Yes or No."
    )


def _pick_top_nodes_from_candidates(candidates, topR: int = 2):
    """
    Pick up to topR nodes.
    Priority:
      1) higher answering_confidence (if available)
      2) deeper depth (tie-breaker)
    De-duplicate by bbox.
    """
    out = []
    seen = set()

    if not candidates:
        return out

    def _score(n):
        ac = getattr(n, "answering_confidence", None)
        ac = float(ac) if ac is not None else -1e9
        d = float(getattr(n, "depth", 0))
        return (ac, d)
    for n in sorted(candidates, key=_score, reverse=True):
        if n is None:
            continue
        bbox = getattr(getattr(n, "state", None), "bbox", None)
        bbox_key = tuple(bbox) if bbox is not None else None
        if bbox_key in seen:
            continue
        seen.add(bbox_key)
        out.append(n)
        if len(out) >= int(topR):
            break
    return out


# Per-cue override of anchor_max_union_ratio (large cues tolerate larger unions).
cue_anchor_max_union_ratio_map = {
    "body-hand": 0.98,
    "upper torso": 0.98,
    "torso": 0.98,
    "shoulders": 0.95,
    "arms": 0.95,
}


def get_routeb_v2_response(
    zoom_model,
    annotation,
    *,
    # ZoomEye search configs
    pop_limit,
    threshold_descrease,
    answering_confidence_threshold_upper: float,
    answering_confidence_threshold_lower: float,
    split_num: int = 4,
    T: int = 16,
    motion_win_frames: int = 16,
    motion_stride_frames: int = 2,
    logger=None,
    # ---------- Step1: cue-centric search ----------
    cue_proposal_topR: int = 3,              # proposals ranked per anchor search
    anchor_indices: list = [0, 7, 15],       # anchor frames on the sampled timeline
    anchor_keep_per_frame: int = 2,          # how many proposals kept per anchor frame for union
    anchor_max_union_ratio: float = 0.9,     # if union too big, fallback to root
    tree_patch_size: int = 224,              # smaller than 448 for finer localization
    cue_union_pad_ratio: float = 0.05,       # padding relative to bbox size
    cue_union_iou_thr: float = 0.2,
    cue_union_min_cluster: int = 2,
    # ---------- Step2: view rendering / text verbalizers ----------
    zoom_roi_scale: float = 1.0,
    zoom_roi_min_side: int = 32,
    vm_label_prior: float = 0.25,
    vm_labeldesc_prior: float = 0.75,
):
    '''
    RouteB v2 (training-free), video version.

      Step1 (cue-centric search): every visual cue required by the candidate labels is
          searched once with ZoomEye-style tree search on several anchor frames
          (each with a local temporal window); the per-anchor proposals are merged
          into one robust union box per cue (root fallback if the union is too large).

      Step2 (scoring): the global view (with a blank zoom placeholder, so that all
          views share the same prompt template) and every non-root cue view are scored
          against ALL candidate labels with dual (blank / frozen) calibration. Each
          label is verbalized as its name and as its short description, giving three
          text modes (label_only / desc_only / vm) from the same forward passes.

    Returns the per-view score packs for all text modes, the cue boxes (cue_stats),
    the temporal window and forward-pass counts.
    '''
    if logger is None:
        logger = logging.getLogger(__name__)

    ft_stage = {
        "routeb_start": _read_forward_times(zoom_model),
        "step1_search_total": 0,
        "step1_search_by_cue": {},
        "step1_search_by_anchor": {},   # cue -> {anchor_idx: delta}
        "step2_global_mc": 0,
        "step2_cue_mc_total": 0,
        "step2_cue_mc_by_cue": {},
    }

    LABEL_TO_CUES = IMIGUE_LABEL_TO_CUES
    LABEL_TO_VM_DESC = IMIGUE_LABEL_TO_SHORT_DESCRIPTION

    input_video = annotation["input_video"]
    question = annotation["question"]
    options = annotation["options"]

    # Clear only small, node-view caches (keep decode caches).
    try:
        zoom_model.clear_runtime_caches()
    except Exception:
        pass

    # ---- Temporal augmentation: motion window ----
    temporal_window = zoom_model.select_motion_window(
        input_video, win_frames=motion_win_frames, stride_frames=motion_stride_frames
    )
    logger.info("[T-AUG] temporal_window=%s", str(temporal_window))

    # Step1 searches on a local window of this many sampled frames around each anchor.
    Tsv = 12

    # --- Preload sampled frames once ---
    frames_np = zoom_model.load_video_uniform_T(input_video, T=T, temporal_window=temporal_window)  # (T,H,W,3)
    frames_pil_all = [Image.fromarray(frames_np[i]).convert("RGB") for i in range(frames_np.shape[0])]
    first_frame = frames_pil_all[0]
    W, H = first_frame.size

    # anchor indices normalize
    anchor_indices = sorted(set(max(0, min(int(T - 1), int(i))) for i in anchor_indices))
    logger.info(f"[ANCHOR] anchor_indices={anchor_indices}")

    # create temp images for anchors (ImageTree needs image_path)
    anchor_img_paths = {}
    for ai in anchor_indices:
        anchor_img_paths[ai] = _make_temp_image_for_tree(frames_pil_all[ai])

    # helper: local window positions on sampled timeline
    def _local_window_positions(center_idx: int, T_total: int, local_T: int):
        local_T = int(max(1, min(int(local_T), int(T_total))))
        if local_T >= int(T_total):
            return list(range(int(T_total)))
        half = local_T // 2
        start = int(center_idx) - int(half)
        end = start + local_T
        if start < 0:
            start = 0
            end = local_T
        if end > int(T_total):
            end = int(T_total)
            start = int(T_total) - local_T
        return list(range(start, end))

    _total_frames = None
    _raw_fps = None
    _idx_full = None
    try:
        _total_frames, _raw_fps = zoom_model._get_video_info_cached(input_video)
        _total_frames = int(_total_frames)
        _raw_fps = float(_raw_fps)
        if _total_frames > 0:
            if temporal_window is not None:
                tw_s, tw_e = int(temporal_window[0]), int(temporal_window[1])
                tw_s = max(0, min(tw_s, _total_frames - 1))
                tw_e = max(0, min(tw_e, _total_frames - 1))
                if tw_e < tw_s:
                    tw_s, tw_e = 0, _total_frames - 1
            else:
                tw_s, tw_e = 0, _total_frames - 1
            seg_n = int(tw_e - tw_s + 1)
            if seg_n <= 0:
                tw_s, tw_e = 0, _total_frames - 1
                seg_n = int(tw_e - tw_s + 1)
            # idx_full maps sampled positions -> raw frame indices *within* temporal window
            if seg_n >= int(T):
                _idx_full = np.linspace(tw_s, tw_e, int(T)).round().astype(np.int64)
            else:
                _idx_full = np.concatenate([
                    np.arange(tw_s, tw_e + 1, dtype=np.int64),
                    np.full(int(T) - seg_n, tw_e, dtype=np.int64),
                ])
        logger.info(f"[ROUTEB][Step1-MA]total_frames: {_total_frames} raw_fps: {_raw_fps} idx_full: {_idx_full}")
    except Exception:
        _total_frames, _raw_fps, _idx_full = None, None, None

    # ------------------------------------------------------------
    # Step1: cue-centric proposals, one search per unique cue (shared across labels)
    # ------------------------------------------------------------
    uniq_cues = []
    for label in options:
        for cue in (LABEL_TO_CUES.get(label, None) or []):
            if cue not in uniq_cues:
                uniq_cues.append(cue)

    cue_proposals_union = {}
    cue_stats = {}

    for cue in uniq_cues:
        cue_forward_total = 0
        ft_stage["step1_search_by_anchor"][str(cue)] = {}
        cq = _cue_search_question(cue)
        per_anchor_bboxes = {}
        per_anchor_stats = {}
        flat_bboxes = []
        for ai in anchor_indices:
            image_tree = ImageTree(
                image_path=anchor_img_paths[ai],
                patch_size=int(tree_patch_size),
                split_num=split_num,
                use_overlapping_patches=True,
                overlapping_ratio=0.25,
            )
            local_T = int(max(1, min(int(Tsv), int(T))))
            pos_list = _local_window_positions(ai, T_total=T, local_T=local_T)
            local_frames = [frames_pil_all[p] for p in pos_list]
            local_pil_key = _make_stable_local_pil_key(input_video, pos_list, local_T, anchor_idx=ai)

            # sampling fps of the local window (same rule as _compute_sample_fps_fixed_T)
            sample_fps_local = None
            if (_idx_full is not None) and (_raw_fps is not None) and (_raw_fps > 0):
                try:
                    raw_s = int(_idx_full[pos_list[0]])
                    raw_e = int(_idx_full[pos_list[-1]])
                    if raw_e < raw_s:
                        raw_s, raw_e = raw_e, raw_s
                    seg_frames = max(1, raw_e - raw_s + 1)
                    nframes_used = min(int(local_T), int(seg_frames))
                    sample_fps_local = float(nframes_used) / float(seg_frames) * float(_raw_fps)
                except Exception:
                    sample_fps_local = None

            _fta0 = _read_forward_times(zoom_model)
            candidates, num_pop, num_zoom_in, num_zoom_out = zoom_eye_search_type1(
                zoom_model=zoom_model,
                pop_limit=pop_limit,
                num_intervel=2,
                threshold_descrease=threshold_descrease,
                depth_limit=3,
                question=cq,
                visual_cue=cue,
                answering_confidence_threshold_lower=answering_confidence_threshold_lower,
                answering_confidence_threshold_upper=answering_confidence_threshold_upper,
                image_tree=image_tree,
                pil_frames=local_frames,
                pil_key=local_pil_key,
                sample_fps=sample_fps_local,
                root_anyres=False,
                logger=logger,
                stop_confidence_type="judge",
                priority_batch_size=8,
                priority_depth_latent_max=2,
            )
            _fta1 = _read_forward_times(zoom_model)
            anchor_fd = _forward_delta(_fta0, _fta1)
            ft_stage["step1_search_by_anchor"][str(cue)][str(ai)] = int(anchor_fd)
            cue_forward_total += int(anchor_fd)

            props = _pick_top_nodes_from_candidates(
                candidates,
                topR=int(cue_proposal_topR),
            )
            # keep only a few per anchor for union
            keep = props[:max(1, int(anchor_keep_per_frame))]

            per_anchor_bboxes[ai] = [
                getattr(getattr(n, "state", None), "bbox", None) for n in keep
            ]
            per_anchor_stats[ai] = dict(
                num_pop=int(num_pop),
                num_zoom_in=int(num_zoom_in),
                num_zoom_out=int(num_zoom_out),
                num_props=int(len(props)),
                num_keep=int(len(keep)),
            )
            for bb in per_anchor_bboxes[ai]:
                if bb is not None:
                    flat_bboxes.append(bb)

        ft_stage["step1_search_by_cue"][str(cue)] = int(cue_forward_total)
        ft_stage["step1_search_total"] += int(cue_forward_total)
        union_bbox = _robust_union_bboxes_xywh(
            flat_bboxes,
            W=W,
            H=H,
            pad_ratio=float(cue_union_pad_ratio),
            iou_cluster_thr=float(cue_union_iou_thr),
            min_cluster_size=int(cue_union_min_cluster),
        )
        union_ratio = _bbox_area_ratio(union_bbox, W=W, H=H)

        # fallback to root if union is too large or nothing found
        cue_thr = float(cue_anchor_max_union_ratio_map.get(str(cue), anchor_max_union_ratio))
        if (union_bbox is None) or (union_ratio >= cue_thr):
            union_node = _BBoxNode(bbox=None, is_root=True)
            used_root = True
        else:
            union_node = _BBoxNode(bbox=union_bbox, is_root=False)
            used_root = False

        cue_proposals_union[cue] = [union_node]
        cue_stats[cue] = dict(
            anchors=per_anchor_stats,
            union_bbox=union_bbox,
            union_ratio=float(union_ratio),
            used_root=bool(used_root),
        )

    logger.info(f"[ROUTEB][STEP1-MA]After zoom-search: {cue_stats}")

    # ------------------------------------------------------------
    # Step2: score ALL labels on the global view and on every non-root cue view.
    # Each call returns dual-calibrated (blank / frozen) losses for the three text modes.
    # ------------------------------------------------------------
    cand_label_indices = list(range(len(options)))
    cand_labels = [options[i] for i in cand_label_indices]

    step2_sample_fps = None
    try:
        step2_sample_fps = zoom_model._compute_sample_fps_fixed_T(input_video, T=T, temporal_window=temporal_window)
    except Exception:
        step2_sample_fps = None
    step2_pil_key = (
        str(input_video),
        int(T),
        None if temporal_window is None else (int(temporal_window[0]), int(temporal_window[1])),
    )

    def _almost_full_bbox(W, H, shrink=0.05):
        shrink = float(max(0.0, min(0.2, shrink)))
        x = 0.5 * shrink * float(W)
        y = 0.5 * shrink * float(H)
        w = (1.0 - shrink) * float(W)
        h = (1.0 - shrink) * float(H)
        return (x, y, w, h)

    # The global view uses the same two-video prompt as the cue views: an almost-full
    # box whose zoom view is blanked out (see _blank_zoom_video_views).
    _step2_full_bbox = _almost_full_bbox(W, H, shrink=0.05)
    _step2_baseline_nodes = [_BBoxNode(bbox=_step2_full_bbox, is_root=False)]

    def _step2_sanitize_nodes(nodes):
        ns = [n for n in (nodes or []) if n is not None]
        if any(not is_root_node(n) for n in ns):
            ns = [n for n in ns if not is_root_node(n)]
        if len(ns) == 0:
            return _step2_baseline_nodes[:]
        return ns

    def _step2_root_anyres(nodes_in):
        root_anyres = True
        root_wh = None
        for n in (nodes_in or []):
            if getattr(n, "is_root", False):
                bb = getattr(getattr(n, "state", None), "bbox", None)
                if bb is not None and len(bb) >= 4:
                    root_wh = (float(bb[2]), float(bb[3]))
                break

        def _is_full_bbox(bb, wh, tol=0.98):
            if bb is None or wh is None:
                return False
            W0, H0 = wh
            _, _, w0, h0 = bb
            return (float(w0) >= float(tol) * float(W0)) and (float(h0) >= float(tol) * float(H0))

        has_effective_zoom = False
        for n in (nodes_in or []):
            if getattr(n, "is_root", False):
                continue
            bb = getattr(getattr(n, "state", None), "bbox", None)
            if bb is None:
                continue
            if _is_full_bbox(bb, root_wh, tol=0.98):
                continue
            has_effective_zoom = True
            break
        if not has_effective_zoom:
            root_anyres = False
        return root_anyres

    def _render_step2_views(nodes):
        nodes_in = (nodes or [])
        root_anyres = _step2_root_anyres(nodes_in)
        return zoom_model.process_nodes_to_video_list_from_pil_frames_cached(
            nodes_in,
            frames_pil_all,
            pil_key=step2_pil_key,
            root_anyres=root_anyres,
            zoom_roi_scale=zoom_roi_scale,
            zoom_roi_min_side=zoom_roi_min_side,
            zoom_resize_to_input=True,
        )

    def _blank_zoom_video_views(video_views):
        rgb = (127, 127, 127)
        out = []
        for i, vid in enumerate(video_views or []):
            if i == 1 and vid is not None:
                blank = []
                for fr in vid:
                    try:
                        blank.append(Image.new("RGB", fr.size, rgb))
                    except Exception:
                        blank.append(Image.new("RGB", (224, 224), rgb))
                out.append(blank)
            else:
                out.append([fr.copy() for fr in (vid or [])])
        return out

    def _mc_infer_with_ft(nodes, *, video_views, cue_key: Optional[str] = None):
        _b = _read_forward_times(zoom_model)
        out = multiple_choices_inference_vm_multi_textmode(
            zoom_model=zoom_model,
            video_path=input_video,
            question=question,
            options=cand_labels,
            searched_nodes=(nodes or []),
            T=T,
            return_losses=True,
            calibrate=True,
            calibrate_mode="dual",
            frozen_ref="first",
            temporal_window=temporal_window,
            score_mode="nll_prefix_cache",
            nll_chunk_size=1,
            logger=logger,
            return_all_ranks=True,
            video_views=video_views,
            sample_fps_override=step2_sample_fps,
            label_to_desc=LABEL_TO_VM_DESC,
            vm_label_prior=vm_label_prior,
            vm_labeldesc_prior=vm_labeldesc_prior,
            require_desc=True,
        )
        _a = _read_forward_times(zoom_model)
        d = _forward_delta(_b, _a)

        if cue_key is None:
            ft_stage["step2_global_mc"] += int(d)
        else:
            k = str(cue_key)
            ft_stage["step2_cue_mc_total"] += int(d)
            ft_stage["step2_cue_mc_by_cue"][k] = int(ft_stage["step2_cue_mc_by_cue"].get(k, 0) + int(d))
        return out

    # ---- global view ----
    baseline_views = _render_step2_views(_step2_baseline_nodes)
    baseline_views = _blank_zoom_video_views(baseline_views)
    global_out = _mc_infer_with_ft(_step2_baseline_nodes, video_views=baseline_views, cue_key=None)
    step2_global_all_label_scores_by_text_mode = _format_text_mode_outputs_for_save(
        global_out,
        label_indices=cand_label_indices,
        labels=cand_labels,
    )

    # ---- cue views (cues that fell back to root are skipped) ----
    step2_per_cue_all_label_scores_by_text_mode = {}
    for cue in uniq_cues:
        if cue_stats.get(cue, {}).get("used_root", True):
            continue
        nodes = _step2_sanitize_nodes(cue_proposals_union.get(cue, []) or [])
        rendered_views = _render_step2_views(nodes)
        out = _mc_infer_with_ft(nodes, video_views=rendered_views, cue_key=cue)
        step2_per_cue_all_label_scores_by_text_mode[cue] = _format_text_mode_outputs_for_save(
            out,
            label_indices=cand_label_indices,
            labels=cand_labels,
        )

    ft_end = _read_forward_times(zoom_model)
    ft_stage["routeb_end"] = ft_end
    ft_stage["routeb_total"] = _forward_delta(ft_stage["routeb_start"], ft_end)
    logger.info("[FORWARD TIMES][STAGE] Total forward: %s", json.dumps(ft_stage, ensure_ascii=False))
    return {
        "temporal_window": temporal_window,
        "cue_stats": cue_stats,
        "step2_global_all_label_scores_by_text_mode": step2_global_all_label_scores_by_text_mode,
        "step2_per_cue_all_label_scores_by_text_mode": step2_per_cue_all_label_scores_by_text_mode,
        "forward_times_stage": ft_stage,
    }
