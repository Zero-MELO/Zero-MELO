# Adapted from ZoomEye (https://github.com/om-ai-lab/ZoomEye),
# Copyright 2024 Hangzhou Om AI Technology Ltd., Apache License 2.0.
# Modified for Zero-MELO, Copyright 2026 Chengyan Wang, Hanliang Xie, Yueyi Yang,
# Haoyu Chen. Licensed under the Apache License, Version 2.0; see LICENSE and NOTICE.
import torch
from typing import List, Optional, Tuple, Dict, Any
from PIL import Image, ImageDraw
import numpy as np
from decord import VideoReader, cpu
import cv2
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from zero_melo.tree import Node
from zero_melo.utils import expand2square
import copy
from copy import deepcopy
from collections import OrderedDict
import torch.nn.functional as F

BOX_COLOR = "red"


# ----------------------------
# Box helpers
# ----------------------------
def _xywh_to_xyxy(bbox):
    """(x,y,w,h) -> (x1,y1,x2,y2) float"""
    x, y, w, h = bbox
    x1 = float(x)
    y1 = float(y)
    x2 = x1 + float(w)
    y2 = y1 + float(h)
    return x1, y1, x2, y2


def _clip_xyxy(x1, y1, x2, y2, W, H):
    """clip to image bounds, enforce x2>x1, y2>y1"""
    W = float(W)
    H = float(H)
    x1 = max(0.0, min(x1, W - 1.0))
    y1 = max(0.0, min(y1, H - 1.0))
    x2 = max(x1 + 1.0, min(x2, W))
    y2 = max(y1 + 1.0, min(y2, H))
    return x1, y1, x2, y2


def _scale_xyxy_about_center(x1, y1, x2, y2, scale, W, H):
    """scale bbox around center, then clip"""
    if scale is None:
        scale = 1.0
    scale = float(scale)
    if abs(scale - 1.0) < 1e-6:
        return _clip_xyxy(x1, y1, x2, y2, W, H)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_w = 0.5 * (x2 - x1) * scale
    half_h = 0.5 * (y2 - y1) * scale
    return _clip_xyxy(cx - half_w, cy - half_h, cx + half_w, cy + half_h, W, H)


def _ensure_min_side_xyxy(x1, y1, x2, y2, min_side, W, H):
    """ensure bbox width/height >= min_side by expanding around center"""
    if min_side is None:
        return _clip_xyxy(x1, y1, x2, y2, W, H)
    min_side = float(min_side)

    w = float(x2 - x1)
    h = float(y2 - y1)
    if w >= min_side and h >= min_side:
        return _clip_xyxy(x1, y1, x2, y2, W, H)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    new_w = max(w, min_side)
    new_h = max(h, min_side)
    return _clip_xyxy(cx - 0.5 * new_w, cy - 0.5 * new_h, cx + 0.5 * new_w, cy + 0.5 * new_h, W, H)


def _union_xyxy(boxes_xyxy):
    """union of list[(x1,y1,x2,y2)]"""
    xs1 = [b[0] for b in boxes_xyxy]
    ys1 = [b[1] for b in boxes_xyxy]
    xs2 = [b[2] for b in boxes_xyxy]
    ys2 = [b[3] for b in boxes_xyxy]
    return (min(xs1), min(ys1), max(xs2), max(ys2))


def _draw_rect_xyxy(pil_img, bbox_xyxy, color="red", thickness=3):
    """draw rectangle on PIL image (in-place)"""
    x1, y1, x2, y2 = bbox_xyxy
    x1 = int(round(x1))
    y1 = int(round(y1))
    x2 = int(round(x2))
    y2 = int(round(y2))
    draw = ImageDraw.Draw(pil_img)
    for t in range(int(max(1, thickness))):
        draw.rectangle([x1 - t, y1 - t, x2 - 1 + t, y2 - 1 + t], outline=color)


class ZoomModelQwenVL:
    """
    Qwen2.5-VL wrapper used by Zero-MELO.

    Provides:
      - video decoding with a fixed number of frames T (optionally inside a temporal window)
        and motion-based temporal window selection;
      - rendering of [global] / [global, zoom] video views for spatial boxes;
      - Yes/No confidences (batched, with view / processor-tensor caches) for the zoom search;
      - per-option NLL scoring with prefix KV reuse and blank / frozen calibration for
        multiple-choice inference.

    `forward_times` counts model forward passes.
    """

    def __init__(self, model_path: str, device: str = "cuda:0", torch_dtype=torch.bfloat16, **kwargs) -> None:
        self.device = device
        self.dtype = torch_dtype
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.tokenizer = self.processor.tokenizer
        print("Tokenizer fast: ", self.tokenizer.is_fast)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            attn_implementation="flash_attention_2",
            device_map=self.device,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        max_pixels = kwargs.get("max_pixels", 12845056)
        min_pixels = kwargs.get("min_pixels", 3136)
        print("max_pixels:", max_pixels)
        print("min_pixels:", min_pixels)
        self.processor.image_processor.max_pixels = max_pixels
        self.processor.image_processor.min_pixels = min_pixels

        # We hard code the input size to 448x448 for QwenVL
        self.input_size = (448, 448)
        print("input size:", self.input_size)
        self.background_color = tuple(int(x*255) for x in self.processor.image_processor.image_mean)
        print("background color:", self.background_color)
        self.init_prompts()
        self.init_index_yes_no()

        # ---------------------------
        # Runtime caches (bounded)
        # ---------------------------
        self.video_cache_max_items = int(kwargs.get('video_cache_max_items', 8))
        self.view_cache_max_items = int(kwargs.get('view_cache_max_items', 16))
        self.visual_inputs_cache_max_items = int(kwargs.get('visual_inputs_cache_max_items', 64))
        # raw decoded frames (np.uint8, RGB)
        self._video_cache = OrderedDict()
        # rendered views: key -> video_list ([global] or [global, zoom])
        self._view_cache = OrderedDict()
        # processor-side cached video tensors (CPU): key -> {pixel_values_videos, video_grid_thw}
        self._visual_inputs_cache = OrderedDict()

        # video info cache for sample_fps computation: video_path -> (total_frames, raw_fps)
        self._video_info_cache = OrderedDict()
        self.video_info_cache_max_items = int(kwargs.get("video_info_cache_max_items", 64))
        self.forward_times = 0

    # ----------------------------
    # Temporal scale (sample_fps)
    # ----------------------------
    def _get_video_info_cached(self, video_path: str) -> Tuple[int, float]:
        """
        Returns (total_frames, raw_fps). Cached to avoid repeatedly opening videos.
        """
        if video_path in self._video_info_cache:
            v = self._video_info_cache.pop(video_path)
            self._video_info_cache[video_path] = v
            return v

        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = int(len(vr))
        raw_fps = float(vr.get_avg_fps() or 0.0)

        self._video_info_cache[video_path] = (total_frames, raw_fps)
        while len(self._video_info_cache) > self.video_info_cache_max_items:
            self._video_info_cache.popitem(last=False)

        return total_frames, raw_fps

    def _compute_sample_fps_fixed_T(self, video_path: str, T: int, temporal_window=None) -> float:
        """
        Official-consistent semantics for fixed-T input:
            sample_fps = (T / seg_frames) * raw_fps
        where seg_frames is the number of original frames covered by temporal_window (or full video).
        """
        total_frames, raw_fps = self._get_video_info_cached(video_path)
        if total_frames <= 0:
            return 2.0
        if not (raw_fps > 1e-6):
            # fallback if metadata is broken
            raw_fps = 25.0

        if temporal_window is None:
            seg_frames = total_frames
        else:
            s, e = int(temporal_window[0]), int(temporal_window[1])
            s = max(0, min(s, total_frames - 1))
            e = max(0, min(e, total_frames - 1))
            if e < s:
                s, e = 0, total_frames - 1
            seg_frames = max(1, e - s + 1)
        nframes_used = min(int(T), int(seg_frames))
        sample_fps = float(nframes_used) / float(seg_frames) * float(raw_fps)
        # guard
        if not (sample_fps > 0 and sample_fps < 1e4):
            sample_fps = 2.0
        return sample_fps

    def clear_runtime_caches(self):
        """Clear the per-clip view caches. Decoded-frame and video-info caches are kept."""
        self._view_cache.clear()
        self._visual_inputs_cache.clear()

    # ----------------------------
    # Cache helpers
    # ----------------------------
    def _lru_get(self, cache: OrderedDict, key):
        if key in cache:
            v = cache.pop(key)
            cache[key] = v
            return v
        return None

    def _lru_put(self, cache: OrderedDict, key, value, max_items: int):
        max_items = int(max_items)
        if max_items <= 0:
            return value
        if key in cache:
            try:
                cache.pop(key)
            except Exception:
                pass
        cache[key] = value
        while len(cache) > max_items:
            cache.popitem(last=False)
        return value

    def _normalize_bbox_key(self, node: Optional[Node]):
        try:
            bb = getattr(getattr(node, "state", None), "bbox", None)
            if bb is None:
                return None
            return tuple(float(x) for x in bb)
        except Exception:
            return None

    def _normalize_pil_key(self, pil_frames, pil_key=None):
        if pil_key is not None:
            return pil_key
        if pil_frames is None:
            return None
        try:
            return (
                "pil_frames",
                tuple(int(id(fr)) for fr in pil_frames),
                tuple((int(fr.size[0]), int(fr.size[1]), str(fr.mode)) for fr in pil_frames),
            )
        except Exception:
            return ("pil_frames_list", int(id(pil_frames)), int(len(pil_frames)))

    def _make_pil_view_cache_key(self, node: Optional[Node], pil_frames, *, root_anyres: bool = True, pil_key=None):
        pil_key = self._normalize_pil_key(pil_frames, pil_key=pil_key)
        bbox_key = self._normalize_bbox_key(node)
        num_frames = int(len(pil_frames)) if pil_frames is not None else 0
        return ("PIL", pil_key, num_frames, bool(root_anyres), bbox_key)

    def _prepare_conf_sample_from_pil_frames(self, node: Optional[Node], pil_frames, *, root_anyres: bool = True, pil_key=None) -> Dict[str, Any]:
        vkey = self._make_pil_view_cache_key(node, pil_frames, root_anyres=root_anyres, pil_key=pil_key)
        video_list = self._lru_get(self._view_cache, vkey)
        if video_list is None:
            video_list = self.process_nodes_to_video_list_from_pil_frames([node], pil_frames, root_anyres=root_anyres)
            self._lru_put(self._view_cache, vkey, video_list, self.view_cache_max_items)
        return {"video_list": video_list, "prompt_tag": self.get_prompt_tag(video_list), "view_cache_key": vkey}

    def _make_visual_inputs_cache_key(self, view_cache_key):
        return ("VISUAL_INPUTS", view_cache_key)

    def _get_video_processor_obj(self):
        vproc = getattr(self.processor, "video_processor", None)
        if vproc is not None:
            return vproc
        return getattr(self.processor, "image_processor", None)

    def _get_or_build_visual_inputs_cached(self, video_list, *, view_cache_key):
        cache_key = self._make_visual_inputs_cache_key(view_cache_key)
        cached = self._lru_get(self._visual_inputs_cache, cache_key)
        if cached is not None:
            return cached

        videos_inputs = None
        if getattr(self.processor, "video_processor", None) is not None:
            try:
                videos_inputs = self.processor.video_processor(
                    videos=video_list,
                    return_tensors="pt",
                    do_sample_frames=False,
                )
            except TypeError:
                videos_inputs = self.processor.video_processor(
                    video_list,
                    return_tensors="pt",
                    do_sample_frames=False,
                )

        if videos_inputs is None:
            # Backward-compatible fallback for older transformers stacks without a dedicated video processor.
            try:
                videos_inputs = self.processor.image_processor(
                    images=None,
                    videos=video_list,
                    return_tensors="pt",
                    do_sample_frames=False,
                )
            except TypeError:
                videos_inputs = self.processor.image_processor(video_list, return_tensors="pt")

        pixel_values_videos = videos_inputs.get("pixel_values_videos", None)
        video_grid_thw = videos_inputs.get("video_grid_thw", None)
        if pixel_values_videos is None or video_grid_thw is None:
            keys = list(videos_inputs.keys()) if hasattr(videos_inputs, "keys") else str(type(videos_inputs))
            raise KeyError(f"Missing video keys from cached visual preprocessing. got={keys}")

        payload = {
            "pixel_values_videos": pixel_values_videos.detach().cpu().contiguous(),
            "video_grid_thw": video_grid_thw.detach().cpu().contiguous(),
        }
        self._lru_put(self._visual_inputs_cache, cache_key, payload, self.visual_inputs_cache_max_items)
        return payload

    # ----------------------------
    # Yes/No confidence
    # ----------------------------
    def _build_confidence_qs(self, prompt_tag: str, confidence_type: str, input_ele) -> str:
        """Build a Yes/No question; `input_ele` is the full question text ("judge" confidence)."""
        if confidence_type != "judge":
            raise ValueError(f"Unsupported confidence_type={confidence_type!r}; only 'judge' is implemented.")
        q = str(input_ele).strip()
        if "Answer Yes or No" not in q:
            q = q.rstrip() + "\nAnswer Yes or No."
        return self.prompts[prompt_tag]["pre_information"] + q

    def _expand_prompt_with_video_grid(self, prompt: str, video_grid_thw) -> str:
        if video_grid_thw is None:
            return prompt
        if torch.is_tensor(video_grid_thw):
            grids = video_grid_thw.detach().cpu().tolist()
        else:
            grids = video_grid_thw
        text = str(prompt)
        video_token = getattr(self.processor, "video_token", "<|video_pad|>")
        vproc = self._get_video_processor_obj()
        merge_size = int(getattr(vproc, "merge_size", getattr(self.processor.image_processor, "merge_size", 2)))
        merge_length = max(1, merge_size * merge_size)
        idx = 0
        while video_token in text and idx < len(grids):
            g = grids[idx]
            if torch.is_tensor(g):
                g = g.detach().cpu().tolist()
            n_tokens = max(1, int((int(g[0]) * int(g[1]) * int(g[2])) // merge_length))
            text = text.replace(video_token, "<|placeholder|>" * n_tokens, 1)
            idx += 1
        text = text.replace("<|placeholder|>", video_token)
        return text

    def _tokenize_prompts_with_cached_video_grids(self, prompts: List[str], video_grid_list: List[torch.Tensor], *, padding_side: str = "left"):
        expanded_prompts = [self._expand_prompt_with_video_grid(prompt, grid) for prompt, grid in zip(prompts, video_grid_list)]
        old_padding_side = getattr(self.tokenizer, "padding_side", "right")
        try:
            self.tokenizer.padding_side = padding_side
            text_inputs = self.tokenizer(expanded_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        finally:
            self.tokenizer.padding_side = old_padding_side
        return text_inputs

    def _build_batched_model_inputs_from_cached_visuals(self, prompts: List[str], visual_payloads: List[Dict[str, torch.Tensor]], *, sample_fps: Optional[float] = None, padding_side: str = "left") -> Dict[str, Any]:
        if len(prompts) != len(visual_payloads):
            raise ValueError(f"prompts({len(prompts)}) != visual_payloads({len(visual_payloads)})")
        video_grid_list = [payload["video_grid_thw"] for payload in visual_payloads]
        text_inputs = self._tokenize_prompts_with_cached_video_grids(prompts, video_grid_list, padding_side=padding_side)
        pixel_chunks, grid_chunks, second_per_grid_ts = [], [], []
        sfps = float(sample_fps) if (sample_fps is not None) else 2.0
        if not (sfps > 0 and sfps < 1e4):
            sfps = 2.0
        vproc = self._get_video_processor_obj()
        temporal_patch = float(getattr(vproc, "temporal_patch_size", getattr(self.processor.image_processor, "temporal_patch_size", 2)))
        for payload in visual_payloads:
            pv = payload["pixel_values_videos"]
            vg = payload["video_grid_thw"]
            pixel_chunks.append(pv)
            grid_chunks.append(vg)
            second_per_grid_ts.extend([temporal_patch / sfps] * int(vg.shape[0]))
        model_inputs: Dict[str, Any] = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in text_inputs.items()}
        if len(pixel_chunks) > 0:
            model_inputs["pixel_values_videos"] = torch.cat(pixel_chunks, dim=0).to(self.device)
            model_inputs["video_grid_thw"] = torch.cat(grid_chunks, dim=0).to(self.device)
            model_inputs["second_per_grid_ts"] = torch.tensor(second_per_grid_ts, dtype=torch.float32, device=self.device)
        return model_inputs

    @torch.no_grad()
    def _run_batched_yesno_from_prepared_samples(self, samples: List[Dict[str, Any]], *, confidence_type: str, input_ele, sample_fps: Optional[float] = None, batch_size: int = 8) -> List[float]:
        """
        Yes/No confidence 2 * (p(Yes) - 0.5) in [-1, 1] for each prepared sample.
        Samples are grouped by prompt tag (global / zoom) and scored in left-padded batches
        from the last-token logits.
        """
        if samples is None or len(samples) == 0:
            return []
        bs = int(max(1, int(batch_size)))
        idx_by_tag: Dict[str, List[int]] = {}
        for i, sample in enumerate(samples):
            idx_by_tag.setdefault(sample["prompt_tag"], []).append(i)
        out: List[Optional[float]] = [None] * len(samples)
        for tag, idxs in idx_by_tag.items():
            qs = self._build_confidence_qs(tag, confidence_type, input_ele)
            prompt_text = self.get_prompt_from_qs(qs, response=None)
            for s in range(0, len(idxs), bs):
                chunk = idxs[s : s + bs]
                prompts = [prompt_text for _ in range(len(chunk))]
                visual_payloads = [self._get_or_build_visual_inputs_cached(samples[j]["video_list"], view_cache_key=samples[j]["view_cache_key"]) for j in chunk]
                model_inputs = self._build_batched_model_inputs_from_cached_visuals(prompts, visual_payloads, sample_fps=sample_fps, padding_side="left")
                attn = model_inputs.get("attention_mask", None)
                if attn is not None and (attn[:, -1] == 0).any():
                    raise RuntimeError("Right-padding detected or invalid last token; cannot use logits[:, -1] safely.")
                try:
                    outputs = self.model(**model_inputs, use_cache=False, logits_to_keep=1)
                except TypeError:
                    outputs = self.model(**model_inputs, use_cache=False)
                self.forward_times = self.forward_times + 1
                logits_yesno = outputs.logits[:, -1, [self.index_yes, self.index_no]]
                p_yes = torch.softmax(logits_yesno, dim=-1)[:, 0]
                conf = 2.0 * (p_yes - 0.5)
                conf_list = conf.detach().float().cpu().tolist()
                for k, j in enumerate(chunk):
                    out[j] = float(conf_list[k])
                del outputs, model_inputs, logits_yesno, p_yes, conf
        return [float(x) if (x is not None) else -1.0 for x in out]

    def init_index_yes_no(self):
        print("Yes:",self.tokenizer("Yes").input_ids)
        print("No:",self.tokenizer("No").input_ids)
        if len(self.tokenizer("Yes").input_ids) == 1 and len(self.tokenizer("No").input_ids) == 1:
            self.index_yes = self.tokenizer("Yes").input_ids[0]
            self.index_no = self.tokenizer("No").input_ids[0]
        else:
            assert len(self.tokenizer("Yes").input_ids) == 2 and len(self.tokenizer("No").input_ids) == 2
            self.index_yes = self.tokenizer("Yes").input_ids[1]
            self.index_no = self.tokenizer("No").input_ids[1]
        print("index_yes:", self.index_yes)
        print("index_no:", self.index_no)

    def init_prompts(self):
        # Visual preamble for one view ("global") or two views ("zoom": global view with the
        # focus box drawn in, followed by the zoomed-in crop).
        self.prompts = {
            "global":{
                "pre_information": "<video>\n",
            },
            "zoom":{
                "pre_information": f"<video>\nThis is the main video, and the section enclosed by the {BOX_COLOR} rectangle in each frame is the focus region.\n<video>\nThis is the zoomed-in view of the focus region.\n",
            },
        }

    def get_prompt_from_qs(self, qs, response=None):
        """Turn a "<video>\\n"-slotted question into a chat-template prompt (optionally with an assistant response)."""
        message = []
        message.append({"role": "user", "content": []})
        while "<video>\n" in qs:
            index = qs.find("<video>\n")
            if index == 0:
                message[0]["content"].append({"type": "video"})
                qs = qs[len("<video>\n"):]
            else:
                message[0]["content"].append({"type": "text", "text": qs[:index]})
                qs = qs[index:]
        if len(qs) > 0:
            message[0]["content"].append({"type": "text", "text": qs})
        if response is not None:
            message.append({"role": "assistant", "content": [{"type": "text", "text": response}]})
        texts = [self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True if response is None else False)]
        return texts[0]

    def resize_image(self, image_pil):
        img = deepcopy(image_pil)
        input_size = self.input_size[0]
        if img.width > img.height:
            img = img.resize((input_size, int(img.height * input_size / img.width)))
        else:
            img = img.resize((int(img.width * input_size / img.height), input_size))
        return img

    def get_prompt_tag(self, image_list):
        if len(image_list) == 1:
            prompt_tag = "global"
        elif len(image_list) == 2:
            prompt_tag = "zoom"
        else:
            raise ValueError
        return prompt_tag

    def get_original_image_with_color_bbox(self, square_image, left, top, image_pil):
        image_width, image_height = image_pil.size
        crop_coords = [left, top, left + image_width, top + image_height]
        cropped_image = square_image.crop(crop_coords)
        return cropped_image

    def _nodes_key(self, nodes):
        """Order-invariant nodes key based on bbox tuples."""
        if not nodes:
            return ()
        bbs = []
        for n in nodes:
            try:
                bb = getattr(getattr(n, "state", None), "bbox", None)
            except Exception:
                bb = None
            if bb is None:
                continue
            bbs.append(tuple(float(x) for x in bb))
        return tuple(sorted(bbs))

    # ----------------------------
    # Multiple-choice NLL scoring
    # ----------------------------
    def _compute_nll_losses_prefix_cache(
        self,
        *,
        qs: str,
        video_views,
        options: List[str],
        padding_side: str = "left",
        sample_fps: float = None,
        logger=None,
    ) -> torch.Tensor:
        """
        Exact per-option NLL scoring (mean over the answer tokens) with multimodal prefix
        prefill + KV reuse.

          - prefill the (qs, video_views) prefix exactly once;
          - for each option, score the first answer token from the prefix last-logit;
          - score the remaining answer tokens by reusing the cached prefix states.

        Returns a float32 CPU tensor of shape (len(options),).
        """
        if options is None or len(options) == 0:
            return torch.empty(0, dtype=torch.float32)

        if not isinstance(video_views, (list, tuple)):
            video_views = [video_views]
        video_views, _, _ = self._validate_video_views(qs, video_views, sample_fps=sample_fps)

        prefix_prompt_text = self.get_prompt_from_qs(qs, response=None)
        prefix_text_ids = self.tokenizer(
            prefix_prompt_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids[0]

        prefix_inputs = self.build_qwen_video_inputs(
            qs,
            video_views,
            response=None,
            padding_side=padding_side,
            sample_fps=sample_fps,
        )
        if logger is not None:
            logger.info("video_grid_thw: %s", prefix_inputs.get("video_grid_thw", None))
            logger.info("second_per_grid_ts: %s", prefix_inputs.get("second_per_grid_ts", None))

        prefix_len = int(prefix_inputs.input_ids.shape[1])
        prefix_attn = prefix_inputs.get("attention_mask", None)
        if prefix_attn is None:
            prefix_attn = torch.ones_like(prefix_inputs.input_ids, device=prefix_inputs.input_ids.device)
        prefix_attn = prefix_attn.to(prefix_inputs.input_ids.device)

        prefix_out = self.model(**prefix_inputs, use_cache=True, return_dict=True)
        self.forward_times += 1
        prefix_cache = getattr(prefix_out, "past_key_values", None)
        if prefix_cache is None:
            raise RuntimeError("Prefix-cache scoring requires model(..., use_cache=True) to return past_key_values.")

        prefix_first_logits = prefix_out.logits[:, -1, :].detach()
        device = prefix_inputs.input_ids.device
        can_crop_cache = hasattr(prefix_cache, "crop") and callable(getattr(prefix_cache, "crop"))

        def _get_suffix_ids(option_text: str) -> torch.LongTensor:
            full_prompt_text = self.get_prompt_from_qs(qs, response=option_text)
            full_text_ids = self.tokenizer(
                full_prompt_text,
                add_special_tokens=False,
                return_tensors="pt",
            ).input_ids[0]

            if (
                int(full_text_ids.numel()) >= int(prefix_text_ids.numel())
                and torch.equal(full_text_ids[: int(prefix_text_ids.numel())], prefix_text_ids)
            ):
                return full_text_ids[int(prefix_text_ids.numel()) :].to(dtype=torch.long)

            full_inputs = self.build_qwen_video_inputs(
                qs,
                video_views,
                response=option_text,
                padding_side=padding_side,
                sample_fps=sample_fps,
            )
            full_ids = full_inputs.input_ids[0]
            if int(full_ids.shape[0]) < int(prefix_len):
                raise RuntimeError(
                    f"prefix_len({prefix_len}) > full_len({int(full_ids.shape[0])}): prompt mismatch in prefix-cache mode"
                )
            return full_ids[int(prefix_len) :].detach().to(dtype=torch.long).cpu()

        suffix_list = [_get_suffix_ids(opt) for opt in options]
        losses = []

        for suffix_ids in suffix_list:
            n = int(suffix_ids.numel())
            if n <= 0:
                losses.append(torch.tensor(float("inf"), dtype=torch.float32))
                continue

            suffix_ids = suffix_ids.to(device)
            loss_sum = F.cross_entropy(prefix_first_logits.float(), suffix_ids[:1], reduction="sum")

            if n > 1:
                if can_crop_cache:
                    try:
                        prefix_cache.crop(prefix_len)
                        work_cache = prefix_cache
                    except Exception:
                        work_cache = copy.deepcopy(prefix_cache)
                        can_crop_cache = False
                else:
                    work_cache = copy.deepcopy(prefix_cache)

                suffix_in = suffix_ids[:-1].unsqueeze(0)  # teacher-forcing inputs: y1..y_{n-1}
                attn_tail = torch.cat(
                    [
                        prefix_attn,
                        torch.ones((1, n - 1), dtype=prefix_attn.dtype, device=device),
                    ],
                    dim=1,
                )
                cache_position = torch.arange(prefix_len, prefix_len + (n - 1), device=device)
                tail_out = self.model(
                    input_ids=suffix_in,
                    attention_mask=attn_tail,
                    past_key_values=work_cache,
                    use_cache=True,
                    return_dict=True,
                    cache_position=cache_position,
                )
                self.forward_times += 1
                tail_logits = tail_out.logits[0]  # positions correspond to predictions for y2..y_n
                tail_loss = F.cross_entropy(tail_logits.float(), suffix_ids[1:], reduction="sum")
                loss_sum = loss_sum + tail_loss

                updated_cache = getattr(tail_out, "past_key_values", None)
                if can_crop_cache and updated_cache is not None and hasattr(updated_cache, "crop"):
                    try:
                        updated_cache.crop(prefix_len)
                    except Exception:
                        pass

            losses.append((loss_sum / float(n)).detach().float().cpu())

        return torch.stack(losses, dim=0)

    @torch.inference_mode()
    def multiple_choices_inference(
        self,
        video_path,
        question,
        options,
        searched_nodes: List[Node] = None,
        T: int = 16,
        return_losses: bool = True,
        calibrate: bool = True,
        calibrate_mode="dual",
        frozen_ref="first",
        temporal_window=None,
        score_mode="nll_prefix_cache",
        return_all_ranks=True,
        logger=None,
        nll_chunk_size=1,
        video_views=None,
        sample_fps_override: Optional[float] = None,
    ):
        """
        Dual-calibrated per-option NLL scoring on pre-rendered video views.

        Every option is scored (mean answer-token NLL, prefix KV reuse) three times: on
        `video_views`, on blank views (every frame replaced by the background colour) and on
        frozen views (every frame replaced by the `frozen_ref` frame). Returns
        {"losses_video", "losses_blank", "losses_frozen", "dloss_blank", "dloss_frozen"}
        (lists aligned with `options`, dloss_x = losses_video - losses_x).

        video_views: [global] or [global, zoom], each a list of PIL frames.
        sample_fps_override: fps of the sampled frames; if None it is derived from
            (video_path, T, temporal_window).
        Only the configuration used in the paper is implemented (calibrate=True,
        calibrate_mode="dual", score_mode="nll_prefix_cache", return_all_ranks=True);
        searched_nodes, return_losses and nll_chunk_size are accepted for call-site
        compatibility and do not affect the result.
        """
        if not (
            calibrate
            and (calibrate_mode or "").lower() == "dual"
            and return_all_ranks
            and (score_mode or "").lower() == "nll_prefix_cache"
        ):
            raise ValueError(
                "Only calibrate=True, calibrate_mode='dual', score_mode='nll_prefix_cache', "
                "return_all_ranks=True is implemented."
            )

        video_list = video_views if isinstance(video_views, (list, tuple)) else [video_views]

        prompt_tag = self.get_prompt_tag(video_list)
        qs = self.prompts[prompt_tag]["pre_information"] + question

        if sample_fps_override is not None:
            sample_fps = float(sample_fps_override)
        elif video_path is not None:
            sample_fps = self._compute_sample_fps_fixed_T(video_path, T=T, temporal_window=temporal_window)
        else:
            sample_fps = 2.0

        def _blankify(vlist):
            out = []
            for vid in vlist:
                out.append([Image.new("RGB", fr.size, self.background_color) for fr in vid])
            return out

        def _frozenify(vlist, ref="middle"):
            out = []
            for vid in vlist:
                if len(vid) == 0:
                    out.append([])
                    continue
                if ref == "first":
                    k = 0
                elif ref == "last":
                    k = len(vid) - 1
                else:
                    k = len(vid) // 2
                ref_fr = vid[k]
                out.append([ref_fr.copy() for _ in range(len(vid))])
            return out

        def _compute_losses(vlist):
            return self._compute_nll_losses_prefix_cache(
                qs=qs,
                video_views=vlist,
                options=options,
                padding_side="left",
                sample_fps=sample_fps,
                logger=logger,
            )

        losses_video = _compute_losses(video_list)
        losses_blank = _compute_losses(_blankify(video_list))
        losses_frozen = _compute_losses(_frozenify(video_list, ref=frozen_ref))
        dloss_blank = losses_video - losses_blank
        dloss_frozen = losses_video - losses_frozen
        return {
            "losses_video": losses_video.detach().cpu().tolist(),
            "losses_blank": losses_blank.detach().cpu().tolist(),
            "losses_frozen": losses_frozen.detach().cpu().tolist(),
            "dloss_blank": dloss_blank.detach().cpu().tolist(),
            "dloss_frozen": dloss_frozen.detach().cpu().tolist(),
        }

    def build_qwen_video_inputs(
        self,
        qs: str,
        video_views,
        *,
        response: str = None,
        padding_side: str = "left",
        sample_fps: float = None,
    ):
        """
        Build inputs for Qwen2.5-VL with FIXED T frames already baked into video_views.
        Args:
            qs: prompt string containing N occurrences of "<video>\\n" (visual slots).
            video_views: list length N. Each item is a list of T PIL frames.
            response: optional assistant text (appended for option scoring).
        """
        if not isinstance(video_views, (list, tuple)):
            video_views = [video_views]
        video_views, slot_count, num_views = self._validate_video_views(qs, video_views, sample_fps=sample_fps)
        prompt = self.get_prompt_from_qs(qs, response=response)
        fps_view = None
        if sample_fps is not None:
            fps_view = [float(sample_fps)] * num_views
        proc_kwargs = dict(
            text=[prompt],
            videos=video_views,
            images=None,
            return_tensors="pt",
            padding=True,
            padding_side=padding_side,
            add_special_tokens=False,
            do_sample_frames=False,  # strict-T: no re-sampling of the given frames
        )
        if fps_view is not None:
            proc_kwargs["fps"] = fps_view
        model_inputs = self.processor(**proc_kwargs).to(self.device)
        return model_inputs

    # ----------------------------
    # Video decoding / temporal window
    # ----------------------------
    def load_video_uniform_T(self, video_path: str, T: int = 16, temporal_window=None):
        """
        Decode exactly T frames uniformly from [start, end] of temporal_window (whole video if None);
        a segment shorter than T is padded by repeating its last frame.
        Returns np.uint8 (T, H, W, 3) RGB. Cached (bounded, FIFO eviction).
        """
        tw_key = None
        if temporal_window is not None:
            tw_key = (int(temporal_window[0]), int(temporal_window[1]))
        key = (video_path, int(T), tw_key)
        if key in self._video_cache:
            return self._video_cache[key]

        vr = VideoReader(video_path, ctx=cpu(0))
        n = len(vr)
        if n <= 0:
            raise RuntimeError(f"Empty video: {video_path}")

        # clamp temporal window
        if temporal_window is not None:
            s, e = int(temporal_window[0]), int(temporal_window[1])
            s = max(0, min(s, n - 1))
            e = max(0, min(e, n - 1))
            if e < s:
                s, e = 0, n - 1
        else:
            s, e = 0, n - 1

        seg_n = (e - s + 1)
        if seg_n <= 0:
            s, e = 0, n - 1
            seg_n = n

        if seg_n >= T:
            idx = np.linspace(s, e, T).round().astype(np.int64)
        else:
            idx = np.concatenate([
                np.arange(s, e + 1, dtype=np.int64),
                np.full(T - seg_n, e, dtype=np.int64)
            ])

        frames = vr.get_batch(idx).asnumpy()  # (T,H,W,3), uint8, RGB

        if self.video_cache_max_items > 0:
            self._video_cache[key] = frames
            # evict
            while len(self._video_cache) > self.video_cache_max_items:
                self._video_cache.popitem(last=False)

        return frames

    def select_motion_window(
        self,
        video_path: str,
        *,
        win_frames: int = 32,
        stride_frames: int = 2,
    ):
        """
        Heuristic temporal augmentation:
          - decode all frames, convert to 64x64 grayscale;
          - per transition, compute Farneback optical flow, subtract the median (global) motion
            and take the 90th percentile of the flow magnitude as motion energy;
          - slide a window of win_frames (stride stride_frames) and pick the one with the
            largest summed energy.
        Return: (start_frame, end_frame) inclusive, or None if not applicable.
        """
        vr = VideoReader(video_path, ctx=cpu(0))
        n = len(vr)
        if n <= 2:
            return None

        m = n
        idx = np.linspace(0, n - 1, m).round().astype(np.int64)
        frames = vr.get_batch(idx).asnumpy()  # (m, H, W, 3) RGB

        # Downscale + grayscale
        small = []
        for fr in frames:
            g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
            g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
            small.append(g)
        small = np.stack(small, axis=0).astype(np.float32)  # (m,64,64)

        diff = []
        remove_global = True  # subtract the median flow to suppress global motion (camera shake)
        for t in range(m - 1):
            prev = small[t].astype(np.float32)
            nxt  = small[t+1].astype(np.float32)
            prev = np.ascontiguousarray(prev)
            nxt  = np.ascontiguousarray(nxt)
            flow = cv2.calcOpticalFlowFarneback(
                prev, nxt, None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )  # (64,64,2), float32

            fx = flow[..., 0]
            fy = flow[..., 1]

            if remove_global:
                fx = fx - np.median(fx)
                fy = fy - np.median(fy)

            mag = np.sqrt(fx * fx + fy * fy)
            diff.append(float(np.percentile(mag, 90)))

        diff = np.asarray(diff, dtype=np.float32)  # (m-1,)

        # Convert desired window/stride in "original frames" to "sample index" units
        ratio = max(1e-6, float(n) / float(m))
        win_s = max(4, int(round(float(win_frames) / ratio)))
        stride_s = max(1, int(round(float(stride_frames) / ratio)))
        win_s = min(win_s, m)

        best_s = 0
        best_val = -1e18
        # window in sample indices: [s, s+win_s)
        for s in range(0, max(1, m - win_s + 1), stride_s):
            e = min(m, s + win_s)
            # diff corresponds to transitions, use [s, e-1)
            val = float(diff[s:max(s, e - 1)].sum()) if e - s >= 2 else 0.0
            if val > best_val:
                best_val = val
                best_s = s

        s = best_s
        e = min(m - 1, s + win_s - 1)
        start_frame = int(idx[s])
        end_frame = int(idx[e])
        if end_frame <= start_frame:
            return None
        return (start_frame, end_frame)

    def _validate_video_views(self, qs: str, video_views, *, sample_fps: float = None):
        if not isinstance(video_views, (list, tuple)):
            video_views = [video_views]

        slot_count = qs.count("<video>\n")
        num_views = len(video_views)

        if slot_count != num_views:
            raise ValueError(f"[ALIGN] slot_count({slot_count}) != num_views({num_views}). qs={qs!r}")

        # Each view must be a non-empty list of frames.
        for i, v in enumerate(video_views):
            if not isinstance(v, (list, tuple)) or len(v) == 0:
                raise ValueError(f"[ALIGN] video_views[{i}] is empty / not list.")
        if sample_fps is not None and (not (sample_fps > 0 and sample_fps < 1e4)):
            raise ValueError(f"[ALIGN] bad sample_fps={sample_fps}")

        return video_views, slot_count, num_views

    # ----------------------------
    # Rendering / confidence on provided PIL frames (no video decode)
    # ----------------------------
    def process_nodes_to_video_list_from_pil_frames_cached(
        self,
        nodes,
        pil_frames: List[Image.Image],
        *,
        pil_key=None,
        root_anyres: bool = True,
        zoom_roi_scale: float = 1.0,
        zoom_roi_min_side: int = 32,
        zoom_resize_to_input: bool = True,
    ):
        """
        Cached wrapper around process_nodes_to_video_list_from_pil_frames.
        Reuses self._view_cache with a PIL-specific cache key so RouteB Step2 can reuse
        already-decoded frames and already-rendered cue/global views.
        """
        if pil_frames is None or len(pil_frames) == 0:
            raise ValueError("pil_frames is empty")

        if pil_key is None:
            pil_key = id(pil_frames)

        nk = self._nodes_key(nodes)
        zscale = float(round(float(zoom_roi_scale), 3))
        zmin = int(zoom_roi_min_side)
        zresize = bool(zoom_resize_to_input)
        key = (
            "PIL",
            pil_key,
            int(len(pil_frames)),
            bool(root_anyres),
            zscale,
            zmin,
            zresize,
            nk,
        )

        if self.view_cache_max_items > 0 and key in self._view_cache:
            v = self._view_cache.pop(key)
            self._view_cache[key] = v
            return v

        v = self.process_nodes_to_video_list_from_pil_frames(
            nodes,
            pil_frames,
            root_anyres=root_anyres,
            zoom_roi_scale=zscale,
            zoom_roi_min_side=zmin,
            zoom_resize_to_input=zresize,
        )

        if self.view_cache_max_items > 0:
            self._view_cache[key] = v
            while len(self._view_cache) > self.view_cache_max_items:
                self._view_cache.popitem(last=False)
        return v

    def process_nodes_to_video_list_from_pil_frames(
        self,
        nodes,
        pil_frames: List[Image.Image],
        *,
        root_anyres: bool = True,
        zoom_roi_scale: float = 1.0,
        zoom_roi_min_side: int = 32,
        zoom_resize_to_input: bool = True,
    ):
        """
        Render the video views for `nodes` from already-decoded PIL frames.

          - Root / full-frame / bbox-less nodes are ignored. If no node remains, a single
            global view is returned ([frames] if root_anyres, else frames resized to 448).
          - Otherwise each node box is scaled by zoom_roi_scale and grown to at least
            zoom_roi_min_side; the union box is drawn on the frames (global view, resized to
            448) and cropped, padded to square and resized to 448x448 (zoom view).
            Returns [global_vid, zoom_vid].
        """
        if pil_frames is None or len(pil_frames) == 0:
            raise ValueError("pil_frames is empty")

        # Ensure RGB
        _frames = []
        for fr in pil_frames:
            _frames.append(fr.convert("RGB") if fr.mode != "RGB" else fr)
        pil_frames = _frames

        W, H = pil_frames[0].size

        def _is_root(n):
            if hasattr(n, "is_root"):
                return bool(n.is_root)
            return getattr(n, "depth", 1) == 0

        def _is_full(n, tol=0.98):
            bb = getattr(getattr(n, "state", None), "bbox", None)
            if bb is None:
                return True
            x, y, w, h = bb
            return (float(w) >= tol * float(W)) and (float(h) >= tol * float(H))

        nodes_in = nodes or []
        kept = []
        for n in nodes_in:
            bb = getattr(getattr(n, "state", None), "bbox", None)
            if _is_root(n):
                continue
            if bb is None:
                continue
            if _is_full(n):
                continue
            kept.append(n)
        nodes = kept

        if len(nodes) == 0:
            if root_anyres:
                return [pil_frames]
            else:
                return [[self.resize_image(fr) for fr in pil_frames]]

        roi_xyxy = []
        for n in nodes:
            bb = n.state.bbox
            x1, y1, x2, y2 = _xywh_to_xyxy(bb)
            x1, y1, x2, y2 = _scale_xyxy_about_center(x1, y1, x2, y2, zoom_roi_scale, W, H)
            x1, y1, x2, y2 = _ensure_min_side_xyxy(x1, y1, x2, y2, zoom_roi_min_side, W, H)
            roi_xyxy.append((x1, y1, x2, y2))

        union_roi = _union_xyxy(roi_xyxy)
        ux1, uy1, ux2, uy2 = _clip_xyxy(*union_roi, W, H)

        # global view: draw the union box on the square-padded frame, crop back, resize
        global_vid = []
        for fr in pil_frames:
            square_img, left, top = expand2square(fr, self.background_color)
            thickness = max(1, square_img.width // 160)
            _draw_rect_xyxy(
                square_img,
                (ux1 + float(left), uy1 + float(top), ux2 + float(left), uy2 + float(top)),
                color=BOX_COLOR,
                thickness=thickness
            )
            original_with_bbox = self.get_original_image_with_color_bbox(square_img, left, top, fr)
            global_vid.append(self.resize_image(original_with_bbox))

        # zoom view: union crop -> square -> resize
        zoom_vid = []
        for fr in pil_frames:
            c = fr.crop((int(round(ux1)), int(round(uy1)), int(round(ux2)), int(round(uy2))))
            sq, _, _ = expand2square(c, self.background_color)
            if zoom_resize_to_input:
                sq = sq.resize((self.input_size[0], self.input_size[0]), resample=Image.BICUBIC)
            zoom_vid.append(sq)
        return [global_vid, zoom_vid]

    @torch.no_grad()
    def get_confidence_value_from_pil_frames(
        self,
        node: Node,
        pil_frames: List[Image.Image],
        *,
        confidence_type: str,
        input_ele,
        sample_fps: Optional[float] = None,
        root_anyres: bool = True,
        pil_key=None,
        logger=None,
    ):
        """
        Yes/No confidence for one node on caller-provided decoded PIL frames.

        pil_key:
            Optional identifier of the frame window (e.g., tuple(window_positions)).
            If None, a stable key derived from frame object ids will be used.
        logger: accepted for call-site compatibility; unused.
        """
        sample = self._prepare_conf_sample_from_pil_frames(node, pil_frames, root_anyres=root_anyres, pil_key=pil_key)
        confs = self._run_batched_yesno_from_prepared_samples([sample], confidence_type=confidence_type, input_ele=input_ele, sample_fps=sample_fps, batch_size=1)
        return float(confs[0])

    @torch.no_grad()
    def get_confidence_values_from_pil_frames_batch(
        self,
        nodes: List[Node],
        pil_frames: List[Image.Image],
        *,
        confidence_type: str,
        input_ele,
        sample_fps: Optional[float] = None,
        root_anyres: bool = True,
        pil_key=None,
        batch_size: int = 8,
        logger=None,
    ) -> List[float]:
        """
        Batched version of get_confidence_value_from_pil_frames(...).

        - groups by prompt_tag (global/zoom)
        - reuses self._view_cache for video_list rendering
        - reuses self._visual_inputs_cache for processor-side video tensors
        - uses logits_to_keep=1 (if supported)
        - returns confidences aligned with `nodes`
        """
        if nodes is None or len(nodes) == 0:
            return []
        normalized_pil_key = self._normalize_pil_key(pil_frames, pil_key=pil_key)
        samples: List[Dict[str, Any]] = [self._prepare_conf_sample_from_pil_frames(n, pil_frames, root_anyres=root_anyres, pil_key=normalized_pil_key) for n in nodes]
        return self._run_batched_yesno_from_prepared_samples(samples, confidence_type=confidence_type, input_ele=input_ele, sample_fps=sample_fps, batch_size=batch_size)
