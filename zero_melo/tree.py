# Adapted from ZoomEye (https://github.com/om-ai-lab/ZoomEye),
# Copyright 2024 Hangzhou Om AI Technology Ltd., Apache License 2.0.
# Modified for Zero-MELO, Copyright 2026 Chengyan Wang, Hanliang Xie, Yueyi Yang,
# Haoyu Chen. Licensed under the Apache License, Version 2.0; see LICENSE and NOTICE.
from PIL import Image
from typing import List, NamedTuple, Optional, Tuple


class ZoomState(NamedTuple):
    bbox: List[int]  # [x, y, w, h] in original image coordinates


class Node:
    def __init__(self, state: ZoomState, parent: "Optional[Node]" = None) -> None:
        # Search-time scores written by the zoom search.
        self.fast_confidence = None
        self.fast_confidence_details = {}
        self.answering_confidence = 0

        self.state = state
        self.parent = parent
        self.children: 'list[Node]' = []
        if parent is None:
            self.depth = 0
        else:
            self.depth = parent.depth + 1

    @property
    def is_leaf(self):
        return len(self.children) == 0

    @property
    def is_root(self):
        return self.depth == 0

    def add_child(self, child: 'Node'):
        self.children.append(child)


def is_terminal(node: Node, smallest_size: int) -> bool:
    now_w, now_h = node.state.bbox[2:]
    return max(now_w, now_h) < smallest_size


class ImageTree:
    """
    Spatial patch tree over one image: every node whose longer side is at least
    `patch_size` is split into 4 sub-patches (see split_4_subpatches), optionally
    overlapping by `overlapping_ratio`.
    """

    def __init__(self,
        image_path, patch_size, split_num,
        use_overlapping_patches: bool = False,
        overlapping_ratio: float = 0.0,
        ):
        with Image.open(image_path) as image_pil:
            width, height = image_pil.size
        self.patch_size = patch_size
        self.root = Node(ZoomState([0, 0, width, height]))
        self.max_depth = 0

        self.use_overlapping_patches = bool(use_overlapping_patches)
        self.overlapping_ratio = float(overlapping_ratio) if use_overlapping_patches else 0.0

        if split_num == 4:
            self.split_func = split_4_subpatches
        else:
            raise ValueError(f"Invalid split number: {split_num} (only 4 is supported)")

        self._build()

    def _build(self):
        self._build_recursive(self.root)

    def _build_recursive(self, node: Node):
        self.max_depth = max(self.max_depth, node.depth)
        if is_terminal(node, self.patch_size):
            return

        sub_patches, _, _ = get_sub_patches(
            node.state.bbox,
            *self.split_func(node.state.bbox),
            overlap_ratio=self.overlapping_ratio if self.use_overlapping_patches else 0.0,
            )
        for sub_patch in sub_patches:
            node.add_child(Node(
                state=ZoomState(bbox=sub_patch),
                parent=node,
            ))

        for child in node.children:
            self._build_recursive(child)


def get_sub_patches(
    current_patch_bbox: List[int],
    num_of_width_patches: int,
    num_of_height_patches: int,
    *,
    overlap_ratio: float = 0.0,
) -> Tuple[List[List[int]], int, int]:
    """
    Split `current_patch_bbox` ([x,y,w,h]) into a grid of sub-patches.

    overlap_ratio:
      - 0.0 => identical behavior to the original non-overlap implementation.
      - >0.0 => enlarge each cell bbox by `overlap_ratio * cell_size` (symmetric expansion),
               then clip to the parent bbox. Adjacent cells overlap by roughly
               `overlap_ratio * cell_size` along each axis.

    Returns:
      sub_patches: list of [x,y,w,h]
      width_stride, height_stride: base stride (non-overlap stride) for reference
    """
    x0, y0, W, H = current_patch_bbox
    num_w = int(num_of_width_patches)
    num_h = int(num_of_height_patches)
    if num_w <= 0 or num_h <= 0:
        return [], 0, 0

    # Keep EXACT legacy behavior when overlap_ratio <= 0
    if overlap_ratio is None or float(overlap_ratio) <= 1e-12:
        width_stride = int(W // num_w)
        height_stride = int(H // num_h)
        sub_patches = []
        for j in range(num_h):
            for i in range(num_w):
                sub_patch_width = W - i * width_stride if i == num_w - 1 else width_stride
                sub_patch_height = H - j * height_stride if j == num_h - 1 else height_stride
                sub_patch = [
                    x0 + i * width_stride,
                    y0 + j * height_stride,
                    sub_patch_width,
                    sub_patch_height,
                ]
                sub_patches.append(sub_patch)
        return sub_patches, width_stride, height_stride

    # Overlapping mode: use evenly-spaced edges, then expand each cell.
    r = float(max(0.0, overlap_ratio))
    # Clamp to <1.0 to avoid pathological expansion
    r = min(r, 0.95)

    # base strides (legacy definition for reporting)
    width_stride = int(W // num_w)
    height_stride = int(H // num_h)

    # robust edges (avoid accumulating int division error)
    x_edges = [x0 + int(round(i * W / num_w)) for i in range(num_w + 1)]
    y_edges = [y0 + int(round(j * H / num_h)) for j in range(num_h + 1)]
    x_edges[0], x_edges[-1] = x0, x0 + W
    y_edges[0], y_edges[-1] = y0, y0 + H

    sub_patches: List[List[int]] = []
    for j in range(num_h):
        for i in range(num_w):
            bx1, bx2 = x_edges[i], x_edges[i + 1]
            by1, by2 = y_edges[j], y_edges[j + 1]
            bw = max(1, bx2 - bx1)
            bh = max(1, by2 - by1)

            # symmetric expansion: overlap ~ r * cell_size
            ex = int(round(0.5 * r * bw))
            ey = int(round(0.5 * r * bh))

            x1 = max(x0, bx1 - ex)
            y1 = max(y0, by1 - ey)
            x2 = min(x0 + W, bx2 + ex)
            y2 = min(y0 + H, by2 + ey)

            # ensure valid
            if x2 <= x1:
                x2 = min(x0 + W, x1 + 1)
            if y2 <= y1:
                y2 = min(y0 + H, y1 + 1)

            sub_patches.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])

    return sub_patches, width_stride, height_stride


def split_4_subpatches(current_patch_bbox):
    hw_ratio = current_patch_bbox[3] / current_patch_bbox[2]
    if hw_ratio >= 2:
        return 1, 4
    elif hw_ratio <= 0.5:
        return 4, 1
    else:
        return 2, 2
