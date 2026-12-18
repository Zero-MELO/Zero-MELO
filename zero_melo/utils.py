# Adapted from ZoomEye (https://github.com/om-ai-lab/ZoomEye),
# Copyright 2024 Hangzhou Om AI Technology Ltd., Apache License 2.0.
# Modified for Zero-MELO, Copyright 2026 Chengyan Wang, Hanliang Xie, Yueyi Yang,
# Haoyu Chen. Licensed under the Apache License, Version 2.0; see LICENSE and NOTICE.
from copy import deepcopy

from PIL import Image


def expand2square(pil_img, background_color):
    """Pad `pil_img` to a square with `background_color`, keeping it centred.

    Returns (square_image, left, top), where (left, top) is the offset of the original
    image inside the square.
    """
    width, height = pil_img.size
    if width == height:
        return deepcopy(pil_img), 0, 0
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result, 0, (width - height) // 2
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result, (height - width) // 2, 0
