from PIL import Image, ImageDraw
import os
from typing import Union, Tuple


def add_white_grid(
    image_path: str,
    num: Union[int, Tuple[int, int]],
    line_width: int = 1,
    save_path: str = None,
) -> str:
  
    if isinstance(num, int):
        if num < 1:
            raise ValueError("None")
        rows = cols = num
    elif isinstance(num, (tuple, list)) and len(num) == 2:
        rows, cols = int(num[0]), int(num[1])
        if rows < 1 or cols < 1:
            raise ValueError("None")
    else:
        raise TypeError("None")

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    w, h = img.size
    row_step = h / rows
    col_step = w / cols

    for c in range(1, cols):
        x = int(round(c * col_step))
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255), width=line_width)

    for r in range(1, rows):
        y = int(round(r * row_step))
        draw.line([(0, y), (w, y)], fill=(255, 255, 255), width=line_width)

    if save_path is None:
        root, ext = os.path.splitext(image_path)
        save_path = f"{root}_grid{ext}"

    img.save(save_path)
    return save_path


if __name__ == "__main__":
    out1 = add_white_grid("ahph.jpg", num=4, line_width=4)


