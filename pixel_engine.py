import gzip
import io
import json
import os
import subprocess
import tempfile
from typing import List, Tuple

import cv2
import numpy as np
import resvg_py
from PIL import Image, ImageSequence

try:
    import rlottie_python as rlottie
except Exception:
    rlottie = None


PALETTES = {
    "orig": None,
    "gb": [
        (15, 56, 15),
        (48, 98, 48),
        (139, 172, 15),
        (155, 188, 15),
    ],
    "pico8": [
        (0, 0, 0), (29, 43, 83), (126, 37, 83), (0, 135, 81),
        (171, 82, 54), (95, 87, 79), (194, 195, 199), (255, 241, 232),
        (255, 0, 77), (255, 163, 0), (255, 236, 39), (0, 228, 54),
        (41, 173, 255), (131, 118, 156), (255, 119, 168), (255, 204, 170),
    ],
    "nes": [
        (0, 0, 0), (252, 252, 252), (188, 188, 188), (124, 124, 124),
        (228, 0, 88), (248, 56, 0), (248, 120, 88), (252, 160, 68),
        (248, 184, 0), (184, 248, 24), (0, 168, 0), (0, 168, 68),
        (0, 136, 136), (0, 120, 248), (60, 188, 252), (104, 68, 252),
    ],
    "retro_red": [
        (20, 10, 15), (90, 20, 30), (185, 35, 45), (245, 95, 85), (255, 230, 220),
    ],
    "sepia": [
        (38, 24, 14), (92, 62, 36), (156, 114, 72), (212, 175, 128), (248, 232, 204),
    ],
    "1bit": [
        (15, 15, 20), (248, 248, 252),
    ],
}


def _remove_outer_white_only(rgba: np.ndarray, keep_white: bool = True) -> np.ndarray:
    """
    Если картинка уже имеет реальную прозрачность — не трогаем белый цвет внутри объекта вообще.
    Если прозрачности нет (сплошной фон) и keep_white=True — удаляем только внешний белый фон,
    связанный с краями изображения (floodFill), сохраняя все белые детали внутри персонажа.
    """
    out = rgba.copy()
    alpha = out[:, :, 3]
    has_transparency = np.any(alpha < 245)

    if has_transparency:
        return out

    if not keep_white:
        white_mask = (out[:, :, 0] >= 242) & (out[:, :, 1] >= 242) & (out[:, :, 2] >= 242)
        out[white_mask, 3] = 0
        return out

    h, w = out.shape[:2]
    rgb = out[:, :, :3]
    is_bg_candidate = ((rgb[:, :, 0] >= 240) & (rgb[:, :, 1] >= 240) & (rgb[:, :, 2] >= 240)).astype(np.uint8)

    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    visited = np.zeros((h, w), dtype=bool)

    seeds = []
    for x in range(w):
        if is_bg_candidate[0, x]:
            seeds.append((x, 0))
        if is_bg_candidate[h - 1, x]:
            seeds.append((x, h - 1))
    for y in range(h):
        if is_bg_candidate[y, 0]:
            seeds.append((0, y))
        if is_bg_candidate[y, w - 1]:
            seeds.append((w - 1, y))

    work_img = (is_bg_candidate * 255).copy()
    for sx, sy in seeds:
        if not visited[sy, sx]:
            cv2.floodFill(work_img, ff_mask, (sx, sy), 128, loDiff=5, upDiff=5, flags=8)
            visited |= (work_img == 128)

    out[visited, 3] = 0
    return out


def _extract_frames(file_bytes: bytes, orig_name: str) -> Tuple[List[np.ndarray], float]:
    low = orig_name.lower()
    head = file_bytes[:512].lstrip().lower()

    if low.endswith(".svg") or b"<svg" in head or head.startswith(b"<?xml"):
        png_bytes = resvg_py.svg_to_bytes(svg_string=file_bytes.decode("utf-8", errors="replace"), width=512, height=512)
        im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        return [np.array(im)], 2.0

    if (low.endswith(".tgs") or file_bytes[:2] == b"\x1f\x8b") and rlottie is not None:
        raw_json = gzip.decompress(file_bytes).decode("utf-8")
        anim = rlottie.LottieAnimation.from_data(raw_json)
        total = max(1, anim.lottie_animation_get_totalframe())
        fps = max(1.0, float(anim.lottie_animation_get_framerate() or 30.0))
        dur = min(3.0, max(0.8, total / fps))
        step = max(1, total // 24)
        frames = []
        for idx in range(0, total, step):
            buf = anim.lottie_animation_render(idx, width=256, height=256)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((256, 256, 4)).copy()
            frames.append(arr)
        return frames or [np.zeros((64, 64, 4), dtype=np.uint8)], dur

    if low.endswith((".mp4", ".webm", ".mov")):
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "in_vid" + os.path.splitext(low)[1])
            with open(in_path, "wb") as f:
                f.write(file_bytes)
            out_pattern = os.path.join(tmp, "f_%03d.png")
            subprocess.run(
                ["ffmpeg", "-y", "-i", in_path, "-vf", "fps=12,scale=256:-1:flags=lanczos", "-t", "3", out_pattern],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            files = sorted([os.path.join(tmp, x) for x in os.listdir(tmp) if x.startswith("f_")])
            if files:
                frames = [np.array(Image.open(p).convert("RGBA")) for p in files[:24]]
                return frames, max(0.8, len(frames) / 12.0)

    im = Image.open(io.BytesIO(file_bytes))
    frames = []
    durations = []
    for frame in ImageSequence.Iterator(im):
        frames.append(np.array(frame.convert("RGBA")))
        durations.append(frame.info.get("duration", 80))
        if len(frames) >= 24:
            break

    total_sec = sum(durations) / 1000.0 if len(frames) > 1 else 2.0
    total_sec = min(3.0, max(0.8, total_sec))
    return frames, total_sec


def _apply_palette(rgb: np.ndarray, palette_id: str, dither: bool) -> np.ndarray:
    pal = PALETTES.get(palette_id)
    if not pal:
        return rgb
    pal_arr = np.array(pal, dtype=np.float32)
    h, w, _ = rgb.shape
    work = rgb.astype(np.float32).copy()

    if not dither:
        flat = work.reshape(-1, 3)
        dists = np.sum((flat[:, None, :] - pal_arr[None, :, :]) ** 2, axis=2)
        nearest = pal_arr[np.argmin(dists, axis=1)]
        return nearest.reshape(h, w, 3).astype(np.uint8)

    for y in range(h):
        for x in range(w):
            old_p = work[y, x].copy()
            idx = int(np.argmin(np.sum((pal_arr - old_p) ** 2, axis=1)))
            new_p = pal_arr[idx]
            work[y, x] = new_p
            err = old_p - new_p
            if x + 1 < w:
                work[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < h:
                if x > 0:
                    work[y + 1, x - 1] += err * (3.0 / 16.0)
                work[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < w:
                    work[y + 1, x + 1] += err * (1.0 / 16.0)

    return np.clip(work, 0, 255).astype(np.uint8)


def _pixelate_frame(rgba: np.ndarray, grid_size: int, palette_id: str, dither: bool, outline: bool, keep_white: bool) -> np.ndarray:
    cleaned = _remove_outer_white_only(rgba, keep_white=keep_white)
    alpha = cleaned[:, :, 3]
    ys, xs = np.where(alpha >= 128)
    if len(xs) == 0:
        return np.zeros((grid_size, grid_size, 4), dtype=np.uint8)

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    cropped = cleaned[y1:y2, x1:x2]

    pad = 1 if outline else 0
    target_inner = max(4, grid_size - pad * 2)
    ch, cw = cropped.shape[:2]
    scale = target_inner / float(max(cw, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    # NEAREST сохраняет чёткие края и не размывает внутренние белые блики в полупрозрачность
    small = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_NEAREST)

    canvas = np.zeros((grid_size, grid_size, 4), dtype=np.uint8)
    ox = (grid_size - nw) // 2
    oy = (grid_size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small

    # Жёсткий порог альфы (никакого вырезания белого цвета)
    solid = canvas[:, :, 3] >= 128
    canvas[~solid] = 0
    canvas[solid, 3] = 255

    if palette_id != "orig":
        rgb_mapped = _apply_palette(canvas[:, :, :3], palette_id, dither)
        canvas[:, :, :3] = rgb_mapped
        canvas[~solid] = 0

    if outline:
        mask_u8 = solid.astype(np.uint8)
        kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        dilated = cv2.dilate(mask_u8, kernel, iterations=1)
        border = (dilated == 1) & (mask_u8 == 0)
        canvas[border] = [12, 12, 18, 255]

    return canvas


def _build_pixel_lottie(grids: List[np.ndarray], duration_sec: float) -> bytes:
    fps = 60
    total_frames = max(12, min(180, int(round(duration_sec * fps))))
    n_states = len(grids)
    grid_size = grids[0].shape[0]
    cell = 512.0 / float(grid_size)

    # Группируем по цветам на каждом кадре, чтобы уложиться в 64 КБ
    layers = []
    step_frames = max(1, total_frames // max(1, n_states))

    for st_idx, grid in enumerate(grids):
        ip = st_idx * step_frames
        op = total_frames if st_idx == n_states - 1 else (st_idx + 1) * step_frames

        color_rects = {}
        for r in range(grid_size):
            c = 0
            while c < grid_size:
                px = grid[r, c]
                if px[3] < 128:
                    c += 1
                    continue
                col_key = (int(px[0]), int(px[1]), int(px[2]))
                run = 1
                while c + run < grid_size:
                    nx = grid[r, c + run]
                    if nx[3] >= 128 and (int(nx[0]), int(nx[1]), int(nx[2])) == col_key:
                        run += 1
                    else:
                        break
                color_rects.setdefault(col_key, []).append((c, r, run))
                c += run

        shapes = []
        for (cr, cg, cb), rects in color_rects.items():
            group_items = []
            for cx, cy, run_w in rects:
                w_px = round(run_w * cell + 0.35, 2)
                h_px = round(cell + 0.35, 2)
                px_x = round((cx + run_w / 2.0) * cell, 2)
                px_y = round((cy + 0.5) * cell, 2)
                group_items.append({
                    "ty": "rc",
                    "d": 1,
                    "s": {"a": 0, "k": [w_px, h_px]},
                    "p": {"a": 0, "k": [px_x, px_y]},
                    "r": {"a": 0, "k": 0},
                })
            group_items.append({
                "ty": "fl",
                "c": {"a": 0, "k": [round(cr / 255.0, 4), round(cg / 255.0, 4), round(cb / 255.0, 4), 1]},
                "o": {"a": 0, "k": 100},
                "r": 1,
            })
            group_items.append({
                "ty": "tr",
                "p": {"a": 0, "k": [0, 0]},
                "a": {"a": 0, "k": [0, 0]},
                "s": {"a": 0, "k": [100, 100]},
                "r": {"a": 0, "k": 0},
                "o": {"a": 0, "k": 100},
            })
            shapes.append({"ty": "gr", "it": group_items})

        layers.append({
            "ddd": 0,
            "ind": st_idx + 1,
            "ty": 4,
            "nm": f"f_{st_idx}",
            "sr": 1,
            "ks": {
                "o": {"a": 0, "k": 100},
                "r": {"a": 0, "k": 0},
                "p": {"a": 0, "k": [0, 0, 0]},
                "a": {"a": 0, "k": [0, 0, 0]},
                "s": {"a": 0, "k": [100, 100, 100]},
            },
            "ao": 0,
            "shapes": shapes,
            "ip": ip,
            "op": op,
            "st": 0,
            "bm": 0,
        })

    lottie_obj = {
        "v": "5.7.4",
        "fr": fps,
        "ip": 0,
        "op": total_frames,
        "w": 512,
        "h": 512,
        "nm": "pixel_tgs",
        "ddd": 0,
        "assets": [],
        "layers": layers,
        "tgs": 1,
    }
    raw = json.dumps(lottie_obj, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw, compresslevel=9)


def convert_any_to_pixel_tgs(
    file_bytes: bytes,
    grid_size: int = 24,
    palette_id: str = "orig",
    dither: bool = False,
    outline: bool = False,
    speed: float = 1.0,
    orig_name: str = "image.png",
    keep_white: bool = True,
) -> Tuple[bytes, dict]:
    frames, dur = _extract_frames(file_bytes, orig_name)
    dur = max(0.6, min(3.0, dur / max(0.25, speed)))
    grids = [_pixelate_frame(f, grid_size, palette_id, dither, outline, keep_white) for f in frames]

    tgs = _build_pixel_lottie(grids, dur)
    # Если больше 64 КБ — уменьшаем число кадров, сохраняя качество пикселей
    while len(tgs) > 63 * 1024 and len(grids) > 1:
        grids = grids[::2]
        tgs = _build_pixel_lottie(grids, dur)

    return tgs, {"frames": len(grids), "grid": grid_size, "size_kb": round(len(tgs) / 1024.0, 1)}
