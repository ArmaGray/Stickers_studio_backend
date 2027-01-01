import asyncio
import gc
import gzip
import io
import json
import logging
import os
import random
import re
import string
import zipfile
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import aiohttp
import cv2
import numpy as np
import resvg_py
from aiohttp import web
from aiogram import Bot, Dispatcher, Router
from aiogram.exceptions import TelegramRetryAfter
from aiogram.filters import CommandStart
from aiogram.types import (
    BufferedInputFile,
    InputSticker,
    MenuButtonWebApp,
    Message,
    WebAppInfo,
)
from PIL import Image

from crop_engine import crop_media_to_512
from pixel_engine import convert_any_to_pixel_tgs
from vectorizer import extract_animation_frames, generate_tgs
from parsers import (
    HEADERS,
    adapt_file_for_tg,
    detect_platform,
    extract_media_urls,
    fetch_kakao_pack,
    fetch_line_pack,
    fetch_telegram_pack,
    fetch_vk_pack,
    fetch_with_playwright,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
MINIAPP_URL = os.getenv("MINIAPP_URL", "").strip()
PORT = int(os.getenv("PORT", "10000"))

ALLOWED_USERS = {473133388, 6829293240}
env_users = os.getenv("ALLOWED_USERS", "").strip()
if env_users:
    for uid in env_users.split(","):
        if uid.strip().isdigit():
            ALLOWED_USERS.add(int(uid.strip()))

SUPPORTED_CROP_EXTS = (".tgs", ".json", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".webm", ".mp4", ".mov")
PACK_URL_RE = re.compile(r"(?:t\.me|telegram\.me)/(?:addstickers|addemoji)/([A-Za-z0-9_]+)", re.I)

HEAVY_SEMAPHORE = asyncio.Semaphore(1)
BOT_USERNAME_CACHE = None

DEFAULT_EMOJIS = [
    "😀", "😃", "😄", "😁", "😆", "😅", "🤣", "😂", "🙂", "😉",
    "😊", "😇", "🥰", "😍", "🤩", "😘", "😋", "😛", "😜", "🤪",
    "🤗", "🤭", "🤔", "🤨", "😐", "😏", "😒", "🙄", "😬", "😌",
    "😔", "😪", "😴", "😷", "🥵", "🥶", "🥴", "😵", "🤯", "🤠",
    "🥳", "😎", "🤓", "🧐", "😕", "😮", "😲", "😳", "🥺", "😢",
    "😭", "😱", "😩", "😤", "😡", "🤬", "😈", "💀", "💩", "🤡",
    "👻", "👽", "👾", "🤖", "😺", "😻", "❤️", "🧡", "💛", "💚",
    "💙", "💜", "🖤", "🤍", "💔", "💕", "💖", "🔥", "✨", "⭐",
    "🌟", "💫", "💥", "🎉", "🎊", "🎈", "🎁", "🏆", "👍", "👎",
    "👏", "🙌", "🤝", "🙏", "✌️", "🤞", "🤟", "🤘", "👌", "💪",
]

bot = Bot(token=BOT_TOKEN) if BOT_TOKEN else None
dp = Dispatcher()
router = Router()
dp.include_router(router)


def rasterize_svg_local(file_bytes: bytes) -> bytes:
    head = file_bytes[:512].lstrip().lower()
    if b"<svg" in head or head.startswith(b"<?xml"):
        svg_str = file_bytes.decode("utf-8", errors="replace")
        return resvg_py.svg_to_bytes(svg_string=svg_str, width=512, height=512)
    return file_bytes


async def get_bot_username() -> str:
    global BOT_USERNAME_CACHE
    if BOT_USERNAME_CACHE:
        return BOT_USERNAME_CACHE
    me = await bot.get_me()
    BOT_USERNAME_CACHE = me.username
    return BOT_USERNAME_CACHE


async def safe_tg_call(coro_factory, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except TelegramRetryAfter as e:
            await asyncio.sleep(float(e.retry_after) + 1.5)
        except Exception:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(1.5 * (attempt + 1))


def check_user_allowed(uid_raw) -> Optional[int]:
    try:
        uid = int(str(uid_raw).strip())
        return uid if uid in ALLOWED_USERS else None
    except Exception:
        return None


def crop_media_with_svg_support(file_bytes: bytes, orig_name: str) -> Tuple[str, bytes, str]:
    ext = os.path.splitext(orig_name)[1].lower()
    stem = os.path.splitext(os.path.basename(orig_name))[0] or "sticker"
    if ext == ".svg" or b"<svg" in file_bytes[:512].lower():
        svg_str = file_bytes.decode("utf-8", errors="replace")
        png_rendered = resvg_py.svg_to_bytes(svg_string=svg_str, width=512, height=512)
        return crop_media_to_512(png_rendered, f"{stem}.png")
    return crop_media_to_512(file_bytes, orig_name)


def trim_and_fit_512_sheet(rgba_array: np.ndarray, enforce_limit_512kb: bool = False) -> Optional[bytes]:
    if rgba_array.size == 0 or rgba_array.shape[2] < 4:
        return None
    alpha = rgba_array[:, :, 3]
    mask = alpha >= 15
    if not np.any(mask):
        return None
    ys, xs = np.where(mask)
    cropped = rgba_array[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1].copy()
    cropped[cropped[:, :, 3] < 15] = 0
    h, w = cropped.shape[:2]
    if h == 0 or w == 0:
        return None
    scale = 512.0 / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(cropped, (nw, nh), interpolation=interp)
    canvas = np.zeros((512, 512, 4), dtype=np.uint8)
    ox, oy = (512 - nw) // 2, (512 - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    bgra = cv2.cvtColor(canvas, cv2.COLOR_RGBA2BGRA)
    ok, enc = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        return None
    data = enc.tobytes()
    if enforce_limit_512kb and len(data) > 500 * 1024:
        ok9, enc9 = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if ok9:
            data = enc9.tobytes()
    return data


def slice_sheet_sync(raw_bytes: bytes, cols: int, rows: int, enforce_512kb: bool = False) -> List[bytes]:
    target_count = cols * rows
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgra = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if bgra is None or bgra.ndim < 3 or bgra.shape[2] < 4:
        rgba = np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGBA"))
    else:
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)

    img_h, img_w = rgba.shape[:2]
    binary_mask = (rgba[:, :, 3] >= 15).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    components = []
    for lid in range(1, num_labels):
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if area < 15:
            continue
        x, y = int(stats[lid, cv2.CC_STAT_LEFT]), int(stats[lid, cv2.CC_STAT_TOP])
        w, h = int(stats[lid, cv2.CC_STAT_WIDTH]), int(stats[lid, cv2.CC_STAT_HEIGHT])
        components.append((area, x, y, w, h, x + w / 2.0, y + h / 2.0, lid))

    components.sort(key=lambda it: it[0], reverse=True)
    selected = components[:target_count]
    if selected:
        row_h = img_h / max(1, rows)
        selected.sort(key=lambda c: (int(c[6] // row_h), c[5]))

    results = []
    for _, x, y, w, h, _, _, lid in selected:
        obj = np.zeros((h, w, 4), dtype=np.uint8)
        sub = labels[y:y + h, x:x + w] == lid
        obj[sub] = rgba[y:y + h, x:x + w][sub]
        out = trim_and_fit_512_sheet(obj, enforce_512kb)
        if out:
            results.append(out)

    if len(results) < target_count:
        results = []
        for r in range(rows):
            y1, y2 = int(round(r * img_h / rows)), int(round((r + 1) * img_h / rows))
            for c in range(cols):
                x1, x2 = int(round(c * img_w / cols)), int(round((c + 1) * img_w / cols))
                out = trim_and_fit_512_sheet(rgba[y1:y2, x1:x2], enforce_512kb)
                if out:
                    results.append(out)
    return results


async def create_telegram_packs(
    uid: int,
    items: List[Tuple[str, bytes, str]],
    base_title: str,
    is_emoji: bool,
) -> List[dict]:
    sticker_type = "custom_emoji" if is_emoji else "regular"
    pack_limit = 200 if is_emoji else 120
    bot_username = await get_bot_username()
    created = []
    cur_name, cur_title, cur_count, part = None, None, 0, 1
    link_base = "https://t.me/addemoji/" if is_emoji else "https://t.me/addstickers/"

    for idx, (fname, fbytes, fmt) in enumerate(items):
        emo = DEFAULT_EMOJIS[idx % len(DEFAULT_EMOJIS)] if is_emoji else "✨"
        inp = InputSticker(sticker=BufferedInputFile(fbytes, filename=fname), emoji_list=[emo], format=fmt)

        if cur_name is None or cur_count >= pack_limit:
            if cur_name is not None:
                created.append({"title": cur_title, "url": f"{link_base}{cur_name}", "count": cur_count})
                part += 1

            suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
            pref = "em" if is_emoji else "st"
            cur_name = f"{pref}_{suffix}_p{part}_by_{bot_username}"
            raw_t = base_title if part == 1 else f"{base_title} #{part}"
            cur_title = f"{raw_t} (@{bot_username})"[:64]

            await safe_tg_call(
                lambda s=inp, pn=cur_name, pt=cur_title: bot.create_new_sticker_set(
                    user_id=uid, name=pn, title=pt, stickers=[s], sticker_type=sticker_type
                )
            )
            cur_count = 1
        else:
            await safe_tg_call(
                lambda s=inp, pn=cur_name: bot.add_sticker_to_set(user_id=uid, name=pn, sticker=s)
            )
            cur_count += 1
            await asyncio.sleep(0.25)

    if cur_name is not None and cur_count > 0:
        created.append({"title": cur_title, "url": f"{link_base}{cur_name}", "count": cur_count})
    return created


async def send_zip_or_single_to_chat(uid: int, items: List[Tuple[str, bytes, str]], zip_name: str, caption: str):
    if len(items) == 1:
        fname, fbytes, _ = items[0]
        await safe_tg_call(
            lambda: bot.send_document(
                chat_id=uid,
                document=BufferedInputFile(fbytes, filename=fname),
                caption=caption,
            )
        )
        return

    chunk_size = 45 * 1024 * 1024
    part_idx = 1
    cur_buf = io.BytesIO()
    cur_zf = zipfile.ZipFile(cur_buf, "w", zipfile.ZIP_STORED)
    cur_bytes = 0

    for fname, fbytes, _ in items:
        if cur_bytes > 0 and cur_bytes + len(fbytes) > chunk_size:
            cur_zf.close()
            out_name = zip_name if part_idx == 1 else zip_name.replace(".zip", f"_part{part_idx}.zip")
            await safe_tg_call(
                lambda b=cur_buf.getvalue(), n=out_name: bot.send_document(
                    chat_id=uid,
                    document=BufferedInputFile(b, filename=n),
                    caption=f"{caption} (часть {part_idx})",
                )
            )
            part_idx += 1
            cur_buf = io.BytesIO()
            cur_zf = zipfile.ZipFile(cur_buf, "w", zipfile.ZIP_STORED)
            cur_bytes = 0

        cur_zf.writestr(fname, fbytes)
        cur_bytes += len(fbytes)

    cur_zf.close()
    if cur_bytes > 0:
        out_name = zip_name if part_idx == 1 else zip_name.replace(".zip", f"_part{part_idx}.zip")
        await safe_tg_call(
            lambda b=cur_buf.getvalue(), n=out_name: bot.send_document(
                chat_id=uid,
                document=BufferedInputFile(b, filename=n),
                caption=caption,
            )
        )


@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        resp = web.Response(status=204)
    else:
        try:
            resp = await handler(request)
        except web.HTTPException as ex:
            resp = ex
        except Exception as e:
            logger.exception("API Error")
            resp = web.json_response({"ok": False, "error": str(e)}, status=500)

    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-User-Id"
    return resp


async def api_health(request: web.Request):
    return web.json_response({"ok": True, "status": "online"})


async def serve_miniapp(request: web.Request):
    if os.path.exists("index.html"):
        return web.FileResponse("index.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})
    return web.json_response({"ok": True, "status": "online"})


# --- Фоновые воркеры ---

async def bg_crop_worker(uid: int, action: str, pack_url: str, title: str, file_name: str, file_bytes: Optional[bytes]):
    async with HEAVY_SEMAPHORE:
        try:
            loop = asyncio.get_running_loop()
            processed_items: List[Tuple[str, bytes, str]] = []

            if pack_url:
                m = PACK_URL_RE.search(pack_url)
                if not m:
                    await bot.send_message(uid, "❌ Неверная ссылка на набор Telegram.")
                    return
                st_set = await safe_tg_call(lambda: bot.get_sticker_set(name=m.group(1)))
                if title == "Sticker Pack 512" and st_set.title:
                    title = st_set.title
                for idx, stk in enumerate(st_set.stickers, 1):
                    ext = ".tgs" if stk.is_animated else (".webm" if stk.is_video else ".webp")
                    tg_f = await safe_tg_call(lambda: bot.get_file(stk.file_id))
                    buf = io.BytesIO()
                    await safe_tg_call(lambda: bot.download_file(tg_f.file_path, destination=buf))
                    out_n, out_b, fmt = await loop.run_in_executor(
                        None, crop_media_with_svg_support, buf.getvalue(), f"{idx:03d}_{m.group(1)}{ext}"
                    )
                    processed_items.append((out_n, out_b, fmt))
                    gc.collect()
            elif file_bytes:
                if file_name.lower().endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
                        entries = sorted([
                            n for n in zf.namelist()
                            if not n.endswith("/") and "__MACOSX" not in n
                            and not os.path.basename(n).startswith(".")
                            and n.lower().endswith(SUPPORTED_CROP_EXTS)
                        ])
                        for idx, en in enumerate(entries, 1):
                            raw = zf.read(en)
                            out_n, out_b, fmt = await loop.run_in_executor(
                                None, crop_media_with_svg_support, raw, f"{idx:03d}_{os.path.basename(en)}"
                            )
                            processed_items.append((out_n, out_b, fmt))
                            gc.collect()
                else:
                    out_n, out_b, fmt = await loop.run_in_executor(
                        None, crop_media_with_svg_support, file_bytes, file_name
                    )
                    processed_items.append((out_n, out_b, fmt))

            if not processed_items:
                await bot.send_message(uid, "❌ Не удалось найти поддерживаемые файлы для обработки.")
                return

            if action == "single_sticker":
                fname, fbytes, _ = processed_items[0]
                await safe_tg_call(
                    lambda: bot.send_sticker(
                        chat_id=uid,
                        sticker=BufferedInputFile(fbytes, filename=fname),
                    )
                )
            elif action in ("sticker", "emoji"):
                packs = await create_telegram_packs(uid, processed_items, title, is_emoji=(action == "emoji"))
                lines = [f"✅ Готово! Создано наборов: <b>{len(packs)}</b>"]
                for p in packs:
                    lines.append(f"• <a href=\"{p['url']}\">{p['title']}</a> ({p['count']} шт.)")
                await bot.send_message(uid, "\n".join(lines), parse_mode="HTML")
            else:
                await send_zip_or_single_to_chat(
                    uid, processed_items, "cropped_512.zip", f"✅ Кроп 512×512 завершён ({len(processed_items)} шт.)"
                )
        except Exception as e:
            logger.exception("bg_crop_worker failed")
            await bot.send_message(uid, f"❌ Ошибка при обработке (Кроп 512): {e}")
        finally:
            gc.collect()


async def bg_vectorize_worker(uid: int, effect_id: str, file_name: str, file_bytes: bytes):
    async with HEAVY_SEMAPHORE:
        try:
            loop = asyncio.get_running_loop()
            low = file_name.lower()

            def _work() -> bytes:
                if low.endswith(".tgs") or file_bytes[:2] == b"\x1f\x8b":
                    obj = json.loads(gzip.decompress(file_bytes).decode("utf-8"))
                    return generate_tgs(("lottie", obj), effect_id)
                if low.endswith(".json") or file_bytes.lstrip()[:1] == b"{":
                    obj = json.loads(file_bytes.decode("utf-8"))
                    return generate_tgs(("lottie", obj), effect_id)
                if low.endswith((".gif", ".mp4", ".webm", ".mov")):
                    is_vid = low.endswith((".mp4", ".webm", ".mov"))
                    frames, total_frames = extract_animation_frames(file_bytes, is_video=is_vid)
                    return generate_tgs(("gif_frames", (frames, total_frames)), effect_id)
                img_b = rasterize_svg_local(file_bytes)
                return generate_tgs(("image", img_b), effect_id)

            tgs_bytes = await loop.run_in_executor(None, _work)
            kb = round(len(tgs_bytes) / 1024.0, 1)
            stem = os.path.splitext(os.path.basename(file_name))[0] or "sticker"

            await safe_tg_call(
                lambda: bot.send_sticker(
                    chat_id=uid, sticker=BufferedInputFile(tgs_bytes, filename=f"{stem}.tgs")
                )
            )
            await safe_tg_call(
                lambda: bot.send_document(
                    chat_id=uid,
                    document=BufferedInputFile(tgs_bytes, filename=f"{stem}.tgs"),
                    caption=f"⚡ Векторный .TGS готов ({kb} КБ)",
                )
            )
        except Exception as e:
            logger.exception("bg_vectorize_worker failed")
            await bot.send_message(uid, f"❌ Ошибка векторизации .TGS: {e}")
        finally:
            gc.collect()


async def bg_pixel_worker(
    uid: int, grid_size: int, palette: str, dither: bool, outline: bool, keep_white: bool, file_name: str, file_bytes: bytes
):
    async with HEAVY_SEMAPHORE:
        try:
            loop = asyncio.get_running_loop()
            tgs_bytes, _ = await loop.run_in_executor(
                None,
                lambda: convert_any_to_pixel_tgs(
                    file_bytes=file_bytes,
                    grid_size=grid_size,
                    palette_id=palette,
                    dither=dither,
                    outline=outline,
                    speed=1.0,
                    orig_name=file_name,
                    keep_white=keep_white,
                ),
            )
            kb = round(len(tgs_bytes) / 1024.0, 1)
            stem = os.path.splitext(os.path.basename(file_name))[0] or "pixel"

            await safe_tg_call(
                lambda: bot.send_sticker(
                    chat_id=uid, sticker=BufferedInputFile(tgs_bytes, filename=f"{stem}_pixel.tgs")
                )
            )
            await safe_tg_call(
                lambda: bot.send_document(
                    chat_id=uid,
                    document=BufferedInputFile(tgs_bytes, filename=f"{stem}_pixel.tgs"),
                    caption=f"👾 Пиксель-арт .TGS готов ({kb} КБ)",
                )
            )
        except Exception as e:
            logger.exception("bg_pixel_worker failed")
            await bot.send_message(uid, f"❌ Ошибка пикселизации: {e}")
        finally:
            gc.collect()


async def bg_slice_worker(uid: int, cols: int, rows: int, action: str, title: str, file_name: str, file_bytes: bytes):
    async with HEAVY_SEMAPHORE:
        try:
            loop = asyncio.get_running_loop()
            all_slices: List[Tuple[str, bytes, str]] = []
            enforce_512 = action == "emoji"

            if file_name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
                    pngs = sorted([
                        n for n in zf.namelist()
                        if n.lower().endswith(".png") and "__MACOSX" not in n
                    ])
                    for s_idx, pname in enumerate(pngs, 1):
                        pieces = await loop.run_in_executor(
                            None, slice_sheet_sync, zf.read(pname), cols, rows, enforce_512
                        )
                        for p_i, pb in enumerate(pieces, 1):
                            all_slices.append((f"s{s_idx:02d}_{p_i:02d}.png", pb, "static"))
            else:
                pieces = await loop.run_in_executor(None, slice_sheet_sync, file_bytes, cols, rows, enforce_512)
                for p_i, pb in enumerate(pieces, 1):
                    all_slices.append((f"cut_{p_i:02d}.png", pb, "static"))

            if not all_slices:
                await bot.send_message(uid, "❌ Объекты на листе не найдены.")
                return

            if action == "emoji":
                packs = await create_telegram_packs(uid, all_slices, title, is_emoji=True)
                lines = [f"✅ Эмодзи-пак собран ({len(all_slices)} шт.):"]
                for p in packs:
                    lines.append(f"• <a href=\"{p['url']}\">{p['title']}</a> ({p['count']} шт.)")
                await bot.send_message(uid, "\n".join(lines), parse_mode="HTML")
            else:
                await send_zip_or_single_to_chat(
                    uid, all_slices, "sliced_512.zip", f"✂️ Нарезка завершена ({len(all_slices)} шт.)"
                )
        except Exception as e:
            logger.exception("bg_slice_worker failed")
            await bot.send_message(uid, f"❌ Ошибка при нарезке: {e}")
        finally:
            gc.collect()


async def bg_scrape_worker(uid: int, url: str, selected: set, use_browser: bool, tg_mode: str):
    async with HEAVY_SEMAPHORE:
        try:
            platform = detect_platform(url)
            timeout = aiohttp.ClientTimeout(total=60, connect=15)
            raw_files: List[Tuple[str, bytes]] = []

            async with aiohttp.ClientSession(headers=HEADERS, timeout=timeout) as http:
                if platform == "vk":
                    raw_files = await fetch_vk_pack(http, url)
                elif platform == "telegram":
                    raw_files = await fetch_telegram_pack(bot, url)
                elif platform == "line":
                    raw_files = await fetch_line_pack(http, url)
                elif platform == "kakao":
                    raw_files = await fetch_kakao_pack(http, url)
                else:
                    media = {"images": set(), "anims": set(), "json": set()}
                    net_jsons = []
                    if use_browser:
                        html, net_media, net_jsons = await fetch_with_playwright(url)
                        html_media = extract_media_urls(html, url)
                        for k in ("images", "anims", "json"):
                            media[k] = net_media[k] | html_media[k]
                    else:
                        async with http.get(url) as resp:
                            if resp.status != 200:
                                await bot.send_message(uid, f"❌ Сайт вернул ошибку HTTP {resp.status}")
                                return
                            html = await resp.text(errors="ignore")
                        media = extract_media_urls(html, url)

                    tasks = []
                    for cat in ("images", "anims", "json"):
                        if cat in selected:
                            for idx, f_url in enumerate(sorted(media[cat])[:120], 1):
                                tasks.append((cat, idx, f_url))

                    sem = asyncio.Semaphore(5)

                    async def _dl(cat, idx, f_url):
                        async with sem:
                            try:
                                async with http.get(f_url) as r:
                                    if r.status == 200:
                                        b = await r.read()
                                        if b and len(b) <= 10 * 1024 * 1024:
                                            name = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(urlparse(f_url).path) or f"file_{idx}")
                                            return f"{cat}/{idx:03d}_{name}", b
                            except Exception:
                                return None

                    res = await asyncio.gather(*(_dl(c, i, u) for c, i, u in tasks))
                    raw_files.extend([r for r in res if r])
                    if "json" in selected:
                        raw_files.extend(net_jsons)

            if not raw_files:
                await bot.send_message(
                    uid,
                    "⚠️ Не удалось выгрузить файлы по этой ссылке.\n"
                    "Если это VK или закрытый SPA-сайт, возможно серверный IP заблокирован площадкой либо нужна браузерная загрузка.",
                )
                return

            adapted_items: List[Tuple[str, bytes, str]] = []
            for fname, fdata in raw_files:
                if fname.startswith("vk_lottie/") and fname.endswith(".json"):
                    try:
                        tgs_b = gzip.compress(fdata, compresslevel=9)
                        adapted_items.append((fname.replace("vk_lottie/", "vk_tgs/")[:-5] + ".tgs", tgs_b, "animated"))
                    except Exception:
                        pass
                final_n, final_d = await adapt_file_for_tg(fname, fdata, tg_mode)
                adapted_items.append((final_n, final_d, "static"))

            domain = urlparse(url).netloc.replace(".", "_") or platform
            await send_zip_or_single_to_chat(
                uid,
                adapted_items,
                f"{domain}_media.zip",
                f"🌐 Парсинг <b>{platform.upper()}</b> завершён ({len(adapted_items)} файлов)",
            )
        except Exception as e:
            logger.exception("bg_scrape_worker failed")
            await bot.send_message(uid, f"❌ Ошибка парсера: {e}")
        finally:
            gc.collect()


# --- API Endpoints ---

async def api_crop(request: web.Request):
    reader = await request.multipart()
    uid = None
    action = "zip"
    pack_url = ""
    title = "Sticker Pack 512"
    file_name = "item.png"
    file_bytes = None

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "user_id":
            uid = check_user_allowed(await part.text())
        elif part.name == "action":
            action = (await part.text()).strip() or "zip"
        elif part.name == "pack_url":
            pack_url = (await part.text()).strip()
        elif part.name == "title":
            t = (await part.text()).strip()
            if t:
                title = t
        elif part.name == "file":
            file_name = part.filename or "item.png"
            file_bytes = await part.read()

    if not uid:
        return web.json_response({"ok": False, "error": "Доступ запрещён"}, status=403)
    if not file_bytes and not pack_url:
        return web.json_response({"ok": False, "error": "Не передан файл или ссылка"}, status=400)

    asyncio.create_task(bg_crop_worker(uid, action, pack_url, title, file_name, file_bytes))
    return web.json_response({"ok": True, "queued": True})


async def api_vectorize(request: web.Request):
    reader = await request.multipart()
    uid = None
    effect_id = "none"
    file_name = "image.png"
    file_bytes = None

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "user_id":
            uid = check_user_allowed(await part.text())
        elif part.name == "effect_id":
            effect_id = (await part.text()).strip() or "none"
        elif part.name == "file":
            file_name = part.filename or "image.png"
            file_bytes = await part.read()

    if not uid:
        return web.json_response({"ok": False, "error": "Доступ запрещён"}, status=403)
    if not file_bytes:
        return web.json_response({"ok": False, "error": "Файл не загружен"}, status=400)

    asyncio.create_task(bg_vectorize_worker(uid, effect_id, file_name, file_bytes))
    return web.json_response({"ok": True, "queued": True})


async def api_pixel(request: web.Request):
    reader = await request.multipart()
    uid = None
    grid_size = 24
    palette = "orig"
    dither = False
    outline = False
    keep_white = True
    file_name = "item.png"
    file_bytes = None

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "user_id":
            uid = check_user_allowed(await part.text())
        elif part.name == "grid_size":
            grid_size = int(await part.text() or 24)
        elif part.name == "palette":
            palette = (await part.text()).strip() or "orig"
        elif part.name == "dither":
            dither = (await part.text()).strip().lower() in ("1", "true", "yes")
        elif part.name == "outline":
            outline = (await part.text()).strip().lower() in ("1", "true", "yes")
        elif part.name == "keep_white":
            keep_white = (await part.text()).strip().lower() in ("1", "true", "yes")
        elif part.name == "file":
            file_name = part.filename or "item.png"
            file_bytes = await part.read()

    if not uid:
        return web.json_response({"ok": False, "error": "Доступ запрещён"}, status=403)
    if not file_bytes:
        return web.json_response({"ok": False, "error": "Файл не загружен"}, status=400)

    asyncio.create_task(bg_pixel_worker(uid, grid_size, palette, dither, outline, keep_white, file_name, file_bytes))
    return web.json_response({"ok": True, "queued": True})


async def api_slice(request: web.Request):
    reader = await request.multipart()
    uid = None
    cols, rows = 3, 2
    action = "zip"
    title = "Emoji Pack 512"
    file_name = "sheet.png"
    file_bytes = None

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "user_id":
            uid = check_user_allowed(await part.text())
        elif part.name == "cols":
            cols = max(1, min(20, int(await part.text() or 3)))
        elif part.name == "rows":
            rows = max(1, min(20, int(await part.text() or 2)))
        elif part.name == "action":
            action = (await part.text()).strip() or "zip"
        elif part.name == "title":
            t = (await part.text()).strip()
            if t:
                title = t
        elif part.name == "file":
            file_name = part.filename or "sheet.png"
            file_bytes = await part.read()

    if not uid:
        return web.json_response({"ok": False, "error": "Доступ запрещён"}, status=403)
    if not file_bytes:
        return web.json_response({"ok": False, "error": "Файл не загружен"}, status=400)

    asyncio.create_task(bg_slice_worker(uid, cols, rows, action, title, file_name, file_bytes))
    return web.json_response({"ok": True, "queued": True})


async def api_scrape(request: web.Request):
    data = await request.json()
    uid = check_user_allowed(data.get("user_id"))
    if not uid:
        return web.json_response({"ok": False, "error": "Доступ запрещён"}, status=403)

    url = (data.get("url") or "").strip()
    if not url.startswith(("http://", "https://")):
        return web.json_response({"ok": False, "error": "Некорректная ссылка"}, status=400)

    selected = set(data.get("selected") or ["images", "anims", "json"])
    use_browser = bool(data.get("use_browser", False))
    tg_mode = (data.get("tg_mode") or "raw").strip()

    asyncio.create_task(bg_scrape_worker(uid, url, selected, use_browser, tg_mode))
    return web.json_response({"ok": True, "queued": True})


@router.message(CommandStart())
async def cmd_start(message: Message):
    if message.from_user.id not in ALLOWED_USERS:
        return
    await message.answer(
        "🎨 <b>Sticker Studio Pro</b> готова к работе.\n"
        "Откройте приложение по кнопке меню слева от поля ввода — все готовые файлы и паки будут приходить прямо сюда.",
        parse_mode="HTML",
    )


async def setup_telegram_in_background():
    if not (bot and RENDER_EXTERNAL_URL):
        return
    try:
        webhook_url = f"{RENDER_EXTERNAL_URL}/webhook/{BOT_TOKEN.split(':')[0]}"
        await bot.set_webhook(webhook_url, drop_pending_updates=True)
        miniapp_target = MINIAPP_URL or RENDER_EXTERNAL_URL
        if miniapp_target:
            await bot.set_chat_menu_button(
                menu_button=MenuButtonWebApp(text="Открыть Студию", web_app=WebAppInfo(url=miniapp_target))
            )
        logger.info("Telegram webhook and menu button configured.")
    except Exception as e:
        logger.warning(f"Telegram setup warning (non-fatal): {e}")


async def main():
    app = web.Application(middlewares=[cors_middleware], client_max_size=150 * 1024 * 1024)
    app.router.add_get("/", serve_miniapp)
    app.router.add_get("/health", api_health)
    app.router.add_post("/api/crop", api_crop)
    app.router.add_post("/api/vectorize", api_vectorize)
    app.router.add_post("/api/pixel", api_pixel)
    app.router.add_post("/api/slice", api_slice)
    app.router.add_post("/api/scrape", api_scrape)

    if bot and RENDER_EXTERNAL_URL:
        webhook_path = f"/webhook/{BOT_TOKEN.split(':')[0]}"

        async def handle_webhook(request: web.Request):
            asyncio.create_task(dp.feed_raw_update(bot, await request.json()))
            return web.Response(text="OK")

        app.router.add_post(webhook_path, handle_webhook)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    logger.info(f"Sticker Studio Pro Backend listening on 0.0.0.0:{PORT}")

    asyncio.create_task(setup_telegram_in_background())
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
