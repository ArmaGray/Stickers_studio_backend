import asyncio
import io
import os
import re
import subprocess
import tempfile
import zipfile
from typing import Optional
from urllib.parse import urljoin, urlparse

import aiohttp
import numpy as np
from aiogram import Bot
from bs4 import BeautifulSoup
from PIL import Image
from playwright.async_api import async_playwright

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
}

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".svg", ".bmp", ".ico", ".avif")
ANIM_EXTS = (".gif", ".apng", ".webm", ".mp4")
VECTOR_EXTS = (".json", ".tgs")

browser_semaphore = asyncio.Semaphore(1)


def process_static_image(data: bytes, target_size: int) -> Optional[bytes]:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGBA")
        arr = np.array(img)
        alpha = arr[:, :, 3]
        non_empty_y, non_empty_x = np.where(alpha > 10)

        if len(non_empty_x) > 0 and len(non_empty_y) > 0:
            x_min, x_max = int(non_empty_x.min()), int(non_empty_x.max()) + 1
            y_min, y_max = int(non_empty_y.min()), int(non_empty_y.max()) + 1
            img = img.crop((x_min, y_min, x_max, y_max))

        w, h = img.size
        if w == 0 or h == 0:
            return None

        scale = target_size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
        canvas.paste(img, ((target_size - new_w) // 2, (target_size - new_h) // 2), img)

        out = io.BytesIO()
        canvas.save(out, format="PNG", optimize=True)
        return out.getvalue()
    except Exception:
        return None


def convert_video_to_tg_webm(data: bytes, ext: str, target_size: int) -> Optional[bytes]:
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, f"input{ext}")
        out_path = os.path.join(tmpdir, "output.webm")

        with open(in_path, "wb") as f:
            f.write(data)

        vf = (
            f"scale={target_size}:{target_size}:force_original_aspect_ratio=decrease,"
            f"pad={target_size}:{target_size}:(ow-iw)/2:(oh-ih)/2:color=0x00000000,"
            f"fps=30,format=yuva420p"
        )

        for crf in ("32", "40", "48"):
            cmd = [
                "ffmpeg", "-y", "-i", in_path, "-t", "2.9",
                "-vf", vf, "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
                "-crf", crf, "-b:v", "0", "-an", out_path,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0 and os.path.exists(out_path):
                with open(out_path, "rb") as f:
                    webm_bytes = f.read()
                if len(webm_bytes) <= 255 * 1024 or crf == "48":
                    return webm_bytes
    return None


async def adapt_file_for_tg(filename: str, data: bytes, tg_mode: str) -> tuple[str, bytes]:
    if tg_mode == "raw":
        return filename, data

    target_size = 100 if tg_mode == "emoji" else 512
    base_name, ext = os.path.splitext(filename)
    ext_lower = ext.lower()

    if ext_lower in (".tgs", ".json"):
        return filename, data

    if ext_lower in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif"):
        is_anim_webp = False
        if ext_lower == ".webp":
            try:
                im = Image.open(io.BytesIO(data))
                is_anim_webp = getattr(im, "is_animated", False)
            except Exception:
                pass

        if not is_anim_webp:
            converted = await asyncio.to_thread(process_static_image, data, target_size)
            return (f"{base_name}.png", converted) if converted else (filename, data)
        ext_lower = ".webp"

    if ext_lower in (".gif", ".apng", ".webm", ".mp4", ".webp"):
        converted = await asyncio.to_thread(convert_video_to_tg_webm, data, ext_lower, target_size)
        if converted:
            return f"{base_name}.webm", converted

    return filename, data


def detect_platform(url: str) -> str:
    low = url.lower()
    if any(dom in low for dom in ("vk.com/stickers/", "vk.ru/stickers/", "m.vk.com/stickers/", "m.vk.ru/stickers/")):
        return "vk"
    if "t.me/addstickers/" in low or "t.me/addemoji/" in low or "telegram.me/add" in low:
        return "telegram"
    if "store.line.me/" in low:
        return "line"
    if "e.kakao.com/t/" in low:
        return "kakao"
    return "web"


async def fetch_vk_pack(http: aiohttp.ClientSession, url: str) -> list[tuple[str, bytes]]:
    slug_match = re.search(r"stickers/([a-zA-Z0-9_.-]+)", url)
    if not slug_match:
        return []
    slug = slug_match.group(1)

    html = ""
    for page_url in (f"https://vk.com/stickers/{slug}", f"https://m.vk.com/stickers/{slug}"):
        try:
            async with http.get(page_url, allow_redirects=True) as resp:
                if resp.status == 200:
                    text = await resp.text(errors="ignore")
                    if "sticker" in text.lower():
                        html = text
                        break
        except Exception:
            continue

    if not html:
        return []

    sticker_ids: list[int] = []
    ids_array_match = re.search(r'"sticker_ids"\s*:\s*\[([0-9,\s]+)\]', html)
    if ids_array_match:
        sticker_ids = [int(x) for x in re.findall(r"\d+", ids_array_match.group(1))]

    if not sticker_ids:
        cdn_ids = re.findall(r"(?:vk\.com|userapi\.com)/sticker/1-(\d+)-", html)
        seen = set()
        for sid_str in cdn_ids:
            sid = int(sid_str)
            if sid not in seen:
                seen.add(sid)
                sticker_ids.append(sid)

    if not sticker_ids:
        return []

    is_animated = bool(re.search(r'"is_animated"\s*:\s*(?:true|1)', html, flags=re.IGNORECASE) or "animation.json" in html)
    semaphore = asyncio.Semaphore(6)

    async def download_vk_item(idx: int, sid: int) -> list[tuple[str, bytes]]:
        item_files: list[tuple[str, bytes]] = []
        async with semaphore:
            if is_animated or idx == 1:
                for a_url in (f"https://vk.com/sticker/1-{sid}-animation.json", f"https://vk.com/sticker/1-{sid}-128-animation.json"):
                    try:
                        async with http.get(a_url) as r_anim:
                            if r_anim.status == 200:
                                raw_json = await r_anim.read()
                                if raw_json and raw_json.lstrip().startswith(b"{"):
                                    item_files.append((f"vk_lottie/{idx:03d}_vk_{sid}.json", raw_json))
                                    break
                    except Exception:
                        pass

            for p_url in (f"https://vk.com/sticker/1-{sid}-512.png", f"https://vk.com/sticker/1-{sid}-512b.png", f"https://vk.com/sticker/1-{sid}-256.png"):
                try:
                    async with http.get(p_url) as r_png:
                        if r_png.status == 200:
                            raw_png = await r_png.read()
                            if raw_png and len(raw_png) > 200:
                                item_files.append((f"vk_png/{idx:03d}_vk_{sid}.png", raw_png))
                                break
                except Exception:
                    pass
        return item_files

    results = await asyncio.gather(*(download_vk_item(idx, sid) for idx, sid in enumerate(sticker_ids[:120], start=1)))
    return [item for group in results for item in group]


async def fetch_telegram_pack(bot: Bot, url: str) -> list[tuple[str, bytes]]:
    match = re.search(r"t\.me/(?:addstickers|addemoji)/([a-zA-Z0-9_]+)", url)
    if not match:
        return []
    sticker_set = await bot.get_sticker_set(match.group(1))
    files: list[tuple[str, bytes]] = []
    for idx, st in enumerate(sticker_set.stickers[:120], start=1):
        tg_file = await bot.get_file(st.file_id)
        buf = io.BytesIO()
        await bot.download_file(tg_file.file_path, buf)
        ext = ".tgs" if st.is_animated else (".webm" if st.is_video else ".webp")
        emoji_tag = re.sub(r"[^\w]", "", st.emoji or "")
        name = f"telegram/{idx:03d}_{emoji_tag}{ext}" if emoji_tag else f"telegram/{idx:03d}_sticker{ext}"
        files.append((name, buf.getvalue()))
    return files


async def fetch_line_pack(http: aiohttp.ClientSession, url: str) -> list[tuple[str, bytes]]:
    files: list[tuple[str, bytes]] = []
    st_match = re.search(r"stickershop/product/(\d+)", url)
    if st_match:
        pid = st_match.group(1)
        for zip_url in (
            f"https://stickershop.line-scdn.net/stickershop/v1/product/{pid}/iphone/stickerpack@2x.zip",
            f"https://stickershop.line-scdn.net/stickershop/v1/product/{pid}/iphone/stickers@2x.zip",
        ):
            async with http.get(zip_url) as resp:
                if resp.status == 200:
                    with zipfile.ZipFile(io.BytesIO(await resp.read())) as zf:
                        names = sorted(zf.namelist())
                        anim_files = [n for n in names if n.startswith("animation") and n.endswith(".png")]
                        target_names = anim_files if anim_files else [
                            n for n in names if n.endswith(".png") and not any(x in n for x in ("tab_", "_key", "main"))
                        ]
                        for idx, zname in enumerate(target_names[:120], start=1):
                            files.append((f"line/{idx:03d}_line{'.apng' if anim_files else '.png'}", zf.read(zname)))
                    return files

    async with http.get(url) as resp:
        if resp.status == 200:
            html = await resp.text(errors="ignore")
            img_urls = sorted(set(re.findall(
                r"https://stickershop\.line-scdn\.net/sticonshop/v1/sticon/[a-zA-Z0-9]+/iphone/\d+(?:_animation)?\.png", html
            )))
            for idx, img_u in enumerate(img_urls[:120], start=1):
                async with http.get(img_u) as r_img:
                    if r_img.status == 200:
                        files.append((f"line_emoji/{idx:03d}_emoji{'.apng' if '_animation' in img_u else '.png'}", await r_img.read()))
    return files


async def fetch_kakao_pack(http: aiohttp.ClientSession, url: str) -> list[tuple[str, bytes]]:
    match = re.search(r"e\.kakao\.com/t/([a-zA-Z0-9_-]+)", url)
    if not match:
        return []
    files: list[tuple[str, bytes]] = []
    async with http.get(f"https://e.kakao.com/api/v1/items/t/{match.group(1)}") as resp:
        if resp.status != 200:
            return []
        payload = await resp.json()
        for idx, img_url in enumerate(payload.get("result", {}).get("thumbnailUrls", [])[:120], start=1):
            async with http.get(img_url) as r_img:
                if r_img.status == 200:
                    ct = r_img.headers.get("content-type", "").lower()
                    ext = ".gif" if "gif" in ct else (".webp" if "webp" in ct else ".png")
                    files.append((f"kakao/{idx:03d}_kakao{ext}", await r_img.read()))
    return files


def categorize_url(full_url: str, found: dict[str, set[str]]) -> None:
    parsed = urlparse(full_url)
    if parsed.scheme not in ("http", "https"):
        return
    path_lower = parsed.path.lower()
    if path_lower.endswith(ANIM_EXTS):
        found["anims"].add(full_url)
    elif path_lower.endswith(VECTOR_EXTS):
        found["json"].add(full_url)
    elif path_lower.endswith(IMAGE_EXTS):
        found["images"].add(full_url)


def extract_media_urls(html: str, base_url: str) -> dict[str, set[str]]:
    soup = BeautifulSoup(html, "html.parser")
    found = {"images": set(), "anims": set(), "json": set()}
    raw_links = set()

    for tag in soup.find_all(True):
        for attr in ("src", "href", "data-src", "data-original", "srcset", "data-animation-path", "poster"):
            val = tag.get(attr)
            if not val:
                continue
            if attr == "srcset":
                for part in val.split(","):
                    if part.strip().split(" ")[0]:
                        raw_links.add(part.strip().split(" ")[0])
            else:
                raw_links.add(val.strip())
        style_val = tag.get("style")
        if style_val and "url(" in style_val:
            raw_links.update(re.findall(r"""url\(['"]?([^'"()]+)['"]?\)""", style_val))

    raw_links.update(re.findall(
        r"""['"]((?:https?:)?//[^'"\s<>]+?\.(?:png|jpg|jpeg|webp|svg|gif|apng|webm|mp4|json|tgs)(?:\?[^'"\s<>]*)?)['"]""",
        html, flags=re.IGNORECASE,
    ))
    raw_links.update(re.findall(
        r"""['"](/[^'"\s<>]+?\.(?:gif|apng|webm|mp4|json|tgs|png|jpg|jpeg|webp|svg)(?:\?[^'"\s<>]*)?)['"]""",
        html, flags=re.IGNORECASE,
    ))

    for link in raw_links:
        if not link.startswith("data:"):
            categorize_url(urljoin(base_url, link), found)
    return found


async def fetch_with_playwright(url: str) -> tuple[str, dict[str, set[str]], list[tuple[str, bytes]]]:
    network_found = {"images": set(), "anims": set(), "json": set()}
    captured_json_bodies: list[tuple[str, bytes]] = []
    seen_json_urls: set[str] = set()
    captured_bytes_total = 0

    async with browser_semaphore:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                    "--no-zygote", "--single-process", "--disable-extensions",
                    "--disable-background-networking", "--disable-default-apps", "--mute-audio",
                ],
            )
            try:
                context = await browser.new_context(user_agent=HEADERS["User-Agent"], viewport={"width": 1280, "height": 800})
                page = await context.new_page()
                await page.route("**/*", lambda route: route.abort() if route.request.resource_type == "font" else route.continue_())

                async def handle_response(response):
                    nonlocal captured_bytes_total
                    try:
                        req_url = response.url
                        if response.status != 200:
                            return
                        ct = response.headers.get("content-type", "").lower()
                        categorize_url(req_url, network_found)
                        if any(t in ct for t in ("image/gif", "image/apng", "video/webm", "video/mp4")):
                            network_found["anims"].add(req_url)
                        elif any(t in ct for t in ("image/png", "image/jpeg", "image/webp", "image/svg+xml", "image/avif")):
                            network_found["images"].add(req_url)
                        elif "application/json" in ct or req_url.lower().split("?")[0].endswith((".json", ".tgs")):
                            network_found["json"].add(req_url)
                            if req_url not in seen_json_urls and len(captured_json_bodies) < 50 and captured_bytes_total < 8 * 1024 * 1024:
                                body = await response.body()
                                if body and len(body) < 2 * 1024 * 1024:
                                    seen_json_urls.add(req_url)
                                    captured_bytes_total += len(body)
                                    name = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(urlparse(req_url).path) or "api_response.json")
                                    if not name.lower().endswith((".json", ".tgs")):
                                        name += ".json"
                                    captured_json_bodies.append((f"json/net_{len(captured_json_bodies) + 1:03d}_{name}", body))
                    except Exception:
                        pass

                page.on("response", handle_response)
                await page.goto(url, wait_until="domcontentloaded", timeout=35000)
                await page.wait_for_timeout(2000)
                for _ in range(3):
                    await page.evaluate("window.scrollBy(0, window.innerHeight)")
                    await page.wait_for_timeout(500)
                rendered_html = await page.content()
                await context.close()
            finally:
                await browser.close()

    return rendered_html, network_found, captured_json_bodies
