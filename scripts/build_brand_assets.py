"""Regenerate XIONA web & docs brand assets from the official transparent logo.

Source of truth: docs/brand/xiona-logo-original.png (user-supplied RGBA logo).
Outputs:
  - docs/brand/xiona-logo.png / .webp       trimmed lockup (white 'xiona' wordmark -> dark surfaces)
  - docs/brand/xiona-mark-transparent.png   cropped golden four-petal emblem (full resolution)
  - apps/web/public/favicon.ico             16/32/48 multi-size icon
  - apps/web/public/apple-touch-icon.png    180x180 warm-obsidian tile
  - apps/web/public/brand/favicon-32.png    32x32 transparent icon
  - apps/web/public/brand/xiona-mark-96.png header / sidebar / avatar emblem (2x–3x retina)
  - apps/web/public/brand/xiona-mark-256.png empty-state hero emblem
  - apps/web/public/brand/icon-{192,512}.png + icon-maskable-512.png PWA icons
  - apps/web/public/brand/aurora-{dark,light}.webp  local Liquid Glass ambient backdrops
                                                    (marked data-glisse-backdrop in App.tsx)

Requires: Pillow, numpy (no network access).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "brand" / "xiona-logo-original.png"
DOCS = ROOT / "docs" / "brand"
PUBLIC = ROOT / "apps" / "web" / "public"
BRAND = PUBLIC / "brand"
TILE_RGB = (22, 18, 10)  # #16120a warm obsidian launcher tile

# Content regions measured on the 1254x1254 master logo.
EMBLEM_BBOX = (196, 127, 1057, 911)  # golden petals + center orb + 10px margin


def load_master() -> tuple[Image.Image, Image.Image]:
    im = Image.open(SRC).convert("RGBA")
    arr = np.array(im)
    # Zero RGB under fully transparent pixels so Lanczos resampling never bleeds dark fringes.
    arr[arr[..., 3] == 0, :3] = 0
    clean = Image.fromarray(arr, "RGBA")
    return clean, clean.crop(EMBLEM_BBOX)


def square_mark(emblem: Image.Image, size: int, fill: float = 0.93, bg: tuple[int, int, int] | None = None) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0) if bg is None else (*bg, 255))
    m = emblem.copy()
    m.thumbnail((int(size * fill), int(size * fill)), Image.Resampling.LANCZOS)
    canvas.alpha_composite(m, ((size - m.width) // 2, (size - m.height) // 2))
    return canvas


def build_aurora(kind: str, width: int = 1600, height: int = 1000) -> Image.Image:
    """Soft, low-frequency golden light fields so Liquid Glass has real colour to refract.

    Corner-weighted lobes keep the central reading area calm: dark stays deep obsidian
    (max relative luminance < 0.10) and light stays warm ivory (min luminance > 0.78).
    Static size + zero DOM mutations during chat mean Glisse never re-measures it per token.
    """
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    xn, yn = x / width, y / height

    def lobe(cx: float, cy: float, sx: float, sy: float, angle: float = 0.0) -> np.ndarray:
        ca, sa = np.cos(angle), np.sin(angle)
        dx, dy = xn - cx, yn - cy
        u = (dx * ca + dy * sa) / sx
        v = (-dx * sa + dy * ca) / sy
        return np.exp(-0.5 * (u * u + v * v))

    def ribbon(yc: float, slope: float, curve: float, thick: float, phase: float) -> np.ndarray:
        center = yc + slope * xn + curve * np.sin(xn * np.pi * 1.7 + phase)
        return np.exp(-0.5 * ((yn - center) / thick) ** 2)

    if kind == "dark":
        base = np.array((16, 14, 10), np.float32)  # #100E0A
        top = np.array((22, 18, 11), np.float32)
        grad = np.clip(yn * 0.65 + xn * 0.35, 0.0, 1.0)[..., None]
        acc = base * (1.0 - grad) + top * grad
        # Additive, tightly weighted glows in logo gold / amber / bronze.
        glows = [
            (lobe(-0.04, 0.04, 0.24, 0.28, -0.45) * 0.62, (252, 156, 0)),
            (lobe(1.04, 0.02, 0.22, 0.24, 0.40) * 0.50, (155, 61, 1)),
            (lobe(1.02, 1.02, 0.26, 0.26, 0.35) * 0.58, (240, 144, 0)),
            (lobe(0.02, 1.04, 0.22, 0.20, -0.25) * 0.36, (252, 205, 7)),
            (ribbon(0.10, 0.22, 0.05, 0.045, 0.4) * lobe(0.18, 0.16, 0.35, 0.30) * 0.30, (253, 221, 49)),
            (ribbon(0.94, -0.20, 0.05, 0.050, 1.2) * lobe(0.84, 0.86, 0.35, 0.30) * 0.26, (252, 173, 2)),
        ]
        for weight, color in glows:
            acc += weight[..., None] * (np.array(color, np.float32) - acc) * 0.55
    else:
        base = np.array((251, 248, 240), np.float32)  # near #FAF6EC
        edge = np.array((246, 238, 222), np.float32)
        grad = np.clip(yn * 0.55 + xn * 0.45, 0.0, 1.0)[..., None]
        acc = base * (1.0 - grad) + edge * grad
        glows = [
            (lobe(-0.02, 0.04, 0.24, 0.26, -0.4) * 0.55, (255, 205, 92)),
            (lobe(1.03, 0.06, 0.23, 0.24, 0.45) * 0.48, (255, 188, 120)),
            (lobe(1.02, 0.98, 0.25, 0.25, 0.3) * 0.50, (255, 205, 105)),
            (lobe(0.02, 0.98, 0.24, 0.22, -0.3) * 0.42, (252, 221, 120)),
            (ribbon(0.12, 0.18, 0.05, 0.05, 0.3) * lobe(0.16, 0.16, 0.32, 0.30) * 0.22, (252, 173, 2)),
        ]
        for weight, color in glows:
            acc = acc * (1.0 - weight[..., None] * 0.55) + np.array(color, np.float32) * (weight[..., None] * 0.55)

    arr = np.clip(acc, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB").filter(ImageFilter.GaussianBlur(radius=1.0))


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    BRAND.mkdir(parents=True, exist_ok=True)
    clean, emblem = load_master()
    arr = np.array(clean)
    ys, xs = np.where(arr[..., 3] > 8)
    pad = 28
    lock = clean.crop(
        (
            max(0, int(xs.min()) - pad),
            max(0, int(ys.min()) - pad),
            min(clean.width, int(xs.max()) + 1 + pad),
            min(clean.height, int(ys.max()) + 1 + pad),
        )
    )
    lock.thumbnail((640, 640), Image.Resampling.LANCZOS)
    lock.save(DOCS / "xiona-logo.png", optimize=True)
    lock.save(DOCS / "xiona-logo.webp", quality=92, method=6)
    emblem.save(DOCS / "xiona-mark-transparent.png", optimize=True)

    square_mark(emblem, 96, 0.95).save(BRAND / "xiona-mark-96.png", optimize=True)
    square_mark(emblem, 256, 0.93).save(BRAND / "xiona-mark-256.png", optimize=True)
    square_mark(emblem, 32, 0.96).save(BRAND / "favicon-32.png", optimize=True)
    square_mark(emblem, 48, 0.96).save(PUBLIC / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])

    square_mark(emblem, 192, 0.80, bg=TILE_RGB).save(BRAND / "icon-192.png", optimize=True)
    square_mark(emblem, 512, 0.80, bg=TILE_RGB).save(BRAND / "icon-512.png", optimize=True)
    square_mark(emblem, 512, 0.66, bg=TILE_RGB).save(BRAND / "icon-maskable-512.png", optimize=True)
    square_mark(emblem, 180, 0.80, bg=TILE_RGB).convert("RGB").save(PUBLIC / "apple-touch-icon.png", optimize=True)

    for kind in ("dark", "light"):
        build_aurora(kind).save(BRAND / f"aurora-{kind}.webp", "WEBP", quality=86, method=6)

    for p in sorted(
        [*(DOCS.glob("xiona-*")), PUBLIC / "favicon.ico", PUBLIC / "apple-touch-icon.png", *BRAND.glob("*.png"), *BRAND.glob("*.webp")]
    ):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
