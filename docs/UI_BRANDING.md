# XIONA Web UI — Brand System, Glisse Architecture & Responsive Layout

The web UI (`apps/web/`) pairs **Glisse 1.0.2** Liquid Glass controls (`0kzh/glisse`; project skill in `apps/web/.agents/skills/glisse/`) with the official XIONA four-petal golden emblem and lowercase `xiona` wordmark (`docs/brand/xiona-logo-original.png`). Everything is same-origin: no CDN fonts, stylesheets, trackers, or remote images (enforced by the E2E network allowlist).

## 1. Brand Assets

Regenerate all derived icons and ambient backdrops deterministically (Pillow + NumPy, offline):

```bash
python3 scripts/build_brand_assets.py
```

| File | Purpose |
|---|---|
| `docs/brand/xiona-logo-original.png` | Untouched master logo supplied for XIONA (1254×1254 RGBA) |
| `docs/brand/xiona-logo.png` / `.webp` | Trimmed lockup (emblem + white `xiona` wordmark) for dark surfaces & docs |
| `docs/brand/xiona-mark-transparent.png` | Full-resolution cropped golden emblem on transparency |
| `apps/web/public/brand/xiona-mark-96.png` | Sidebar, mobile top bar & assistant avatar emblem |
| `apps/web/public/brand/xiona-mark-256.png` | Empty-state hero emblem |
| `apps/web/public/brand/aurora-dark.webp` | 1600×1000 warm-obsidian ambient backdrop (~9.3 kB) for `[data-glisse-backdrop]` |
| `apps/web/public/brand/aurora-light.webp` | 1600×1000 warm-ivory ambient backdrop (~6.3 kB) for `[data-glisse-backdrop]` |
| `apps/web/public/brand/favicon-32.png`, `apps/web/public/favicon.ico` | Browser tab icons (16/32/48 ICO + 32 PNG) |
| `apps/web/public/apple-touch-icon.png` | 180×180 iOS home-screen tile |
| `apps/web/public/brand/icon-{192,512}.png`, `icon-maskable-512.png` | PWA `any` + `maskable` icons on `#16120A` warm obsidian |
| `apps/web/public/manifest.webmanifest` | Installable standalone web-app manifest |

**Wordmark rule:** the original lockup's `xiona` letters are white, so on light surfaces the UI pairs the **untouched golden emblem** with a typographic lowercase `xiona` in `var(--text)` (plus a gold `AI` tag) instead of recoloring the artwork. Fully transparent pixels have RGB zeroed before Lanczos resampling so no dark halo appears on ivory backgrounds.

**Backdrop contrast:** `.ambient-backdrop[data-glisse-backdrop]` paints `var(--aurora-url)` behind Glisse surfaces so refraction/blur has a static, cross-browser backdrop. Measured pixel luminance stays in `0.006–0.100` (dark → min **6.10:1** vs `#F5EFE2`) and `0.790–0.905` (light → min **13.66:1** vs `#211B11`).

## 2. Color Tokens (sampled from the logo) & Glisse Theming

Master logo samples: highlight `#FDF07A` · primary gold `#FDDD31` / `#FCCD07` · mid amber `#FCAD02` / `#FC9C00` · deep amber `#F09000` · shadow bronze `#9B3D01`.

| XIONA role | Dark theme (warm obsidian) | Light theme (warm ivory) |
|---|---|---|
| App background `--bg` | `#100E0A` | `#FAF6EC` |
| Panel `--bg-panel` | `#17140E` | `#FFFEFA` |
| Elevated `--bg-elevated` | `#221D14` | `#F4EEDF` |
| Text `--text` | `#F5EFE2` | `#211B11` |
| Muted text `--text-muted` | `#B8AC94` | `#6B604D` |
| Brand accent `--accent` | `#FCCD07` | `#F7C600` |
| Accent text `--accent-strong` | `#FFD84D` | `#854700` (bronze for AA on ivory) |
| Text on gold `--on-accent` | `#211700` | `#211700` |
| Semantic success / warning / danger / info | `#4ADE80` / `#FB923C` / `#F87171` / `#7CC4F8` | `#15803D` / `#C2410C` / `#B91C1C` / `#1D6FA5` |

Warning uses orange (not brand gold) so **brand identity** and **warning state** stay visually distinct. Disabled primary buttons use muted neutral fills rather than low-opacity gold.

`main.tsx` loads `'glisse/styles.css'` first, then `./styles.css`, which sets **only documented public `--lg-*` tokens** on `:root[data-theme]`:

| Glisse token | Dark | Light |
|---|---|---|
| `--lg-foreground` | `#F5EFE2` | `#211B11` |
| `--lg-glass` / `--lg-blur` | `rgb(27 22 14 / 0.6)` / `18px` | `rgb(255 253 247 / 0.6)` / `18px` |
| `--lg-rim-shine` | `0.34` | `0.42` |
| `--lg-corner-shape` / `--lg-press-stretch` | `squircle` / `normal` | `squircle` / `normal` |
| `--lg-fill` / `--lg-on` | `#9C4900` | `#9B3D01` (logo bronze) |
| `--lg-off` | `rgb(245 239 226 / 0.18)` | `rgb(78 60 32 / 0.18)` |
| `--lg-destructive` | `#D9383A` | `#C92A2A` |
| `--lg-sidebar-selection` | `rgb(252 205 7 / 0.15)` | `rgb(252 173 2 / 0.18)` |

**Why filled actions use bronze, not logo yellow:** Glisse `Button variant="filled"` and `Switch`/`SegmentedControl` on-state text render in white; white on `#FCCD07` fails WCAG AA. White on `--lg-fill` measures **6.24:1 rest / 4.86:1 hover / 7.82:1 active** in dark (`#9C4900`) and **6.86:1 / 5.34:1 / 8.49:1** in light (`#9B3D01`). Brand gold carries active navigation, icons, emblems, focus rings, and (dark theme only) the `.mobile-tabbar` lens (`--lg-fill: #FFC82E` with dark label). Every normal-text pair passes **WCAG AA (≥ 4.5:1)**.

## 3. Glisse Component Architecture

- **`src/icons.tsx`:** ~54 stroke SVG icons (`svg[data-xi]`, `currentColor`, `aria-hidden`) replace Unicode/text glyph buttons.
- **`src/components/glisse.tsx`:** thin adapters around Glisse primitives:
  - `LiquidTabBar` / `LiquidSegmented`: Glisse 1.0.2 lens travel is LTR-only, so in RTL the adapter reverses items, keeps the track `dir="ltr"`, and sets each `.tab-bidi-label` to `dir="auto"` (`overflow: visible`). A definite-width wrapper with `container-type: inline-size` sets `--lg-tab-width: calc((100cqw - 2 * var(--lg-tab-inset, 0px)) / var(--lg-tabs, N))` — never `%`, which is cyclic against shrink-to-fit `.lg-tab-labels`.
  - `SliderField`: `.slider-axis[dir="ltr"]` keeps track fill and thumb center consistent in FA/AR, with an LTR numeric `<output>`.
  - `StepperField`: Glisse `Stepper` (`[role="group"][aria-label]`, `Decrease`/`Increase` buttons) plus a visible `.stepper-output`.
  - `SwitchField`, `CheckField`, `FileField`, `GlassCard`, `PanelHeader`, `StatusBadge`, `NoticeCard(inset)`, `ConfirmDialog` (span/div description, since Glisse wraps `description` in `<p>`), and content-height `ControlSheet`.
  - `common.tsx` adds `StatCard(inset)`; overlays are native Glisse `dialog.lg-sheet[open]` (≤ 700px) or `dialog.lg-dialog[open]` (`Modal`, `ConfirmDialog`).
- **Material discipline:** chat toolbar, correction box, and composer are plain layout containers — **no `Glass` around Glisse controls** and **no nested glass cards** (inner callouts/stats use `NoticeCard inset` / `StatCard inset`). Control materials, portals, and z-index are never overridden; layout-only adjustments (e.g. `.lg-input { max-inline-size: none }`, mirrored RTL `Select` chevron) stay scoped. Native `<textarea>` and semantic `<table>` elements are retained.
- **Chat auto-scroll:** the `[messages, busy]` effect scrolls `.messages-scroll` directly (`scrollTop = 0` when empty) instead of `scrollIntoView({ block: 'end' })`, which could drag outer ancestors on short phones.

## 4. Responsive Breakpoints (logical CSS, LTR + RTL)

| Viewport | Navigation | Layout behavior |
|---|---|---|
| `> 1340px` | Persistent 264px glass rail | Semantic Models table; multi-column stat & two-col form grids |
| `≤ 1340px` | Rail (above 960px) | Models catalog switches to **labeled stacked cards** (table semantics + `td[data-label]::before` kept; `.cell-stack` pairs multi-node cells with one label; `[dir="rtl"] td[dir="ltr"]` uses `row-reverse`), eliminating hidden Actions-column clipping |
| `641–1340px` | Rail / drawer | Model-card details use a 2-column grid with full-span title & actions |
| `961–1180px` | Persistent 236px compact rail | Tighter gutters (10px shell padding) for small laptops |
| `≤ 960px` | Glass top bar + off-canvas drawer `min(324px, 86vw)` | Drawer docks `inset-inline-start: 0` (left in LTR, **right in RTL**), is visible immediately on `.nav-open`, closes on item/session select, backdrop, `Escape`, or desktop resize, and moves/returns focus; active-model pill at `621–960px` |
| `≤ 700px` | Top bar / bottom tabs | Generation & learning settings open in a content-fitted `ControlSheet` (`Modal size="sm"` above 700px) |
| `≤ 640px` | Top bar + 5-slot `LiquidTabBar` | Single-row chat toolbar; `100cqw` equal tab slots; 16px inputs/textarea (no iOS focus zoom); 2-col stat cards; full-width `.memory-status-wrap`; `100dvh` + safe-area insets keep composer above bottom tabs |
| `≤ 400px` | Compact top bar | Icon-only Send/Stop (`data-icon="only"` + `aria-label`/`title`) so 320px composer never wraps |
| `≤ 380px` | Compact top bar | Hides section pill / separator / live `T … tok` readout; single-column stat cards |
| `≤ 640px` & `≤ 700px` height | Short portrait phones (`320×640`) | Compacted emblem, type, chips & meta keep the entire empty state above the composer |
| `≤ 960px` & `≤ 520px` height | Short landscape (`844×390`) | Compact top bar, reduced hero & vertical margins |

Additional guards:
- `interactive-widget=resizes-content` lets mobile keyboards resize the viewport.
- `@media (hover: none)` keeps session-delete buttons visible (no hover dependency) with ≥ 40–44px targets.
- All `auto-fit` / `auto-fill` grids use `minmax(min(100%, N), 1fr)`; `.models-table-wrap` is asserted `scrollWidth <= clientWidth + 1` at every probed width.
- `dir="auto"` on messages, chips, and user text; `index.html` restores theme, language, direction, and `<meta name="theme-color">` (`#14110A` / `#FAF6EC`) before first paint.
- `prefers-reduced-motion: reduce` disables drawer/typing transitions and smooth scrolling.

## 5. Verification

```bash
cd apps/web && npm run build && cd ../..
xiona serve --host 0.0.0.0 --port 8420        # terminal 1
python3 scripts/verify_ui.py                   # 19 functional desktop/RTL checks (terminal 2)
python3 scripts/verify_responsive.py           # 14 responsive/Glisse/theme/brand/RTL check groups
```

`verify_ui.py` covers brand assets, public Glisse tokens + aurora backdrop + SVG icon hygiene, generation `Modal` controls (preset segments, temperature `Slider`, max-tokens `Stepper`, learning `Switch`), real SSE & memory flows, honest 507 RAM gating, LoRA `Stepper` controls, honest capability matrix & 503 inpainting, FA RTL chat, and `ConfirmDialog` cancel/delete — asserting **zero unexpected console errors, zero unexpected failed requests, and zero external network requests** (`01_*.png`–`09_*.png`).

`verify_responsive.py` probes `1440×900`, `1024×768`, `834×1112`, `390×844`, `360×800` (Persian & Arabic RTL), `844×390`, and `320×640` in dark + light themes: overflow & `.models-table-wrap` clip guards, drawer focus/docking, settled lens alignment (`wait_selection_rest`, resolving tokens/state on the inner `.lg-tab-bar` / `.lg-segmented`), slider fill/thumb consistency, content-fitted phone `Sheet`, mirrored RTL `Select` chevron, 320×640 hero fit + icon-only Send, no ghost SSE sessions, and zero external requests (`10_*.png`–`21_*.png`). Shared probes live in `scripts/e2e_glisse.py`.
