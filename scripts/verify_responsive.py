"""Responsive, RTL, theme, brand & Glisse lens-geometry verification for the XIONA web UI.

Exercises real viewports (desktop, compact laptop, tablet, phones, short landscape)
in dark + light gold themes and LTR + RTL directions against a live server.

Usage:
    LD_LIBRARY_PATH=/tmp/pwlibs/usr/lib/x86_64-linux-gnu \
        python scripts/verify_responsive.py --base-url http://127.0.0.1:8420
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Browser, BrowserContext, Page, expect, sync_playwright

from e2e_glisse import (
    assert_glisse_theme,
    assert_segment_alignment,
    assert_slider_axis_consistent,
    assert_svg_icons,
    assert_tabbar_selected_aligned,
    ensure_model_loaded,
)

TABS = ["chat", "memory", "models", "learning", "system"]
NAV_NAMES = {"chat": "Chat", "memory": "Memory", "models": "Models", "learning": "Learning", "system": "System"}

# JS probe: document-level overflow + visible elements spilling outside the viewport.
# Hidden off-canvas drawer is skipped via visibility/display checks.
OVERFLOW_PROBE = """
() => {
  const vw = window.innerWidth;
  const docOverflow = Math.max(
    document.documentElement.scrollWidth,
    document.body.scrollWidth
  ) - vw;
  const bad = [];
  const els = document.querySelectorAll(
    '.mobile-topbar, .mobile-tabbar, .main-area, .chat-layout, .chat-toolbar, .composer, ' +
    '.panel-stack, .glass-card, .stat-grid, .two-col, .cap-grid, .inline-form, .row-between, ' +
    '.notice-card, .error-banner, .empty-state, .msg-row, .models-table tr, .memory-filters, ' +
    '.memory-row, .file-field, .train-params, .panel-header'
  );
  for (const el of els) {
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) continue;
    if (r.left < -1.5 || r.right > vw + 1.5) {
      bad.push({
        cls: (el.className || '').toString().slice(0, 70),
        left: Math.round(r.left * 10) / 10,
        right: Math.round(r.right * 10) / 10,
        vw,
      });
    }
  }
  return { docOverflow, bad };
}
"""


def assert_no_overflow(page: Page, label: str) -> None:
    res = page.evaluate(OVERFLOW_PROBE)
    assert res["docOverflow"] <= 1, f"[{label}] document horizontal overflow: {res}"
    assert not res["bad"], f"[{label}] elements outside viewport: {res['bad'][:5]}"
    # Models catalog must never clip its Actions column (table >=1341px, labeled cards below).
    wrap = page.locator(".models-table-wrap")
    if wrap.count() and wrap.is_visible():
        dims = wrap.evaluate("el => ({ cw: el.clientWidth, sw: el.scrollWidth })")
        assert dims["sw"] <= dims["cw"] + 1, f"[{label}] models catalog clipped horizontally: {dims}"


def is_rtl(page: Page) -> bool:
    return page.locator("html").get_attribute("dir") == "rtl"


def tab_locator(page: Page, tab: str):
    idx = TABS.index(tab)
    dom_idx = (len(TABS) - 1 - idx) if is_rtl(page) else idx
    return page.locator("nav.mobile-tabbar [role='tab']").nth(dom_idx)


def goto_tab(page: Page, tab: str, mobile: bool) -> None:
    if mobile:
        loc = tab_locator(page, tab)
        loc.click()
        expect(loc).to_have_attribute("data-selected", "")
    else:
        page.locator(".nav-item").filter(has_text=NAV_NAMES[tab]).click()
    page.wait_for_timeout(160)


def assert_visual_tab_order_rtl(page: Page) -> None:
    centers = page.evaluate(
        """() => [...document.querySelectorAll('nav.mobile-tabbar [role="tab"]')]
          .map(el => { const r = el.getBoundingClientRect(); return (r.left + r.right) / 2; })"""
    )
    assert len(centers) == 5, centers
    assert all(a < b for a, b in zip(centers, centers[1:])), f"DOM tabs must run left->right: {centers}"
    # Reversed items + dir=ltr lens host => rightmost tab is Chat, leftmost is System.
    chat_box = tab_locator(page, "chat").bounding_box()
    sys_box = tab_locator(page, "system").bounding_box()
    assert chat_box and sys_box and chat_box["x"] > sys_box["x"] + 150, (chat_box, sys_box)


def run(base_url: str, out_dir: Path) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    checks: dict[str, object] = {}
    console_errors: list[str] = []
    page_errors: list[str] = []
    external_requests: list[str] = []
    run_tag = f"R{int(time.time()) % 100000}"  # unique per run so reruns never collide with history

    def make_context(browser: Browser, **kwargs) -> BrowserContext:
        ctx = browser.new_context(**kwargs)
        ctx.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        ctx.on("pageerror", lambda e: page_errors.append(str(e)))
        ctx.on(
            "request",
            lambda req: external_requests.append(req.url)
            if not (req.url.startswith(base_url) or req.url.startswith(("data:", "blob:", "about:")))
            else None,
        )
        return ctx

    # 1. Static brand, aurora backdrops & PWA assets served locally by FastAPI from dist/
    for path, ctype in [
        ("/favicon.ico", "image/"),
        ("/apple-touch-icon.png", "image/png"),
        ("/brand/favicon-32.png", "image/png"),
        ("/brand/xiona-mark-96.png", "image/png"),
        ("/brand/xiona-mark-256.png", "image/png"),
        ("/brand/icon-192.png", "image/png"),
        ("/brand/icon-512.png", "image/png"),
        ("/brand/icon-maskable-512.png", "image/png"),
        ("/brand/aurora-dark.webp", "image/webp"),
        ("/brand/aurora-light.webp", "image/webp"),
        ("/manifest.webmanifest", "application/manifest+json"),
    ]:
        with urllib.request.urlopen(base_url + path, timeout=10) as resp:
            body = resp.read()
            got = resp.headers.get("Content-Type", "")
            assert resp.status == 200 and len(body) > 100, f"{path}: {resp.status} {len(body)}B"
            assert ctype in got or (path.endswith(".webmanifest") and "json" in got), f"{path}: {got}"
    checks["brand_and_pwa_assets_http_ok"] = True

    # Hermetic starting state: make sure the Profile-A-safe 0.5B model is loaded if RAM allows.
    ensure_model_loaded(base_url)

    with sync_playwright() as p, closing(p.chromium.launch()) as browser:

        # ---------------------------------------------------------- A. Desktop dark & light
        ctx = make_context(browser, viewport={"width": 1440, "height": 900}, color_scheme="dark")
        page = ctx.new_page()
        page.add_init_script("localStorage.setItem('xiona_ui_lang', 'en'); localStorage.setItem('xiona_theme', 'dark');")
        page.goto(base_url, wait_until="networkidle")
        expect(page.locator(".active-model-mini")).to_contain_text("qwen2.5-0.5b", timeout=15000)
        assert page.locator(".mobile-topbar").is_hidden()
        assert page.locator(".mobile-tabbar").is_hidden()
        assert page.locator(".sidebar").is_visible()
        assert_glisse_theme(page, "dark")
        assert_svg_icons(page, minimum=18)
        for t in TABS:
            goto_tab(page, t, mobile=False)
            assert_no_overflow(page, f"desktop-dark-{t}")
        goto_tab(page, "chat", mobile=False)
        page.screenshot(path=str(out_dir / "10_desktop_dark_gold.png"))
        checks["desktop_dark_all_panels_no_overflow"] = True

        # Theme toggle -> light ivory + gold, public --lg-* tokens, aurora-light & meta theme-color update too
        page.locator(".sidebar .theme-toggle").click()
        assert_glisse_theme(page, "light")
        for t in ["models", "learning", "system", "chat"]:
            goto_tab(page, t, mobile=False)
            assert_no_overflow(page, f"desktop-light-{t}")
        page.screenshot(path=str(out_dir / "11_desktop_light_gold.png"))
        checks["desktop_light_theme_and_meta_color"] = True

        # Compact laptop 1024x768 keeps persistent sidebar without overflow
        page.set_viewport_size({"width": 1024, "height": 768})
        page.wait_for_timeout(200)
        assert page.locator(".mobile-topbar").is_hidden()
        for t in ["chat", "models", "learning", "system"]:
            goto_tab(page, t, mobile=False)
            assert_no_overflow(page, f"laptop-1024-{t}")
        checks["laptop_1024_no_overflow"] = True
        ctx.close()

        # ---------------------------------------------------------- B. Tablet 834x1112 drawer
        ctx = make_context(browser, viewport={"width": 834, "height": 1112}, color_scheme="dark")
        page = ctx.new_page()
        page.add_init_script("localStorage.setItem('xiona_ui_lang', 'en'); localStorage.setItem('xiona_theme', 'dark');")
        page.goto(base_url, wait_until="networkidle")
        expect(page.locator(".mobile-topbar")).to_be_visible()
        expect(page.locator(".mobile-tabbar")).to_be_visible()
        scrim = page.locator(".lg-sidebar-scrim")
        assert scrim.evaluate("el => getComputedStyle(el).pointerEvents") == "none", "closed drawer scrim blocks the app"
        for t in TABS:
            page.locator("[data-testid='nav-toggle']").click()
            expect(page.locator(".lg-sidebar[data-mobile]")).to_have_attribute("data-state", "expanded")
            assert scrim.evaluate("el => getComputedStyle(el).pointerEvents") == "auto", "open drawer scrim is not interactive"
            page.locator(".nav-item").filter(has_text=NAV_NAMES[t]).click()
            expect(page.locator(".lg-sidebar[data-mobile]")).to_have_attribute("data-state", "collapsed")
            assert_no_overflow(page, f"tablet-{t}")
        # Escape & backdrop close + focus restoration
        page.locator("[data-testid='nav-toggle']").click()
        expect(page.locator(".sidebar [data-lg-sidebar-row][aria-current='page']")).to_be_focused()
        page.keyboard.press("Escape")
        expect(page.locator(".lg-sidebar[data-mobile]")).to_have_attribute("data-state", "collapsed")
        expect(page.locator("[data-testid='nav-toggle']")).to_be_focused()
        page.locator("[data-testid='nav-toggle']").click()
        page.screenshot(path=str(out_dir / "12_tablet_drawer_dark.png"))
        page.locator(".lg-sidebar-scrim").click(position={"x": 780, "y": 500})
        expect(page.locator(".lg-sidebar[data-mobile]")).to_have_attribute("data-state", "collapsed")
        checks["tablet_drawer_escape_backdrop_focus"] = True
        ctx.close()

        # ---------------------------------------------------------- C. Phone 390x844 dark + light + chat
        ctx = make_context(
            browser,
            viewport={"width": 390, "height": 844},
            color_scheme="dark",
            device_scale_factor=2,
            is_mobile=True,
            has_touch=True,
        )
        page = ctx.new_page()
        page.add_init_script("localStorage.setItem('xiona_ui_lang', 'en'); localStorage.setItem('xiona_theme', 'dark');")
        page.goto(base_url, wait_until="networkidle")
        expect(page.locator(".mobile-tabbar")).to_be_visible()
        assert_glisse_theme(page, "dark")
        page.wait_for_timeout(500)

        # All 5 sections via bottom LiquidTabBar: full-width slot + settled lens under each active tab
        for t in ["memory", "models", "learning", "system", "chat"]:
            goto_tab(page, t, mobile=True)
            m = assert_tabbar_selected_aligned(page)
            assert m["count"] == 5
            assert_no_overflow(page, f"phone390-dark-{t}")
        # Toolbar controls are real interactions, not merely visible hit targets.
        memory_switch = page.locator(".toolbar-switch .lg-switch")
        memory_before = memory_switch.get_attribute("aria-checked")
        memory_switch.click()
        expect(memory_switch).to_have_attribute("aria-checked", "true" if memory_before == "false" else "false")
        lang_picker = page.locator(".lang-control .lg-combobox-field")
        lang_picker.click()
        german_option = page.get_by_role("option", name="Deutsch")
        expect(german_option).to_be_visible()
        german_option.click()
        expect(lang_picker).to_have_value("Deutsch")

        # Single-row compact toolbar + iOS anti-zoom 16px composer + composer clear of tab bar
        tb_h = page.locator(".chat-toolbar").bounding_box()["height"]
        assert tb_h <= 42, f"mobile chat toolbar wrapped to {tb_h}px"
        assert page.evaluate("getComputedStyle(document.querySelector('.composer textarea')).fontSize") == "16px"
        comp = page.locator(".composer").bounding_box()
        tabs = page.locator(".mobile-tabbar").bounding_box()
        assert comp and tabs and comp["y"] + comp["height"] <= tabs["y"] + 1, (comp, tabs)
        checks["phone_bottom_tabs_and_composer_clearance"] = True
        page.screenshot(path=str(out_dir / "13_mobile_chat_dark.png"))

        # Content-fitted Glisse Sheet on phone: aligned preset thumb + consistent slider axis + visible stepper output
        page.locator("[data-testid='gen-settings']").click()
        sheet = page.locator("dialog.lg-sheet[open] .lg-sheet-panel")
        expect(sheet).to_be_visible(timeout=5000)
        assert assert_segment_alignment(page, ".preset-segments") == 3
        assert_slider_axis_consistent(page, ".gen-settings-body .lg-slider")
        expect(page.locator(".gen-settings-body .stepper-output")).to_be_visible()
        sh = sheet.bounding_box()
        assert sh and sh["height"] < 844 * 0.72, f"sheet should fit its content, not leave dead space: {sh}"
        assert_no_overflow(page, "phone390-settings-sheet")
        page.screenshot(path=str(out_dir / "19_mobile_settings_sheet_dark.png"))
        page.locator("dialog.lg-sheet[open]").get_by_role("button", name="Done").click()
        expect(sheet).to_be_hidden(timeout=5000)

        # Memory filter SegmentedControl full-width slots & settled thumb on phone
        goto_tab(page, "memory", mobile=True)
        assert assert_segment_alignment(page, ".memory-filters .lg-segmented") == 4
        page.locator(".memory-filters [role='radio']").first.click()
        assert_no_overflow(page, "phone390-memory-filtered")
        goto_tab(page, "chat", mobile=True)
        checks["glisse_phone_generation_sheet_and_ltr_lenses"] = True

        # Real deterministic memory turn on mobile (no LLM latency) -> confirmation + composer intact
        ta = page.locator(".composer textarea")
        ta.fill("Remember that my preferred coffee is light roast pour-over.")
        ta.press("Enter")
        expect(page.locator(".msg-row.assistant").last).to_contain_text(
            "Saved to your approved personal memory", timeout=15000
        )
        assert_no_overflow(page, "phone390-after-turn")

        # Models rendered as stacked cards; header clipped; actions inside viewport
        goto_tab(page, "models", mobile=True)
        thead_clip = page.locator(".models-table thead").evaluate("el => getComputedStyle(el).clip || getComputedStyle(el).clipPath")
        assert thead_clip and thead_clip != "none", thead_clip
        row0 = page.locator(".models-table tbody tr").first
        assert row0.get_by_role("button", name="Load").count() + row0.locator(".badge-green", has_text="loaded").count() >= 1
        page.locator("[data-testid='theme-toggle']").first.click()
        assert_glisse_theme(page, "light")
        for t in ["models", "memory", "learning", "system", "chat"]:
            goto_tab(page, t, mobile=True)
            assert_tabbar_selected_aligned(page)
            assert_no_overflow(page, f"phone390-light-{t}")
        goto_tab(page, "models", mobile=True)
        page.screenshot(path=str(out_dir / "14_mobile_models_light_cards.png"))
        goto_tab(page, "chat", mobile=True)
        page.screenshot(path=str(out_dir / "15_mobile_chat_light.png"))
        checks["phone_light_all_panels_and_model_cards"] = True

        # System panel img2img file pickers stay inside viewport on phone
        goto_tab(page, "system", mobile=True)
        page.locator(".panel-stack").evaluate("el => el.scrollTo(0, el.scrollHeight)")
        page.wait_for_timeout(150)
        assert_no_overflow(page, "phone390-system-scrolled")
        page.screenshot(path=str(out_dir / "16_mobile_system_light.png"))
        ctx.close()

        # ---------------------------------------------------------- D. Small phone 360x800 RTL (Persian & Arabic)
        for lang, chat_word, sys_word in [("fa", "گفتگو", "سیستم"), ("ar", "محادثة", "النظام")]:
            ctx = make_context(
                browser,
                viewport={"width": 360, "height": 800},
                color_scheme="dark",
                device_scale_factor=2,
                is_mobile=True,
                has_touch=True,
            )
            page = ctx.new_page()
            page.add_init_script(f"localStorage.setItem('xiona_ui_lang', '{lang}'); localStorage.setItem('xiona_theme', 'dark');")
            page.goto(base_url, wait_until="networkidle")
            expect(page.locator("html")).to_have_attribute("dir", "rtl")
            assert_glisse_theme(page, "dark")
            page.wait_for_timeout(500)
            assert_visual_tab_order_rtl(page)
            expect(tab_locator(page, "chat")).to_contain_text(chat_word)
            expect(tab_locator(page, "system")).to_contain_text(sys_word)
            for t in TABS:
                goto_tab(page, t, mobile=True)
                assert_tabbar_selected_aligned(page)
                assert_no_overflow(page, f"phone360-{lang}-{t}")
            goto_tab(page, "chat", mobile=True)
            # Single-row RTL toolbar + mirrored Select chevron on the inline-end (left) side
            assert page.locator(".chat-toolbar").bounding_box()["height"] <= 42
            chev = page.evaluate(
                """() => { const s = document.querySelector('.lang-control .lg-combobox').getBoundingClientRect();
                    const c = document.querySelector('.lang-control .lg-combobox-toggle > svg').getBoundingClientRect();
                    return { gapLeft: c.left - s.left, gapRight: s.right - c.right }; }"""
            )
            assert chev["gapLeft"] < chev["gapRight"], f"RTL Select chevron not mirrored: {chev}"

            # RTL generation Sheet: reversed preset labels (right->left) with LTR lens math + consistent slider axis
            page.locator("[data-testid='gen-settings']").click()
            expect(page.locator("dialog.lg-sheet[open] .lg-sheet-panel")).to_be_visible(timeout=5000)
            assert assert_segment_alignment(page, ".preset-segments") == 3
            radios = page.locator(".preset-segments [role='radio']")
            assert radios.nth(2).bounding_box()["x"] > radios.nth(0).bounding_box()["x"] + 120
            assert_slider_axis_consistent(page, ".gen-settings-body .lg-slider")
            assert_no_overflow(page, f"phone360-{lang}-settings-sheet")
            if lang == "fa":
                expect(page.locator(".gen-settings-body")).to_contain_text("نسخه بعدی داده آموزشی")
                page.screenshot(path=str(out_dir / "20_mobile_fa_settings_sheet_rtl.png"))
            page.keyboard.press("Escape")
            expect(page.locator("dialog.lg-sheet[open] .lg-sheet-panel")).to_be_hidden(timeout=5000)

            # RTL memory status SegmentedControl: All on the right, Rejected on the left, thumb aligned on every stop
            goto_tab(page, "memory", mobile=True)
            assert assert_segment_alignment(page, ".memory-filters .lg-segmented") == 4
            seg_boxes = page.evaluate(
                """() => [...document.querySelectorAll('.memory-filters [role="radio"]')]
                  .map(el => el.getBoundingClientRect().left)"""
            )
            assert all(a < b for a, b in zip(seg_boxes, seg_boxes[1:])), seg_boxes
            page.locator(".memory-filters [role='radio']").nth(3).click()  # All (rightmost in RTL)
            goto_tab(page, "chat", mobile=True)
            if lang == "fa":
                page.screenshot(path=str(out_dir / "17_mobile_fa_rtl_dark.png"))
                ta = page.locator(".composer textarea")
                ta.fill(f"یادت باشه که کد بسته چای زعفرانی مورد علاقه من {run_tag} است.")
                ta.press("Enter")
                expect(page.locator(".msg-row.assistant").last).to_contain_text(
                    "در حافظه شخصی تأییدشده ذخیره شد", timeout=15000
                )
                assert_no_overflow(page, "phone360-fa-after-turn")
                with urllib.request.urlopen(base_url + "/api/v1/sessions?limit=40", timeout=10) as resp:
                    fa_sessions = [
                        s for s in json.loads(resp.read().decode("utf-8"))["sessions"]
                        if run_tag in (s.get("title") or "")
                    ]
                assert len(fa_sessions) == 1 and fa_sessions[0]["message_count"] == 2, fa_sessions
                checks["no_ghost_empty_session_on_memory_sse"] = True
                # Drawer opens from the RIGHT in RTL, then light theme + language switch works
                page.locator("[data-testid='nav-toggle']").click()
                expect(page.locator(".sidebar [data-lg-sidebar-row][aria-current='page']")).to_be_focused()
                page.wait_for_timeout(260)
                box = page.locator(".sidebar").bounding_box()
                assert box and abs((box["x"] + box["width"]) - 360) <= 2, f"RTL drawer should dock right: {box}"
                page.locator(".sidebar .theme-toggle").click()
                assert_glisse_theme(page, "light")
                page.screenshot(path=str(out_dir / "18_mobile_fa_drawer_light.png"))
                page.locator("[data-testid='nav-close']").click()
                expect(page.locator(".lg-sidebar[data-mobile]")).to_have_attribute("data-state", "collapsed")
            checks[f"phone_360_{lang}_rtl_no_overflow_and_turn"] = True
            ctx.close()
        checks["glisse_rtl_tabbar_segmented_and_slider_alignment"] = True

        # ---------------------------------------------------------- E. Short landscape 844x390 + tiny 320x640
        for w, h in [(844, 390), (320, 640)]:
            ctx = make_context(
                browser, viewport={"width": w, "height": h}, color_scheme="dark", is_mobile=True, has_touch=True
            )
            page = ctx.new_page()
            page.add_init_script("localStorage.setItem('xiona_ui_lang', 'en'); localStorage.setItem('xiona_theme', 'dark');")
            page.goto(base_url, wait_until="networkidle")
            page.wait_for_timeout(400)
            mobile_tabs = w <= 640
            for t in ["chat", "models", "learning", "system"]:
                if mobile_tabs:
                    goto_tab(page, t, mobile=True)
                    assert_tabbar_selected_aligned(page)
                else:
                    page.locator("[data-testid='nav-toggle']").click()
                    page.locator(".nav-item").filter(has_text=NAV_NAMES[t]).click()
                page.wait_for_timeout(150)
                assert_no_overflow(page, f"{w}x{h}-{t}")
            if mobile_tabs:
                goto_tab(page, "chat", mobile=True)
                # 320x640: icon-only Send with accessible name, 16px anti-zoom input, unclipped empty hero
                expect(page.locator(".composer-send")).to_have_attribute("data-icon", "only")
                expect(page.locator(".composer-send")).to_have_attribute("aria-label", "Send")
                assert page.evaluate("getComputedStyle(document.querySelector('.composer textarea')).fontSize") == "16px"
                fit = page.evaluate(
                    """() => {
                      const sc = document.querySelector('.messages-scroll');
                      const hero = document.querySelector('.empty-hero').getBoundingClientRect();
                      const tb = document.querySelector('.chat-toolbar').getBoundingClientRect();
                      const cp = document.querySelector('.composer').getBoundingClientRect();
                      const es = document.querySelector('.empty-state').getBoundingClientRect();
                      return { scrollTop: sc.scrollTop, heroTop: hero.top, tbBottom: tb.bottom, esBottom: es.bottom, cpTop: cp.top };
                    }"""
                )
                assert fit["scrollTop"] == 0 and fit["heroTop"] >= fit["tbBottom"] - 1, f"empty hero clipped: {fit}"
                assert fit["esBottom"] <= fit["cpTop"] + 1, f"empty state hidden under composer: {fit}"
                composer_field_h = page.locator(".composer-field").bounding_box()["height"]
                assert composer_field_h <= 40, f"compact composer grew unexpectedly: {composer_field_h}px"
                page.screenshot(path=str(out_dir / "21_tiny_320x640_dark.png"))
                # The compact settings trigger must remain on-screen and open its Sheet.
                page.locator("[data-testid='gen-settings']").click()
                expect(page.locator("dialog.lg-sheet[open] .lg-sheet-panel")).to_be_visible(timeout=5000)
                page.keyboard.press("Escape")
                expect(page.locator("dialog.lg-sheet[open]")).to_have_count(0, timeout=5000)
            checks[f"viewport_{w}x{h}_no_overflow"] = True
            ctx.close()

        checks["unexpected_console_errors"] = [
            e for e in console_errors + page_errors if "Failed to load resource" not in e
        ]
        checks["zero_external_network_requests"] = external_requests

    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8420")
    ap.add_argument("--out", type=Path, default=Path("docs/screenshots"))
    args = ap.parse_args()
    res = run(args.base_url.rstrip("/"), args.out)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    bad = [k for k, v in res.items() if v is False or (isinstance(v, list) and v)]
    if bad:
        raise SystemExit(f"Responsive checks failed: {bad}")
    print(f"ALL_RESPONSIVE_CHECKS_OK ({sum(1 for v in res.values() if v is True)} passed)")


if __name__ == "__main__":
    main()
