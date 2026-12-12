"""Shared Playwright probes for XIONA's Glisse UI (tokens, backdrop, SVG icons, lens geometry).

Used by scripts/verify_ui.py and scripts/verify_responsive.py against a live server.
"""
from __future__ import annotations

import json
import time

from playwright.sync_api import Page, expect

# Theme -> expected documented public tokens (styles.css) + local aurora wallpaper + meta color.
THEME_EXPECTATIONS = {
    "dark": {
        "accent": "#fccd07",
        "lg_fill": "#9c4900",  # deep bronze keeps Glisse's white filled-button label >= 4.8:1 in all states
        "lg_on": "#9c4900",
        "meta": "#14110a",
    },
    "light": {
        "accent": "#f7c600",
        "lg_fill": "#9b3d01",
        "lg_on": "#9b3d01",
        "meta": "#faf6ec",
    },
}

LEGACY_TEXT_GLYPHS = set("✕✖☰⚙🗑🔒🌙☀↑↓")


def css_token(page: Page, name: str, selector: str = "html") -> str:
    return page.evaluate(
        "([sel, prop]) => getComputedStyle(document.querySelector(sel)).getPropertyValue(prop).trim()",
        [selector, name],
    )


def assert_glisse_theme(page: Page, theme: str) -> None:
    exp = THEME_EXPECTATIONS[theme]
    expect(page.locator("html")).to_have_attribute("data-theme", theme)
    assert css_token(page, "--accent").lower() == exp["accent"], css_token(page, "--accent")
    assert css_token(page, "--lg-fill").lower() == exp["lg_fill"], css_token(page, "--lg-fill")
    assert css_token(page, "--lg-on").lower() == exp["lg_on"], css_token(page, "--lg-on")
    assert css_token(page, "--lg-corner-shape").lower() == "squircle", css_token(page, "--lg-corner-shape")
    expect(page.locator("#meta-theme-color")).to_have_attribute("content", exp["meta"])
    bg = page.evaluate(
        "getComputedStyle(document.querySelector('[data-glisse-backdrop]')).backgroundImage"
    )
    assert f"aurora-{theme}.webp" in bg, f"expected same-origin aurora-{theme}.webp backdrop, got {bg}"


def assert_svg_icons(page: Page, minimum: int = 10) -> int:
    audit = page.evaluate(
        """(legacy) => {
          const icons = [...document.querySelectorAll('svg[data-xi]')];
          const named = icons.filter(s => (s.getAttribute('data-xi') || '').length > 1);
          const exposed = icons.filter(s => s.getAttribute('aria-hidden') !== 'true').length;
          const badButtons = [...document.querySelectorAll('button')]
            .filter(b => b.getBoundingClientRect().width > 0 && !b.querySelector('svg, img'))
            .map(b => (b.textContent || '').trim())
            .filter(txt => txt.length <= 2 && [...txt].some(ch => legacy.includes(ch)));
          return { total: icons.length, named: named.length, exposed, badButtons };
        }""",
        list(LEGACY_TEXT_GLYPHS),
    )
    assert audit["named"] >= minimum, f"too few named SVG icons: {audit}"
    assert audit["exposed"] == 0, f"decorative SVG icons missing aria-hidden: {audit}"
    assert not audit["badButtons"], f"legacy text-glyph buttons remain: {audit}"
    return int(audit["named"])


RESOLVE_CONTROL = (
    "const host = document.querySelector(sel); "
    "const el = host && (host.matches('.lg-tab-bar, .lg-segmented') "
    "? host : host.querySelector('.lg-tab-bar, .lg-segmented') || host);"
)


def settle_lens(page: Page, scope: str) -> None:
    """Wait until Glisse's press-lift spring releases, then let translateX rest."""
    page.wait_for_function(
        f"sel => {{ {RESOLVE_CONTROL} return el && !el.hasAttribute('data-lifted'); }}",
        arg=scope,
        timeout=5000,
    )
    page.wait_for_timeout(280)


def measure_selection(page: Page, scope: str, role: str, index: int) -> dict[str, float]:
    raw = page.evaluate(
        """({ scope, role, index }) => {
          const host = document.querySelector(scope);
          if (!host) return { error: 'missing ' + scope };
          const root = host.matches('.lg-tab-bar, .lg-segmented')
            ? host : (host.querySelector('.lg-tab-bar, .lg-segmented') || host);
          const items = [...root.querySelectorAll('[role="' + role + '"]')];
          const item = items[index];
          const marker = root.querySelector('.lg-segmented-thumb') || root.querySelector('.lg-tab-tint');
          if (!item || !marker) return { error: 'missing item/marker in ' + scope };
          const r = item.getBoundingClientRect();
          const m = marker.getBoundingClientRect();
          const track = root.getBoundingClientRect();
          const inset = parseFloat(getComputedStyle(root).getPropertyValue('--lg-tab-inset')) || 0;
          const selectedIdx = items.findIndex(el => el.hasAttribute('data-selected'));
          return {
            count: items.length,
            selectedIdx,
            delta: Math.abs((r.left + r.right) / 2 - (m.left + m.right) / 2),
            itemW: r.width,
            expectedW: (track.width - 2 * inset) / items.length,
            trackW: track.width,
            markerW: m.width,
          };
        }""",
        {"scope": scope, "role": role, "index": index},
    )
    assert "error" not in raw, raw
    return json.loads(json.dumps(raw))


def _at_rest(page: Page, scope: str, role: str, index: int, tol: float) -> bool:
    m = measure_selection(page, scope, role, index)
    return (
        m["selectedIdx"] == index
        and m["delta"] <= tol
        and abs(m["itemW"] - m["expectedW"]) <= 1.5
    )


def wait_selection_rest(
    page: Page, scope: str, role: str, index: int, tol: float = 2.0, timeout_ms: float = 4000
) -> dict[str, float]:
    """Glisse's travel spring can outlast data-lifted; wait for two consecutive in-tolerance frames."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    page.wait_for_function(
        f"sel => {{ {RESOLVE_CONTROL} return el && !el.hasAttribute('data-lifted'); }}",
        arg=scope,
        timeout=timeout_ms,
    )
    last: dict[str, float] = {}
    while time.monotonic() < deadline:
        if _at_rest(page, scope, role, index, tol):
            page.wait_for_timeout(50)
            if _at_rest(page, scope, role, index, tol):
                return measure_selection(page, scope, role, index)
        last = measure_selection(page, scope, role, index)
        page.wait_for_timeout(60)
    raise AssertionError(f"{scope}[{index}] selection did not settle within {tol}px: {last}")


def assert_segment_alignment(page: Page, scope: str, role: str = "radio", tol: float = 2.0) -> int:
    items = page.locator(f"{scope} [role='{role}']")
    count = items.count()
    assert count >= 2, f"{scope}: expected >= 2 {role} items, got {count}"
    for i in range(count):
        items.nth(i).click()
        wait_selection_rest(page, scope, role, i, tol=tol)
    return count


def assert_tabbar_selected_aligned(page: Page, scope: str = "nav.mobile-tabbar", tol: float = 2.0) -> dict[str, float]:
    idx = page.evaluate(
        "sel => [...document.querySelectorAll(sel + ' [role=\"tab\"]')].findIndex(el => el.hasAttribute('data-selected'))",
        scope,
    )
    assert idx >= 0, f"{scope}: no selected tab"
    return wait_selection_rest(page, scope, "tab", idx, tol=tol)


def assert_slider_axis_consistent(page: Page, scope: str, tol: float = 2.0) -> None:
    m = page.evaluate(
        """sel => {
          const s = document.querySelector(sel);
          const f = s.querySelector('.lg-slider-fill').getBoundingClientRect();
          const t = s.querySelector('.lg-slider-thumb').getBoundingClientRect();
          const inp = s.querySelector('input[type="range"]');
          return { fillEnd: f.right, thumbC: (t.left + t.right) / 2, dir: getComputedStyle(inp).direction, val: inp.value };
        }""",
        scope,
    )
    assert abs(m["fillEnd"] - m["thumbC"]) <= tol, f"{scope}: fill/thumb detached: {m}"
    assert m["dir"] == "ltr", f"{scope}: native range direction diverges from Glisse's LTR axis: {m}"


def ensure_model_loaded(base_url: str, model_id: str = "qwen2.5-0.5b-instruct-q4_k_m") -> None:
    """Hermetic starting state: load the Profile-A-safe model via API if none is active."""
    import urllib.request

    with urllib.request.urlopen(base_url + "/api/v1/system/status", timeout=10) as resp:
        st = json.loads(resp.read().decode("utf-8"))
    if st.get("models", {}).get("active_model_id"):
        return
    wait_model_fit(base_url, model_id, fits=True, timeout=20)
    req = urllib.request.Request(
        f"{base_url}/api/v1/models/load/{model_id}",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200, f"auto-load setup failed: {resp.status}"


def model_fits(base_url: str, model_id: str) -> bool:
    import urllib.request

    with urllib.request.urlopen(base_url + "/api/v1/models", timeout=10) as resp:
        models = json.loads(resp.read().decode("utf-8"))["models"]
    m = next(x for x in models if x["id"] == model_id)
    return bool(m["fits_current_budget"])


def wait_model_fit(
    base_url: str, model_id: str, fits: bool = True, timeout: float = 15.0
) -> None:
    """Wait until the server's live RAM gate reports the expected fit (post-unload / compositor spikes)."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = model_fits(base_url, model_id)
        if last is fits:
            return
        time.sleep(0.4)
    detail = ""
    try:
        with urllib.request.urlopen(base_url + "/api/v1/system/status", timeout=10) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        detail = (
            f" (available={st['hardware']['memory']['available_mb']} MB, "
            f"profile_budget={st['profile']['model_ram_budget_mb']} MB)"
        )
    except Exception:
        pass
    raise AssertionError(f"{model_id}: fits_current_budget stayed {last}, wanted {fits}{detail}")
