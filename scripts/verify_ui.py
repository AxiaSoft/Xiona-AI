"""End-to-end browser verification of the live XIONA SPA against a running server.

Covers the Glisse redesign (tokens, same-origin aurora backdrop, SVG icons, settled
lens geometry, generation Modal controls, ConfirmDialog) plus chat SSE, memory
approval, RAM gating, learning/eval, multimodal honesty and Persian RTL.

Usage:
    python scripts/verify_ui.py --base-url http://127.0.0.1:8420 --out docs/screenshots
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import re
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from e2e_glisse import (
    assert_glisse_theme,
    assert_segment_alignment,
    assert_slider_axis_consistent,
    assert_svg_icons,
    ensure_model_loaded,
    model_fits,
    wait_model_fit,
)


MODEL_05 = "qwen2.5-0.5b-instruct-q4_k_m"
LOW_RAM_CHROMIUM_ARGS = ["--single-process", "--no-zygote", "--disable-dev-shm-usage"]


def new_context(browser, base_url, console_errors, failed_requests, external_requests):
    context = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="dark")
    context.add_init_script("localStorage.setItem('xiona_ui_lang', 'en'); localStorage.setItem('xiona_theme', 'dark');")
    context.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    context.on(
        "requestfailed",
        lambda req: failed_requests.append(f"{req.method} {req.url}: {req.failure}"),
    )
    context.on(
        "request",
        lambda req: external_requests.append(req.url)
        if not (req.url.startswith(base_url) or req.url.startswith(("data:", "blob:", "about:")))
        else None,
    )
    return context


def run_post_models(page, out_dir: Path, run_tag: str, checks: dict) -> None:
    """Part 2: requires qwen2.5-0.5b active (runs in the same or a fresh post-gate browser)."""
    # 7. Learning panel: run evaluations -> metrics 100.0% rendered as inset StatCards inside the report card
    page.locator(".nav-item").filter(has_text="Learning").click()
    page.get_by_role("button", name="Run fast evals").first.click()
    expect(page.locator(".main-area")).to_contain_text("Latest evaluation report", timeout=20000)
    expect(page.locator(".main-area")).to_contain_text("100.0%", timeout=10000)
    assert page.locator(".main-area .stat-card.inset").count() == 4
    checks["learning_evals_rendered"] = True
    page.screenshot(path=str(out_dir / "06_learning_panel.png"), full_page=False)

    # 7b. LoRA mode exposes base checkpoint picker + rank/alpha Steppers; lr is the single numeric Input
    training_mode = page.get_by_role("combobox", name="Training mode")
    training_mode.click()
    page.get_by_role("option", name=re.compile("LoRA fine-tune")).click()
    expect(page.get_by_role("combobox", name="Base XIONA checkpoint")).to_be_visible()
    expect(page.locator(".main-area input[type='number']")).to_have_count(0)
    expect(page.get_by_role("group", name="Learning rate (lr)")).to_be_visible()
    expect(page.get_by_role("group", name="Context window override (tokens)")).to_be_visible()
    rank_group = page.locator(".main-area [role='group'][aria-label='LoRA rank']")
    expect(rank_group).to_be_visible()
    expect(page.locator(".main-area [role='group'][aria-label='LoRA alpha']")).to_be_visible()
    expect(page.locator(".main-area [role='group'][aria-label='Vocabulary size']")).to_have_count(0)
    rank_out = rank_group.locator("xpath=..").locator(".stepper-output")
    expect(rank_out).to_have_text("8")
    rank_group.get_by_role("button", name="Increase").click()
    expect(rank_out).to_have_text("9")
    training_mode.click()
    page.get_by_role("option", name=re.compile("From random init")).click()
    expect(page.locator(".main-area [role='group'][aria-label='Vocabulary size']")).to_be_visible()
    checks["lora_mode_controls"] = True

    # 8. System panel: honest capability matrix (inset hardware StatCards) & unavailable multimodal engines
    page.locator(".nav-item").filter(has_text="System").click()
    expect(page.locator(".main-area")).to_contain_text("Honest Capability Matrix", timeout=10000)
    expect(page.locator(".cap-item.off").first).to_be_visible(timeout=10000)
    assert page.locator(".main-area .stat-card.inset").count() == 4
    checks["system_capability_matrix_honest"] = True

    # 8b. img2img / inpainting FileFields -> strength Slider -> Inpaint button -> honest 503 without weights
    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
    pickers = page.locator(".file-field input[accept='image/png,image/jpeg,image/webp']")
    expect(pickers).to_have_count(1, timeout=10000)
    pickers.first.set_input_files({"name": "base.png", "mimeType": "image/png", "buffer": png})
    expect(pickers).to_have_count(2, timeout=10000)
    expect(page.locator(".main-area input[aria-label='strength']")).to_be_visible()
    assert_slider_axis_consistent(page, ".main-area .img-edit-sub .lg-slider")
    pickers.nth(1).set_input_files({"name": "mask.png", "mimeType": "image/png", "buffer": png})
    inpaint_btn = page.get_by_role("button", name="Inpaint image")
    expect(inpaint_btn).to_be_enabled(timeout=10000)
    inpaint_btn.click()
    expect(page.locator(".main-area")).to_contain_text("unavailable", timeout=10000)
    checks["img2img_inpaint_upload_and_honest_503"] = True
    page.screenshot(path=str(out_dir / "07_system_panel.png"), full_page=False)

    # 9. Switch UI to Persian -> RTL layout + Persian chat turn
    ui_language = page.get_by_role("combobox", name="UI language")
    ui_language.click()
    page.get_by_role("option", name="فارسی").click()
    expect(page.locator("html")).to_have_attribute("dir", "rtl")
    checks["rtl_html_dir_fa"] = True
    page.locator(".nav-item").first.click()  # Chat tab in RTL
    page.locator(".new-session-btn").click()
    fa_composer = page.locator(".composer textarea")
    fa_composer.fill(f"یادت باشه که شهر محل زندگی من نورنبرگ {run_tag} است.")
    fa_composer.press("Enter")
    expect(page.locator(".msg-row.assistant").last).to_contain_text(
        "در حافظه شخصی تأییدشده ذخیره شد", timeout=15000
    )
    expect(page.locator(".msg-row.assistant").last).to_contain_text("نورنبرگ", timeout=10000)
    expect(page.locator(".composer-send")).to_be_visible(timeout=10000)
    checks["fa_rtl_memory_turn"] = True
    page.screenshot(path=str(out_dir / "08_chat_fa_rtl.png"), full_page=False)

    # 9b. Glisse ConfirmDialog: hover-reveal delete -> cancel keeps session -> confirm deletes it (no window.confirm)
    target = page.locator(".session-item").filter(has_text=run_tag).first
    expect(target).to_be_visible(timeout=10000)
    target.hover()
    del_btn = target.locator(".session-del")
    expect(del_btn).to_be_visible()
    del_btn.click()
    confirm = page.locator("dialog.lg-dialog[open]")
    expect(confirm).to_contain_text("این گفتگو حذف شود؟")
    expect(confirm).to_contain_text(run_tag)
    expect(confirm.locator("p p")).to_have_count(0)  # valid description markup
    confirm.get_by_role("button", name="انصراف", exact=True).click()
    expect(page.locator("dialog.lg-dialog[open]")).to_have_count(0, timeout=5000)
    expect(target).to_be_visible()
    target.hover()
    target.locator(".session-del").click()
    confirm = page.locator("dialog.lg-dialog[open]")
    confirm.locator(".lg-dialog-actions [data-destructive]").click()
    expect(page.locator("dialog.lg-dialog[open]")).to_have_count(0, timeout=10000)
    expect(page.locator(".session-item").filter(has_text=run_tag)).to_have_count(0, timeout=10000)
    checks["confirm_dialog_cancel_and_delete"] = True

    page.locator(".nav-item").filter(has_text="سیستم").click()
    page.screenshot(path=str(out_dir / "09_system_fa_rtl.png"), full_page=False)


def run(base_url: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    failed_requests: list[str] = []
    external_requests: list[str] = []
    checks: dict[str, bool | str | list[str]] = {}
    run_tag = f"U{int(time.time()) % 100000}"
    ensure_model_loaded(base_url)

    # Profile A caps a model at min(available - 192, available * 0.62): loading the 600 MB
    # 0.5B GGUF requires >= 968 MB available. Single-process Chromium cuts browser PSS by
    # ~45-80 MB so the UI unload -> 1.5B 507 -> 0.5B reload flow fits on a 1.9 GiB host.
    with sync_playwright() as p, closing(p.chromium.launch(args=LOW_RAM_CHROMIUM_ARGS)) as browser:
        context = new_context(browser, base_url, console_errors, failed_requests, external_requests)
        page = context.new_page()

        page.goto(base_url, wait_until="networkidle")
        expect(page.locator(".sidebar .brand-word")).to_have_text("xiona")
        expect(page.locator(".sidebar .brand-ai")).to_have_text("AI")
        assert page.locator(".sidebar .brand-mark img").evaluate("img => img.complete && img.naturalWidth > 0"), "brand logo failed to load"
        checks["brand_logo_loaded"] = True
        expect(page.locator(".active-model-mini")).to_contain_text("qwen2.5-0.5b", timeout=15000)
        checks["initial_load_and_autoload"] = True

        # 0. Glisse public tokens, same-origin aurora backdrop, SVG icon system (no legacy glyph buttons)
        assert_glisse_theme(page, "dark")
        icon_count = assert_svg_icons(page, minimum=18)
        assert icon_count >= 18
        checks["glisse_backdrop_tokens_and_svg_icons"] = True
        page.screenshot(path=str(out_dir / "01_chat_empty_en.png"), full_page=False)

        # 0b. Generation & learning Modal: preset SegmentedControl lens alignment, slider, stepper, opt-in switch
        page.locator("[data-testid='gen-settings']").click()
        modal = page.locator("dialog.lg-dialog[open]")
        expect(page.locator(".gen-settings-body")).to_be_visible(timeout=5000)
        expect(modal).to_have_count(1)
        assert assert_segment_alignment(page, ".preset-segments") == 3
        page.locator(".preset-segments [role='radio']").first.click()  # Precise -> 0.20
        temp_range = page.locator(".gen-settings-body input[type='range']")
        temp_range.press("Home")  # min=0 -> deterministic 0.5B sampling for the math turn below
        expect(page.locator(".gen-settings-body .slider-field output")).to_have_text("0.00")
        assert_slider_axis_consistent(page, ".gen-settings-body .lg-slider")
        tok_stepper = page.locator(".gen-settings-body [role='group'][aria-label='Max new tokens']")
        tok_out = page.locator(".gen-settings-body .stepper-output")
        expect(tok_out).to_have_text("256")
        tok_stepper.get_by_role("button", name="Decrease").click()
        expect(tok_out).to_have_text("240")
        tok_stepper.get_by_role("button", name="Increase").click()
        expect(tok_out).to_have_text("256")
        learn_sw = page.locator(".gen-settings-body").get_by_role("switch", name="Approve this turn for learning")
        learn_sw.click()
        expect(learn_sw).to_have_attribute("aria-checked", "true")
        learn_sw.click()
        expect(learn_sw).to_have_attribute("aria-checked", "false")
        modal.get_by_role("button", name="Done").click()
        expect(page.locator(".gen-settings-body")).to_be_hidden(timeout=5000)
        expect(page.locator(".gen-readout")).to_contain_text("T 0.00 · 256 tok")
        checks["glisse_generation_modal_controls"] = True

        # 1. English SSE math turn (temp=0 for deterministic 0.5B sampling)
        composer = page.locator(".composer textarea")
        composer.fill("What is 17 * 6? Answer with just the number.")
        composer.press("Enter")
        expect(page.locator(".msg-row.assistant").last).to_contain_text("102", timeout=30000)
        badge = page.locator(".msg-row.assistant .badge").last
        expect(badge).to_contain_text("External pretrained")
        expect(badge).to_have_attribute("title", re.compile("NOT trained by XIONA"))
        expect(page.locator(".composer-send")).to_be_visible(timeout=10000)
        checks["en_sse_math_102"] = True

        # 2. Explicit remember command (user-approved personal memory)
        composer.fill(f"Remember that my favorite editor theme is Solarized Dark {run_tag}.")
        composer.press("Enter")
        expect(page.locator(".msg-row.assistant").last).to_contain_text(
            "Saved to your approved personal memory", timeout=15000
        )
        expect(page.locator(".msg-row.assistant").last).to_contain_text("Memory engine")
        expect(page.locator(".composer-send")).to_be_visible(timeout=10000)
        checks["explicit_remember_command"] = True

        # 3. Implicit personal fact -> pending approval card -> user approves
        composer.fill("By the way, I prefer tabs over spaces in Python.")
        composer.press("Enter")
        expect(page.locator(".candidate-row").first).to_be_visible(timeout=20000)
        checks["pending_candidate_banner"] = True
        page.screenshot(path=str(out_dir / "02_chat_en_pending_memory.png"), full_page=False)
        page.locator(".candidate-approve").first.click()
        expect(page.locator(".candidate-row")).to_have_count(0, timeout=10000)
        checks["approve_pending_candidate"] = True
        # Wait for step 3's LLM turn to finish streaming before starting step 4.
        expect(page.locator(".composer-send")).to_be_visible(timeout=30000)

        # 4. Stop button cancels an in-flight long generation
        composer.fill("List 40 short tips for local software privacy, numbered.")
        composer.press("Enter")
        expect(page.locator(".composer-stop")).to_be_visible(timeout=5000)
        page.wait_for_timeout(400)  # let a few tokens stream first
        page.locator(".composer-stop").click()
        expect(page.locator(".composer-send")).to_be_visible(timeout=10000)
        expect(page.locator(".composer textarea")).to_have_value("", timeout=5000)
        page.wait_for_timeout(500)
        checks["stream_cancellation"] = True
        page.screenshot(path=str(out_dir / "03_chat_en_active.png"), full_page=False)

        # 5. Memory panel: approved personal memories + settled status SegmentedControl
        page.locator(".nav-item").filter(has_text="Memory").click()
        expect(page.locator(".main-area")).to_contain_text("Solarized Dark", timeout=10000)
        expect(page.locator(".main-area")).to_contain_text("tabs", timeout=10000)
        assert assert_segment_alignment(page, ".memory-filters .lg-segmented") == 4
        page.locator(".memory-filters [role='radio']").first.click()  # back to All
        checks["memory_panel_crud_list"] = True
        page.screenshot(path=str(out_dir / "04_memory_panel.png"), full_page=False)

        # 6. Models panel: unload 0.5B -> trying to load 1.5B surfaces honest 507 RAM-gate error
        page.locator(".nav-item").filter(has_text="Models").click()
        expect(page.locator(".main-area")).to_contain_text("External pretrained", timeout=10000)
        unload_btn = page.get_by_role("button", name="Unload & free RAM").first
        if unload_btn.is_visible():
            unload_btn.click()
            expect(page.locator(".active-model-mini")).to_contain_text("no model loaded", timeout=10000)
        row_1p5 = page.locator("table.data-table tbody tr").filter(has_text="qwen2.5-1.5b").first
        load_1p5 = row_1p5.get_by_role("button", name="Load")
        expect(load_1p5).to_be_enabled(timeout=10000)
        load_1p5.click()
        expect(page.locator(".main-area .error-banner")).to_contain_text("exceeds safe RAM budget", timeout=10000)
        checks["ram_gate_ui_error_honest"] = True
        page.screenshot(path=str(out_dir / "05_models_ram_gate.png"), full_page=False)
        # Reload 0.5B through the UI for subsequent turns. Profile A requires >= 968 MB
        # available for the 600 MB GGUF; collect V8 garbage / recycle the page first so hosts
        # with headroom exercise the UI Load path directly. If the open test browser itself
        # keeps a 1.9 GiB host under the gate, require an honest 507 + unloaded UI state,
        # then close Chromium and restore 0.5B through the same load API before part 2.
        def collect_garbage(pg) -> None:
            cdp = context.new_cdp_session(pg)
            cdp.send("HeapProfiler.collectGarbage")
            cdp.detach()

        def probe_fit(timeout_s: float) -> bool:
            try:
                wait_model_fit(base_url, MODEL_05, fits=True, timeout=timeout_s)
                return True
            except AssertionError:
                return False

        for recycle in range(2):
            if probe_fit(2.0 if recycle == 0 else 6.0):
                break
            collect_garbage(page)
            if recycle == 0 and not model_fits(base_url, MODEL_05):
                page.close()
                page = context.new_page()
                page.goto(base_url, wait_until="networkidle")
                collect_garbage(page)
                page.locator(".nav-item").filter(has_text="Models").click()
                expect(page.locator(".models-table")).to_be_visible(timeout=10000)
        row_0p5 = page.locator("table.data-table tbody tr").filter(has_text="qwen2.5-0.5b").first
        load_0p5 = row_0p5.get_by_role("button", name="Load")
        expect(load_0p5).to_be_enabled(timeout=10000)
        load_0p5.click()
        try:
            expect(page.locator(".active-model-mini")).to_contain_text("qwen2.5-0.5b", timeout=12000)
            reloaded_via_ui = True
        except AssertionError:
            if model_fits(base_url, MODEL_05):
                raise  # live gate says it fits; failure to activate is a real UI/API bug
            expect(page.locator(".main-area .error-banner")).to_contain_text("exceeds safe RAM budget")
            expect(page.locator(".active-model-mini")).to_contain_text("no model loaded")
            reloaded_via_ui = False

        if reloaded_via_ui:
            checks["reload_0p5b_via_ui"] = True
            run_post_models(page, out_dir, run_tag, checks)
        else:
            checks["reload_0p5b_host_ram_gate_honest"] = True

    if not reloaded_via_ui:
        # Browser is closed here -> host RAM headroom returns; load via API, then run part 2.
        ensure_model_loaded(base_url)
        with sync_playwright() as p, closing(p.chromium.launch(args=LOW_RAM_CHROMIUM_ARGS)) as browser:
            context = new_context(browser, base_url, console_errors, failed_requests, external_requests)
            page = context.new_page()
            page.goto(base_url, wait_until="networkidle")
            expect(page.locator(".active-model-mini")).to_contain_text("qwen2.5-0.5b", timeout=15000)
            run_post_models(page, out_dir, run_tag, checks)

    # Filter out expected 5xx HTTP error console logs from intentionally testing unavailable / RAM-gated paths.
    unexpected_console = [
        e for e in console_errors
        if "507" not in e and "503" not in e and "Failed to load resource" not in e
    ]
    checks["unexpected_console_errors"] = unexpected_console
    checks["failed_requests"] = [
        r for r in failed_requests
        if not ("/chat/stream" in r and "ERR_ABORTED" in r)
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
        raise SystemExit(f"UI checks failed: {bad}")
    print(f"ALL_UI_CHECKS_OK ({sum(1 for v in res.values() if v is True)} passed)")


if __name__ == "__main__":
    main()
