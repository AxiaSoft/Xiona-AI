from __future__ import annotations

from pathlib import Path

import pytest

from xiona.security import PathGuard, PathViolationError, PIIRedactor, SecretBox


def test_path_guard_blocks_traversal_and_symlink_escape(tmp_path: Path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("top-secret")
    (allowed / "ok.txt").write_text("fine")
    (allowed / "link.txt").symlink_to(outside / "secret.txt")

    guard = PathGuard([allowed])
    assert guard.resolve(allowed / "ok.txt").read_text() == "fine"
    with pytest.raises(PathViolationError):
        guard.resolve(allowed / ".." / "outside" / "secret.txt")
    with pytest.raises(PathViolationError):
        guard.resolve(allowed / "link.txt")
    with pytest.raises(PathViolationError):
        guard.resolve("/etc/passwd")


def test_pii_redaction_preserves_non_card_numbers():
    redactor = PIIRedactor()
    # 4111 1111 1111 1111 passes Luhn; 1234567812345678 does not.
    text = (
        "Contact alice@example.org or +49 151 23456789 from 203.0.113.42. "
        "Card 4111-1111-1111-1111, order 1234567812345678, key sk-live_1234567890abcdefgh."
    )
    res = redactor.redact(text)
    for token in ("[REDACTED_EMAIL]", "[REDACTED_PHONE]", "[REDACTED_IPV4]", "[REDACTED_CARD]", "[REDACTED_API_KEY]"):
        assert token in res.text
    assert "1234567812345678" in res.text
    assert "alice@example.org" not in res.text


def test_secret_box_tamper_detection(tmp_path: Path):
    box = SecretBox(tmp_path / "k.key")
    ct = box.encrypt("persian متن محرمانه")
    assert box.decrypt(ct) == "persian متن محرمانه"
    tampered = ct[:-4] + ("AAAA" if not ct.endswith("AAAA") else "BBBB")
    with pytest.raises(ValueError, match="decryption failed"):
        box.decrypt(tampered)
