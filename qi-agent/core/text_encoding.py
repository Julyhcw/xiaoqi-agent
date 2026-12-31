"""
Text decoding helpers for user-provided files.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


DEFAULT_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "big5")
UTF_TEXT_BOMS = (b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")


@dataclass(frozen=True)
class DecodedText:
    text: str
    encoding: str
    had_errors: bool = False


def is_probably_binary(data: bytes) -> bool:
    if not data:
        return False
    if data.startswith(UTF_TEXT_BOMS):
        return False

    sample = data[:4096]
    if b"\x00" in sample:
        return True

    allowed_controls = {9, 10, 12, 13}
    control_count = sum(1 for byte in sample if byte < 32 and byte not in allowed_controls)
    return (control_count / max(1, len(sample))) > 0.05


def decode_text_bytes(
    data: bytes,
    encodings: Iterable[str] = DEFAULT_TEXT_ENCODINGS,
) -> DecodedText:
    if not data:
        return DecodedText("", "utf-8", False)

    candidates = list(encodings)
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        candidates.insert(0, "utf-16")

    for encoding in candidates:
        try:
            return DecodedText(data.decode(encoding), encoding, False)
        except UnicodeError:
            continue

    fallback = "utf-8"
    return DecodedText(data.decode(fallback, errors="replace"), fallback, True)


def read_text_file(path: Path, max_bytes: Optional[int] = None) -> DecodedText:
    with Path(path).open("rb") as handle:
        data = handle.read(max_bytes if max_bytes and max_bytes > 0 else -1)
    return decode_text_bytes(data)
