"""Saving a retrieved video to a folder the user chose (download only).

The file is named after the video's title, made safe for macOS file names,
and never overwrites anything: an existing name gets " (2)", " (3)", ...
Moving keeps one copy: within a volume it is a rename, across volumes a copy
to a temporary name that becomes the final name only once complete.
"""

from __future__ import annotations

import os
import re
import shutil
import unicodedata
from pathlib import Path

from ..errors import EngineError, InvalidParams

#: file names are limited to 255 bytes; leave room for " (99)" and ".en.auto.srt"
MAX_NAME_BYTES = 200
_SEPARATORS = re.compile(r"[/:\\]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def safe_filename(title: str | None, fallback: str) -> str:
    """``title`` as a file name (no path separators, colons or control
    characters, not hidden, at most :data:`MAX_NAME_BYTES` bytes)."""
    name = _CONTROL.sub(" ", unicodedata.normalize("NFC", title or ""))
    name = " ".join(_SEPARATORS.sub(" - ", name).split()).strip(" .")
    if not name.strip(" .-"):
        name = fallback
    encoded = name.encode("utf-8")
    if len(encoded) > MAX_NAME_BYTES:
        name = encoded[:MAX_NAME_BYTES].decode("utf-8", errors="ignore").rstrip(" .")
    return name


def unique_path(folder: Path, stem: str, suffix: str) -> Path:
    """``folder/stem+suffix``, or the first free ``stem (n)+suffix``."""
    candidate = folder / f"{stem}{suffix}"
    n = 2
    while candidate.exists():
        candidate = folder / f"{stem} ({n}){suffix}"
        n += 1
    return candidate


def check_folder(value: object, data_dir: Path) -> str:
    """The folder a download is saved to: an absolute path to an existing,
    writable folder outside Verbatim's own data folder."""
    if not isinstance(value, str) or not value.strip():
        raise InvalidParams("Choose the folder to save the download to.", data={"reason": "save_dir"})
    folder = Path(value)
    if not folder.is_absolute():
        raise InvalidParams("The download folder must be an absolute path.", data={"reason": "save_dir"})
    folder = folder.resolve()
    if not folder.is_dir():
        raise InvalidParams("The download folder does not exist.", data={"reason": "save_dir", "path": str(folder)})
    if not os.access(folder, os.W_OK | os.X_OK):
        raise InvalidParams("Verbatim cannot write to that folder.", data={"reason": "save_dir", "path": str(folder)})
    data = data_dir.resolve()
    if folder == data or data in folder.parents:
        raise InvalidParams("Choose a folder outside Verbatim's own data folder.",
                            data={"reason": "save_dir", "path": str(folder)})
    return str(folder)


def move_file(source: Path, target: Path) -> None:
    """Move ``source`` to ``target`` (which must not exist). Across volumes
    the copy is written under a temporary name first, so ``target`` never
    holds a partial file."""
    try:
        os.link(source, target)  # same volume: fails rather than overwrite
        source.unlink()
        return
    except OSError:
        if target.exists():
            raise
    partial = target.with_name(f".{target.name}.part")
    try:
        shutil.copyfile(source, partial)
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    source.unlink()


class SaveFailed(EngineError):
    code = "save_failed"
