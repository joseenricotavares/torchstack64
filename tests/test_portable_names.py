"""Every file name in the repository can be checked out on Windows.

CI runs on Linux, which accepts names Windows refuses (`con.py`, `aux/`, a trailing dot); a clone on the
owner's Windows machine would then fail.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$", re.IGNORECASE)
SKIP = {".git", ".venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}


def test_no_file_name_is_reserved_or_unportable_on_windows() -> None:
    bad = []
    for path in ROOT.rglob("*"):
        if SKIP & set(path.relative_to(ROOT).parts):
            continue
        name = path.name
        if RESERVED.match(name) or name.endswith((".", " ")) or re.search(r'[<>:"|?*]', name):
            bad.append(path.relative_to(ROOT).as_posix())
    assert not bad, bad
