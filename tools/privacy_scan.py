from __future__ import annotations

import re
import sys
from pathlib import Path

PATTERNS = [
    re.compile(r"C:\\Users\\", re.I),
    re.compile(r"/Users/"),
    re.compile(r"api[_-]?key\s*[:=]\s*[^\s]+", re.I),
    re.compile(r"password\s*[:=]\s*[^\s]+", re.I),
    re.compile(r"secret\s*[:=]\s*[^\s]+", re.I),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"CDSAPI_KEY\s*[:=]\s*[^\s<]+"),
]
SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules"}
TEXT_SUFFIXES = {".py", ".js", ".mjs", ".md", ".txt", ".yml", ".yaml", ".json", ".csv", ".cff", ".gitignore"}

def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    hits = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name == "privacy_scan.py":
            continue
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for i, line in enumerate(text.splitlines(), 1):
            if "os.environ.get" in line or line.strip().startswith("export "):
                continue
            for pat in PATTERNS:
                if pat.search(line):
                    hits.append((path, i, line[:200]))
    if hits:
        for path, line, snippet in hits:
            print(f"{path}:{line}: {snippet}")
        return 1
    print("No obvious local paths or credentials found.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
