"""Verify historical artifacts without network access.

Anchors, papers and binary data use exact-byte SHA-256. CSV/log checks normalize
CRLF to LF for checkout portability; all other content must match.
"""

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((REPO / "data/artifact_manifest.json").read_text())
    failures = []
    for relative, item in manifest.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            failures.append(relative)
            continue
        data = path.read_bytes()
        if item["mode"] == "lf":
            data = data.replace(b"\r\n", b"\n")
        elif item["mode"] != "bytes":
            raise ValueError(f"Unknown digest mode: {item['mode']}")
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            failures.append(relative)
    for relative in failures:
        print(f"FAIL {relative}")
    print(
        f"{len(manifest) - len(failures)}/{len(manifest)} historical artifacts verified"
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
