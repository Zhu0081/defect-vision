"""Copy wheel-provided license and notice files into a portable build."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import re
from pathlib import Path


def collect(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    summary = ["Third-party dependency notices", "",
               "This directory contains license and notice files provided by the",
               "installed build/runtime dependencies. Some are build-only packages.", ""]
    for dist in sorted(md.distributions(), key=lambda d: d.metadata.get("Name", "").lower()):
        name = dist.metadata.get("Name", "unknown")
        key = re.sub(r"[^A-Za-z0-9_.-]", "_", name + "-" + dist.version)
        summary.append(f"{name} {dist.version}")
        license_text = dist.metadata.get("License-Expression") or dist.metadata.get("License")
        if license_text:
            summary.append(f"  {license_text}")
        count = 0
        for item in dist.files or []:
            lower = item.name.lower()
            # Include registered license paths plus conventional bundled notices.
            if not (("licenses" in item.parts)
                    or lower.startswith(("license", "notice", "copying", "copyright", "thirdpartynotice"))):
                continue
            source = Path(dist.locate_file(item))
            if not source.is_file():
                continue
            count += 1
            output = target / key / f"{count:03d}-{source.name}"
            output.parent.mkdir(exist_ok=True)
            output.write_bytes(source.read_bytes())
        summary.append(f"  License/notice files copied: {count}")
    (target / "index.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    collect(p.parse_args().target)
