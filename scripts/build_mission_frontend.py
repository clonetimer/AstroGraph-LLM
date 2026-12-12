"""Build a static frontend for a compatible same-origin host, without bundling any backend."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

RESOURCES = Path(__file__).resolve().parents[1] / "src" / "astrograph" / "resources"


def build(output: Path, *, extensions: bool = False, projects: bool = False) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    page = (RESOURCES / "mission_console.html").read_text(encoding="utf-8")
    page = page.replace("/platform/mission/assets/", "./")
    page = page.replace("<body ", '<body data-static="true" ', 1)
    names = ["mission_console.js", "mission_console.css", "mission_tools.js", "mission_demo_cases.json"]
    names.extend(["mission_evidence.css", "mission_chat.css", "mission_tools.css", "mission_evidence.js", "mission_chat.js"])
    names.append("mission_orbit.svg")
    for module in ("spaces", "guide", "plan", "canvas", "workflow", "board", "planning", "registry", "collaboration"):
        names.extend([f"mission_{module}.css", f"mission_{module}.js"])
    if projects:
        page = page.replace("<body ", '<body data-projects="enabled" ', 1)
    if extensions:
        names.extend(["mission_live.js", "mission_plugins.js", "mission_windows.js"])
        page = page.replace("<body ", '<body data-extensions="enabled" ', 1)
    for name in names:
        shutil.copyfile(RESOURCES / name, output / name)
    (output / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extensions", action="store_true", help="Enable registered algorithms and live session APIs")
    parser.add_argument("--projects", action="store_true", help="Use a compatible same-origin mission spaces API")
    args = parser.parse_args()
    build(args.output, extensions=args.extensions, projects=args.projects)
