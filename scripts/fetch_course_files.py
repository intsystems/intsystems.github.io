"""Copy course materials (lecture PDFs, seminar notebooks, homework files) into the site.

For every `_data/courses/<id>.yml` with a `files:` block, the listed directories of
`files.repo` at `files.ref` are copied into `files/courses/<id>/` (gitignored), and every
notebook is rendered next to itself as `<name>.ipynb.html`, so it opens in the browser.
The course repo is only read. Files above MAX_BYTES are skipped (GitHub Pages limit).

Run before `jekyll build` (the deploy workflow does):
    uv run --python 3.12 --with pyyaml --with nbconvert scripts/fetch_course_files.py
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 50 * 1024 * 1024


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def referenced_paths(data: dict) -> list[str]:
    paths = []
    for week in data.get("weeks") or []:
        paths += [week["lecture"]] if week.get("lecture") else []
        paths += week.get("seminars") or []
    for hw in data.get("homeworks") or []:
        paths += hw.get("files") or []
    return paths


def fetch(course_id: str, data: dict) -> list[str]:
    """Copy the files of one course; return the paths its YAML lists but the repo lacks."""
    spec = data["files"]
    dest = ROOT / "files" / "courses" / course_id
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        git(
            "clone",
            "--quiet",
            "--depth",
            "1",
            "--branch",
            spec["ref"],
            "--filter=blob:none",
            "--no-checkout",
            f"https://github.com/{spec['repo']}.git",
            ".",
            cwd=repo,
        )
        keep, skipped = [], []
        for line in git("ls-tree", "-r", "-l", "HEAD", "--", *spec["dirs"], cwd=repo).splitlines():
            meta, path = line.split("\t", 1)
            size = int(meta.split()[3])
            if any(part.startswith(".") for part in Path(path).parts):  # .gitkeep, .ipynb_checkpoints/
                continue
            (keep if size <= MAX_BYTES else skipped).append(path)
        git("sparse-checkout", "set", "--no-cone", *[f"/{p}" for p in keep], cwd=repo)
        git("checkout", "--quiet", cwd=repo)
        shutil.rmtree(dest, ignore_errors=True)
        for path in keep:
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / path, target)
    for path in skipped:
        print(f"::warning::{course_id}: skipped {path} (over {MAX_BYTES >> 20} MB)")

    notebooks = sorted(dest.rglob("*.ipynb"))
    for nb in notebooks:
        subprocess.run(
            [
                sys.executable,
                "-W",
                "ignore::UserWarning",  # "IPython3 lexer unavailable" noise
                "-m",
                "nbconvert",
                "--to",
                "html",
                "--log-level",
                "ERROR",
                "--output",
                f"{nb.name}.html",
                str(nb),
            ],
            check=True,
        )
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"{course_id}: {len(keep)} files, {len(notebooks)} notebooks rendered, {size >> 20} MB")

    missing = [p for p in referenced_paths(data) if not (dest / p).is_file()]
    for path in missing:
        print(f"::error::{course_id}: {path} is listed in _data/courses/{course_id}.yml but not in {spec['repo']}")
    return missing


def main() -> None:
    missing = []
    for path in sorted((ROOT / "_data" / "courses").glob("*.yml")):
        data = yaml.safe_load(path.read_text())
        if data and data.get("files"):
            missing += fetch(path.stem, data)
    # A listed file that is gone would deploy as a dead link: fail the build instead.
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
