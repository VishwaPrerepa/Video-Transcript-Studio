"""Assemble the files for a public Transcript Studio website into one folder and a zip.

    python transcript_studio/deploy/make_space.py

Writes transcript_studio/dist/space/ and transcript_studio/dist/transcript-studio-space.zip.
Upload the folder's contents to a Docker Space (or build the Dockerfile on any host).
"""

from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
DIST = PACKAGE / "dist"
SKIP = {"deploy", "dist", "agents", "benchmark", "training", ".models", "__pycache__"}


def include(path: Path) -> bool:
    return not path.name.startswith(("test_", ".")) and path.suffix != ".pyc"


def main() -> None:
    space = DIST / "space"
    shutil.rmtree(space, ignore_errors=True)
    target = space / PACKAGE.name
    for path in sorted(PACKAGE.rglob("*")):
        relative = path.relative_to(PACKAGE)
        if path.is_dir() or relative.parts[0] in SKIP or not include(path):
            continue
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target / relative)
    for name in ("Dockerfile", "README.md"):
        shutil.copy2(HERE / name, space / name)
    archive = shutil.make_archive(str(DIST / "transcript-studio-space"), "zip", space)
    print(f"Wrote {space} and {archive}")


if __name__ == "__main__":
    main()
