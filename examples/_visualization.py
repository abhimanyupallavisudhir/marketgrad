from __future__ import annotations

from pathlib import Path


def artifact_dir(name: str) -> Path:
    path = Path(__file__).resolve().parent / "artifacts" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_figure(fig, path: Path) -> Path:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    return path


def print_artifacts(paths) -> None:
    print("visual artifacts:")
    for path in paths:
        print(f"  {path}")
