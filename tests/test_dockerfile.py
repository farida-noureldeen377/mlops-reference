from __future__ import annotations

import re
import tomllib
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DOCKERFILE = _PROJECT_ROOT / "docker" / "Dockerfile"
_PYPROJECT = _PROJECT_ROOT / "pyproject.toml"

# Distribution name -> pep503-normalised form for the regex check.
_NORMALISE = re.compile(r"[-_.]+")


def _normalise(name: str) -> str:
    return _NORMALISE.sub("-", name).lower()


def _runtime_dep_names() -> list[str]:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    deps: list[str] = data["project"]["dependencies"]
    names: list[str] = []
    for spec in deps:
        # Strip extras and version specifier: "uvicorn[standard]==0.32.0" -> "uvicorn"
        head = re.split(r"[<>=!~\[]", spec, maxsplit=1)[0].strip()
        names.append(_normalise(head))
    return names


def test_dockerfile_pins_python_runtime() -> None:
    text = _DOCKERFILE.read_text(encoding="utf-8")
    # Explicit pin required by spec. No :latest, no bare 3.11.
    assert "python:3.11.10-slim" in text
    assert ":latest" not in text


def test_dockerfile_does_not_duplicate_pyproject_pins() -> None:
    # Regression guard for a real gap: the Dockerfile used to RUN
    # `pip install "scikit-learn==1.5.2" "fastapi==0.115.5" ...`, duplicating
    # every pin from pyproject.toml. That meant bumping a pin in pyproject.toml
    # silently produced a different image. The image must derive its pins
    # from pyproject.toml directly.
    text = _DOCKERFILE.read_text(encoding="utf-8").lower()
    for name in _runtime_dep_names():
        # `==` next to the distribution name is the smoking gun for a
        # hardcoded pin like "fastapi==0.115.5" inside the Dockerfile.
        assert f"{name}==" not in text, (
            f"Dockerfile hardcodes a pinned version for {name!r}; pins must "
            "live solely in pyproject.toml so the image can never drift."
        )


def test_dockerfile_does_not_copy_models_into_image() -> None:
    # Spec: model is loaded at RUNTIME from a mounted volume — never baked
    # into the image. A `COPY models` would violate that.
    text = _DOCKERFILE.read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or not stripped:
            continue
        assert not re.search(r"\bCOPY\b.*\bmodels\b", stripped, flags=re.IGNORECASE), (
            f"Dockerfile must not COPY models/ into the image (offending line: {line!r})"
        )
