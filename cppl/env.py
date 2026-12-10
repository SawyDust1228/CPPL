"""Model and compiler configuration from the current project's environment."""

from pathlib import Path
import os

from dotenv import dotenv_values


def read_project_environment() -> dict[str, str | None]:
    return dict(dotenv_values(Path.cwd() / ".env"))


def resolve_env_value(*names: str, project: dict[str, str | None] | None = None) -> str | None:
    """Read an option with process values taking precedence over project values."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    values = read_project_environment() if project is None else project
    for name in names:
        value = (values.get(name) or "").strip()
        if value and name not in os.environ:
            return value
    return None
