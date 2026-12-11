"""Shared repository paths and output containment for standalone tasks."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def output_path(script, value=None, default=''):
    """Resolve a path under the task script's outputs folder; reject escapes."""
    base = Path(script).resolve().parent / 'outputs'
    path = Path(default if value is None else value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    try:
        path.relative_to(base.resolve())
    except ValueError:
        raise ValueError(f'Output must be inside {base}: {path}') from None
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def bootstrap_paths():
    for folder in [ROOT, ROOT/'property_models/pkasolver']:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


bootstrap_paths()
