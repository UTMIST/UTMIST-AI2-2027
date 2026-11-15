"""Locating a model checkpoint on disk or in Google Drive."""

import logging
from pathlib import Path

import gdown

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """A model that was asked for explicitly does not exist and could not be fetched."""


def resolve_model_path(requested: str | Path) -> Path:
    """The existing file for `requested`, accepting it with or without its `.zip` suffix."""
    path = Path(requested)
    zip_variant = path.with_suffix("") if path.suffix == ".zip" else path.with_name(path.name + ".zip")
    for candidate in (path, zip_variant):
        if candidate.is_file():
            return candidate
    raise ModelNotFoundError(f"model file not found: {path}")


def download_drive_model(drive_id: str, target: Path) -> Path:
    """`target` if it already exists, else the public Drive file `drive_id` downloaded to it."""
    if target.is_file():
        return target
    if not drive_id:
        raise ModelNotFoundError(f"no model at {target} and no Drive id to download one from")
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading model %s to %s", drive_id, target)
    if gdown.download(id=drive_id, output=str(target), quiet=True) is None:
        raise ModelNotFoundError(f"could not download Drive file {drive_id}; is it shared publicly?")
    return target
