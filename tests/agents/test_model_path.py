from pathlib import Path

import pytest

from ai2.agents import ModelNotFoundError, download_drive_model, model_path, resolve_model_path


def write(path: Path, content: str = "weights") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def test_existing_file_is_returned(tmp_path: Path) -> None:
    model = write(tmp_path / "a.zip")
    assert resolve_model_path(model) == model


@pytest.mark.parametrize(("on_disk", "requested"), [("m.zip", "m"), ("m", "m.zip")])
def test_zip_suffix_variants_are_tried(tmp_path: Path, on_disk: str, requested: str) -> None:
    write(tmp_path / on_disk)
    assert resolve_model_path(tmp_path / requested) == tmp_path / on_disk


def test_a_missing_model_is_a_file_not_found_error_and_other_folders_are_not_searched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "checkpoints" / "m.zip")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        resolve_model_path("m.zip")
    assert issubclass(ModelNotFoundError, FileNotFoundError)


def fake_gdown(monkeypatch: pytest.MonkeyPatch, content: str | None) -> list[str]:
    downloads: list[str] = []

    def download(*, id: str, output: str, quiet: bool) -> str | None:
        downloads.append(id)
        if content is None:
            return None
        Path(output).write_text(content)
        return output

    monkeypatch.setattr(model_path.gdown, "download", download)
    return downloads


def test_drive_model_is_downloaded_into_the_target_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads = fake_gdown(monkeypatch, "from-drive")
    target = tmp_path / "submission" / "rl-model.zip"

    assert download_drive_model("abc", target) == target
    assert download_drive_model("abc", target) == target

    assert target.read_text() == "from-drive"
    assert downloads == ["abc"], "an existing download is reused"


def test_a_failed_download_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_gdown(monkeypatch, None)
    with pytest.raises(ModelNotFoundError, match="abc"):
        download_drive_model("abc", tmp_path / "rl-model.zip")


def test_without_a_drive_id_a_missing_model_is_an_error_but_an_existing_one_is_used(tmp_path: Path) -> None:
    target = tmp_path / "rl-model.zip"
    with pytest.raises(ModelNotFoundError):
        download_drive_model("", target)
    write(target)
    assert download_drive_model("", target) == target
