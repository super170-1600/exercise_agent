from pathlib import Path
import tempfile

import pytest


@pytest.mark.parametrize("directory", ["outputs", "runs", ".local"])
def test_repository_outputs_are_rejected(tmp_path, directory):
    root = Path(__file__).resolve().parents[2]
    with pytest.raises(AssertionError, match="use tmp_path"):
        (root / directory / "test_write_guard_probe").mkdir(parents=True)

    artifact = tmp_path / "artifact.txt"
    artifact.write_text("temporary test output", encoding="utf-8")
    assert artifact.read_text(encoding="utf-8") == "temporary test output"


def test_system_temporary_directory_is_allowed():
    with tempfile.TemporaryDirectory() as directory:
        artifact = Path(directory) / "artifact.txt"
        artifact.write_text("temporary", encoding="utf-8")
        assert artifact.read_text(encoding="utf-8") == "temporary"
