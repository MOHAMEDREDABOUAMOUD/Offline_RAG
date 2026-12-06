import subprocess
import sys

import pytest

from offline_rag import cli


def test_help_lists_all_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in ("ingest", "ask", "evaluate"):
        assert command in out


def test_command_is_required():
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code != 0


@pytest.mark.parametrize(
    "argv",
    [["ingest"], ["ingest", "--rebuild"], ["ask", "What is RAG?"], ["evaluate"]],
)
def test_stub_commands_report_not_implemented(argv, capsys):
    assert cli.main(argv) == cli.NOT_IMPLEMENTED_EXIT_CODE
    assert "not implemented" in capsys.readouterr().err


def test_package_runs_as_module():
    result = subprocess.run(
        [sys.executable, "-m", "offline_rag.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "offline-rag" in result.stdout
