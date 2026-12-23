"""Checks that the repo setup works and that term sheets cannot be committed by accident."""

import shutil
import subprocess
from pathlib import Path

import pytest

import brc_pricing

ROOT = Path(__file__).resolve().parents[1]

needs_git = pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(),
    reason="not a git repository yet",
)


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def test_package_is_installed():
    assert brc_pricing.__version__


@needs_git
@pytest.mark.parametrize(
    "path",
    ["data/term_sheets/example.pdf", "example.PDF", "notebooks/example.pdf", "data/prices/x.csv"],
)
def test_private_files_are_ignored(path):
    # returncode 0 = ignored, 1 = not ignored
    assert git("check-ignore", "--no-index", "-q", path).returncode == 0


@needs_git
@pytest.mark.parametrize("name", ["brc_terms", "brc_underlyings", "market_inputs", "correlations"])
def test_extracted_parameters_are_not_ignored(name):
    assert git("check-ignore", "--no-index", "-q", f"data/{name}.csv").returncode == 1


@needs_git
def test_no_pdf_is_tracked():
    result = git("ls-files")
    assert result.returncode == 0, result.stderr
    assert [f for f in result.stdout.splitlines() if f.lower().endswith(".pdf")] == []
