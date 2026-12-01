"""The startup check that the exec'd helper binaries can actually start.

``functions/DAlphaBall.gcc`` and ``functions/dssp`` are prebuilt binaries that PyRosetta
runs as subprocesses. Rosetta does not check whether the exec worked: it parses the empty
output, reports ``DALPHABALL output nan at index 18446744073709551496`` -- an unsigned
underflow from reading nothing -- and calls ``utility_exit``, which arrives in Python as a
``RuntimeError`` with no message. The broad handler in ``_process_trajectory`` then throws
the trajectory away *after* AlphaFold2 has designed it and PyRosetta has relaxed it, so a
run produces no designs, writes no trajectory rows and exits 0.

The PartialCraft Apptainer image had exactly this on 2026-12-01: ``libgfortran.so.5`` was
in the conda environment and the container's ``LD_LIBRARY_PATH`` did not include that
directory. The file was present and executable, so neither an existence check nor the
executable bit would have caught it. Only running it does.

Stub shell scripts stand in for the binaries, so this needs no PyRosetta and no container.
"""

import os
import stat
import types

import pytest
from conftest import REPO_ROOT

from src.utils import SystemValidator


def _stub(tmp_path, name, body):
    """An executable stub that prints what the real binary would print."""
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def _advanced(dalphaball_path, dssp_path):
    return types.SimpleNamespace(dalphaball_path=dalphaball_path, dssp_path=dssp_path)


#: What the loader prints when a library is missing. Both wordings appear in the wild.
LOADER_FAILURES = [
    "echo 'stub: error while loading shared libraries: libgfortran.so.5:"
    " cannot open shared object file: No such file or directory' >&2; exit 127",
    "echo 'cannot open shared object file' >&2; exit 127",
]


@pytest.mark.parametrize("failure", LOADER_FAILURES)
def test_a_binary_that_cannot_load_its_libraries_is_refused(tmp_path, failure):
    broken = _stub(tmp_path, "DAlphaBall.gcc", failure)
    working = _stub(tmp_path, "dssp", "echo 'usage: dssp'; exit 0")

    with pytest.raises(ValueError, match="cannot start"):
        SystemValidator.check_helper_binaries(_advanced(broken, working))


def test_the_message_names_the_binary_the_setting_and_the_fix(tmp_path):
    """The point of failing early is that the message saves the next hour."""
    broken = _stub(tmp_path, "DAlphaBall.gcc", LOADER_FAILURES[0])
    with pytest.raises(ValueError) as caught:
        SystemValidator.check_helper_binaries(_advanced(broken, None))

    message = str(caught.value)
    assert "DAlphaBall.gcc" in message
    assert "dalphaball_path" in message
    assert "libgfortran.so.5" in message
    assert "LD_LIBRARY_PATH" in message


def test_dssp_is_checked_too(tmp_path):
    working = _stub(tmp_path, "DAlphaBall.gcc", "echo 'at least one arg is required!'; exit 0")
    broken = _stub(tmp_path, "dssp", LOADER_FAILURES[0])

    with pytest.raises(ValueError, match="dssp is present but cannot start"):
        SystemValidator.check_helper_binaries(_advanced(working, broken))


def test_binaries_that_start_are_accepted(tmp_path):
    """A usage message on a non-zero exit is normal; only a loader failure matters."""
    dalphaball = _stub(tmp_path, "DAlphaBall.gcc",
                       "echo 'at least one arg is required! surf, surf_vol'; exit 1")
    dssp = _stub(tmp_path, "dssp", "echo 'dssp 4.0'; exit 2")
    assert SystemValidator.check_helper_binaries(_advanced(dalphaball, dssp)) is None


def test_a_missing_file_is_refused(tmp_path):
    missing = str(tmp_path / "not-here")
    with pytest.raises(ValueError, match="cannot be run"):
        SystemValidator.check_helper_binaries(_advanced(missing, None))


def test_a_file_without_the_executable_bit_is_refused(tmp_path):
    path = tmp_path / "DAlphaBall.gcc"
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    with pytest.raises(ValueError, match="cannot be run"):
        SystemValidator.check_helper_binaries(_advanced(str(path), None))


def test_an_unset_path_is_skipped(tmp_path):
    """validate_and_configure_paths fills these in; nothing here should pre-empt it."""
    assert SystemValidator.check_helper_binaries(_advanced("", None)) is None


def test_the_real_binaries_are_checked_if_they_run_here(tmp_path):
    """On a machine whose loader can start the shipped binaries, they must pass.

    Skipped where they cannot start, which is the case this check exists to catch and
    not a failure of the check itself.
    """
    paths = _advanced(
        os.path.join(REPO_ROOT, "functions", "DAlphaBall.gcc"),
        os.path.join(REPO_ROOT, "functions", "dssp"),
    )
    try:
        SystemValidator.check_helper_binaries(paths)
    except ValueError as exc:
        pytest.skip(f"the shipped binaries do not start on this host: {exc}")
