"""The fault gallery: one example config per dry-run fault kind.

Each `docs/examples/snow/configs/<kind>.toml` is the reference config with one
mistake, and `docs/reference/faults.md` renders its dry run. These tests keep the
gallery honest: every fault kind has an entry, and each entry reports its kind.
"""

import runpy
import shutil
from pathlib import Path
from typing import get_args

import pytest
import xarray_annotated as xra

from catena import DryRunError, dry_run
from catena.faults import FaultKind

SNOW = Path(__file__).parents[1] / "docs" / "examples" / "snow"
PAGE = Path(__file__).parents[1] / "docs" / "reference" / "faults.md"
KINDS = set(get_args(FaultKind.__value__))
ENTRIES = sorted(
    p.stem for p in (SNOW / "configs").glob("*.toml") if p.stem != "reference"
)

# Kinds without a gallery entry, each with the reason. Keep this empty if you can.
EXCEPTIONS: dict[str, str] = {}

FINDINGS = {"unused_input"}


@pytest.fixture(scope="module")
def gallery(tmp_path_factory) -> Path:
    """A copy of the snow example with its data generated."""
    root = tmp_path_factory.mktemp("snow")
    shutil.copytree(
        SNOW, root, dirs_exist_ok=True, ignore=shutil.ignore_patterns("data", "results")
    )
    runpy.run_path(str(root / "make_data.py"))["write_inputs"](root / "data")
    return root


def _kinds(config: Path) -> tuple[set[str], set[str]]:
    """The kinds of the faults and of the findings a dry run of `config` reports."""
    try:
        with xra.enabled(True):
            report = dry_run(config)
    except DryRunError as exc:
        report = exc.report
    errors = {fault.kind for stage in report.stages for fault in stage.errors}
    findings = {fault.kind for stage in report.stages for fault in stage.findings}
    return errors, findings


def test_every_fault_kind_has_an_entry():
    assert set(ENTRIES) == KINDS - set(EXCEPTIONS)


def test_exceptions_name_real_kinds():
    assert set(EXCEPTIONS) <= KINDS


def test_reference_passes(gallery):
    assert _kinds(gallery / "configs" / "reference.toml") == (set(), set())


@pytest.mark.parametrize("kind", ENTRIES)
def test_entry_reports_its_kind_and_nothing_else(gallery, kind):
    errors, findings = _kinds(gallery / "configs" / f"{kind}.toml")
    if kind in FINDINGS:
        assert (errors, findings) == (set(), {kind})
    else:
        assert (errors, findings) == ({kind}, set())


@pytest.mark.parametrize("kind", ENTRIES)
def test_entry_is_on_the_page(kind):
    text = PAGE.read_text()
    assert f"### `{kind}`" in text
    assert f'fault("{kind}"' in text
