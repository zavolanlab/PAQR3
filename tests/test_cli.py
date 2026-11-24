"""Tests for the paqr3 command-line interface."""

import logging
import sys
from unittest.mock import patch

import pytest

from paqr3.cli import main
from paqr3.version import __version__


def _run(args: list[str]) -> None:
    with patch.object(sys, "argv", ["paqr3", *args]):
        main()


@pytest.fixture
def paths(tmp_path) -> dict[str, str]:
    """Existing (empty) input files and an output directory."""
    out = {}
    for name in ("gtf", "atlas", "pos", "neg", "segs", "sizes"):
        (tmp_path / name).write_text("")
        out[name] = str(tmp_path / name)
    out["out"] = str(tmp_path / "out")
    return out


def _args(command: str, p: dict[str, str]) -> list[str]:
    segment = ["-a", p["gtf"], "-pa", p["atlas"]]
    coverage = ["-c-pos", p["pos"], "-c-neg", p["neg"]]
    inputs = {
        "segment": segment,
        "quant": ["-s", p["segs"], *coverage],
        "full": [*segment, *coverage],
    }[command]
    return [command, *inputs, "-o", p["out"]]


QUANT_DEFAULTS = {
    "max_pas_count": 10,
    "f_stat_threshold": 100.0,
    "posterior_usage_weight": 0.5,
    "pas_cluster_distance": 250,
    "posterior_blend": "usage",
    "n_threads": 1,
    "emit": None,
    "chr_sizes_file": None,
    "use_gzip": True,
}


@pytest.mark.parametrize("command", ["segment", "quant", "full"])
def test_defaults_forwarded(paths, command):
    with patch("paqr3.cli.PAQR3") as paqr3:
        _run(_args(command, paths))
    kwargs = paqr3.call_args.kwargs
    assert kwargs["output_dir"] == paths["out"]
    if command != "quant":
        assert kwargs["annotation_file"] == paths["gtf"]
        assert kwargs["pas_atlas_file"] == paths["atlas"]
        assert kwargs["downstream_exon_extension"] == 200
    if command != "segment":
        assert kwargs["coverage_bw_pos"] == paths["pos"]
        assert kwargs["coverage_bw_neg"] == paths["neg"]
        assert {k: kwargs[k] for k in QUANT_DEFAULTS} == QUANT_DEFAULTS
    run = {
        "segment": paqr3.return_value.run_segment,
        "quant": paqr3.return_value.run_quant,
        "full": paqr3.return_value.run_full,
    }[command]
    run.assert_called_once()
    if command == "quant":
        assert run.call_args.args == (paths["segs"],)


def test_options_forwarded(paths):
    with patch("paqr3.cli.PAQR3") as paqr3:
        _run(
            _args("full", paths)
            + [
                "-de", "300", "-mpc", "5", "-fst", "1e3", "-puw", "0.3",
                "-cd", "100", "-pb", "rpm", "-t", "4", "--no-gzip", "-sid", "S",
                "-e", "observed", "atlas", "-cs", paths["sizes"],
            ]
        )
    kwargs = paqr3.call_args.kwargs
    assert kwargs["downstream_exon_extension"] == 300
    assert {k: kwargs[k] for k in QUANT_DEFAULTS} == {
        "max_pas_count": 5,
        "f_stat_threshold": 1000.0,
        "posterior_usage_weight": 0.3,
        "pas_cluster_distance": 100,
        "posterior_blend": "rpm",
        "n_threads": 4,
        "emit": ["observed", "atlas"],
        "chr_sizes_file": paths["sizes"],
        "use_gzip": False,
    }
    paqr3.return_value.run_full.assert_called_once_with(sample_name="S")


@pytest.mark.parametrize(
    "command, missing",
    [
        ("segment", "gtf"), ("segment", "atlas"), ("quant", "segs"),
        ("quant", "pos"), ("quant", "neg"), ("full", "pos"),
    ],
)
def test_missing_input_file_exits(paths, capsys, command, missing):
    paths[missing] += ".missing"
    with pytest.raises(SystemExit) as exc:
        _run(_args(command, paths))
    assert exc.value.code == 1
    assert "file not found" in capsys.readouterr().err


@pytest.mark.parametrize("sizes", [None, "missing"])
def test_emit_requires_existing_chr_sizes(paths, capsys, sizes):
    extra = ["-e", "mean_cov"]
    if sizes:
        extra += ["-cs", paths["sizes"] + ".missing"]
    with pytest.raises(SystemExit) as exc:
        _run(_args("quant", paths) + extra)
    assert exc.value.code == 1
    assert "--chr-sizes" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["-puw", "1.5"],  # weight outside [0, 1]
        ["-puw", "-0.1"],
        ["-fst", "high"],  # not a number
        ["-pb", "gene"],  # unknown posterior blend
        ["-e", "bogus"],  # unknown emit mode
    ],
)
def test_invalid_option_values_exit(paths, extra):
    with pytest.raises(SystemExit) as exc:
        _run(_args("full", paths) + extra)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "args",
    [
        [],  # no sub-command
        ["segment", "-o", "out"],  # required inputs missing
        ["segment", "-a", "x", "-pa", "y", "-o", "z", "-e", "all"],
        ["segment", "-a", "x", "-pa", "y", "-o", "z", "--no-gzip"],
    ],
)
def test_invalid_command_lines_exit(args):
    with pytest.raises(SystemExit) as exc:
        _run(args)
    assert exc.value.code == 2


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        _run(["--version"])
    assert exc.value.code == 0
    assert f"PAQR3 v{__version__}" in capsys.readouterr().out


@pytest.mark.parametrize("level", ["INFO", "DEBUG"])
def test_verbosity_sets_log_level(paths, level):
    root = logging.getLogger()
    old = root.level
    try:
        with patch("paqr3.cli.PAQR3"):
            _run(_args("segment", paths) + ["-v", level])
        assert root.level == getattr(logging, level)
    finally:
        root.setLevel(old)
