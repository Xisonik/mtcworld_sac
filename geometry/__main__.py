"""Command line for the geometry experiment.

``check``, ``analyze`` and ``report`` run on CPU. Training, probe collection
and interpolation with ``--eval`` use the same GPU JAX stack as ``train.py``.
"""

from __future__ import annotations

import os
import sys


HELP = """\
Usage: python -m geometry <command> [options]

  check                         permutation, CKA, SVCCA and scale checks (no simulator)
  train --config FILE           train the missing seeds; skips finished ones
  probes --config FILE          collect in-distribution, cross-task and OOD observations
  analyze --config FILE         pairwise distances, CKA, behavior, task matrices
  report --config FILE          figures and report.md from the analysis arrays
  interpolate --config FILE --task NAME --seed-a N --seed-b M [--eval]

train options:
  --dry-run                     print what would run
  --restart-incomplete          delete unfinished seeds and start them over
  --task NAME                   train only this task
  --seed N                      train only this seed
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(HELP)
        return 0
    command, rest = argv[0], argv[1:]
    cpu_commands = {"check", "analyze", "report"}
    interpolate_without_eval = command == "interpolate" and "--eval" not in rest
    if command in cpu_commands or interpolate_without_eval:
        os.environ["JAX_PLATFORMS"] = "cpu"
    if command == "check":
        from geometry.checks import run_checks

        return run_checks()
    if command == "train":
        from geometry.train_one import train_command

        return train_command(rest)
    if command == "probes":
        from geometry.probes import probes_command

        return probes_command(rest)
    if command == "analyze":
        from geometry.analyze import analyze_command

        return analyze_command(rest)
    if command == "report":
        from geometry.report import report_command

        return report_command(rest)
    if command == "interpolate":
        from geometry.interpolate import interpolate_command

        return interpolate_command(rest)
    print(f"unknown command {command!r}\n\n{HELP}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
