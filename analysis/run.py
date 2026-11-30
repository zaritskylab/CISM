"""Apply portable paths, then execute a revision workflow as a Python module."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

from analysis._paths import INPUT_DEFAULTS, input_path, input_root, output_root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--list-inputs", action="store_true")
    parser.add_argument("--check-input", dest="check_inputs", action="append", choices=sorted(INPUT_DEFAULTS))
    parser.add_argument("module", nargs="?", help="analysis.<topic>.<script> or multi_class.<script>")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    for name, value in [("CISM_PATHS", args.paths_config), ("CISM_INPUT", args.input_root),
                        ("CISM_OUTPUT", args.output_root)]:
        if value is not None:
            os.environ[name] = str(value.expanduser().resolve())
    if args.list_inputs:
        print(json.dumps({"input_root": str(input_root()), "output_root": str(output_root()),
                          "inputs": {k: str(input_path(k)) for k in INPUT_DEFAULTS}}, indent=2))
        return
    for name in args.check_inputs or []:
        if not input_path(name).exists():
            parser.error(f"Missing input {name}: {input_path(name)}; configure it with --paths-config or --input-root")
    if not args.module or not args.module.startswith(("analysis.", "multi_class.")):
        parser.error("Choose a revision module beginning with analysis. or multi_class.")
    spec = importlib.util.find_spec(args.module)
    if spec is None or not spec.origin:
        parser.error(f"Cannot find revision module: {args.module}")
    # Older report collections use sibling imports such as 'from analyze'.
    # Restrict the added search location to the chosen module's own directory.
    sys.path.insert(0, str(Path(spec.origin).parent))
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    sys.argv = [spec.origin] + arguments
    runpy.run_module(args.module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
