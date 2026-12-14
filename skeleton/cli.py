"""Command line: `skeleton kind=<kind> name=<name> [gh=private|public] [dest=<folder>] [dry=true]`.

Arguments are key=value pairs, like Hydra overrides, so the command reads the same as the projects it creates.
"""

import sys

from skeleton import __version__
from skeleton.generate import KINDS, Options, generate

USAGE = f"""skeleton {__version__}: start a new project from a tested template.

  skeleton kind=<kind> name=<name> [gh=private|public] [dest=<folder>] [dry=true]

  kind   {' | '.join(KINDS)}
  name   name of the new folder (and of the GitHub repository)
  gh     private or public: also creates the repository on GitHub and pushes;
         omitted: local only
  dest   where to create the folder (default: the folder that holds Skeleton,
         e.g. ~/Projects; installed from a wheel: the current folder)
  dry    true: show what would happen, change nothing

Example:
  skeleton kind=library name=dsipts3 gh=private
"""


def parse(argv: list[str]) -> dict[str, str]:
    """Turn ['kind=library', 'name=x'] into {'kind': 'library', 'name': 'x'}."""
    args = {}
    for a in argv:
        key, sep, value = a.partition("=")
        if not sep or not key or not value:
            raise SystemExit(f"argument '{a}' is not key=value\n\n{USAGE}")
        args[key.strip()] = value.strip()
    return args


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    args = parse(argv)
    unknown = set(args) - {"kind", "name", "gh", "dest", "dry"}
    if unknown:
        raise SystemExit(f"unknown argument(s): {', '.join(sorted(unknown))}\n\n{USAGE}")
    if "kind" not in args or "name" not in args:
        raise SystemExit(f"kind= and name= are required\n\n{USAGE}")
    opts = Options(kind=args["kind"], name=args["name"], gh=args.get("gh"),
                   dest=args.get("dest"), dry=args.get("dry", "false").lower() in ("1", "true", "yes"))
    generate(opts)
    return 0
