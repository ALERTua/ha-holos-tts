"""Turn the options file of a Home Assistant app into shell `export` lines for docker-entrypoint.sh."""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path

# the start script evaluates the output, so the upper case of a name must be a plain shell variable name
OPTION_NAME = re.compile(r"[a-z][a-z0-9_]*")


def _warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)  # noqa: T201


def main(path: Path) -> None:
    """Print one `export` line for each option of the JSON file. A warning can name an option, never its value."""
    try:
        options = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        # the text of a decode error can quote the file, so only the type of the error is safe to print
        _warn(f"cannot read the options file {path} ({type(e).__name__}). No option applies.")
        return

    if not isinstance(options, dict):
        _warn(f"the options file {path} does not hold a JSON object. No option applies.")
        return

    for name, value in options.items():
        if not OPTION_NAME.fullmatch(name):
            _warn(f"option {name!r} is ignored, because its name does not match {OPTION_NAME.pattern}.")
        elif isinstance(value, list | dict):
            _warn(f"option {name!r} is ignored, because a list or an object cannot be an environment variable.")
        elif value is not None and value != "":
            text = str(int(value)) if isinstance(value, bool) else str(value)
            print(f"export {name.upper()}={shlex.quote(text)}")  # noqa: T201


if __name__ == "__main__":
    main(Path(sys.argv[1]))
