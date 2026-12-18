"""Internal POSIX helper: apply child-process limits, then replace itself with a tool."""

from __future__ import annotations

import os
import resource
import sys

MAX_FILE_LIMIT = 128 * 1024 * 1024
MAX_CPU_SECONDS = 360
MAX_ADDRESS_SPACE = 4 * 1024 * 1024 * 1024


def _set_limit(kind: int, target: int) -> None:
    soft, hard = resource.getrlimit(kind)
    hard_value = target if hard == resource.RLIM_INFINITY else min(target, hard)
    soft_value = min(target, hard_value)
    resource.setrlimit(kind, (soft_value, hard_value))


def main() -> None:
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        raise SystemExit("invalid guarded-process invocation")
    try:
        max_file_bytes = int(sys.argv[1])
    except ValueError as exc:
        raise SystemExit("invalid guarded-process file limit") from exc
    if not 1 <= max_file_bytes <= MAX_FILE_LIMIT:
        raise SystemExit("guarded-process file limit is out of bounds")
    command = sys.argv[3:]
    if not command or not command[0]:
        raise SystemExit("missing guarded-process executable")

    _set_limit(resource.RLIMIT_CPU, MAX_CPU_SECONDS)
    if hasattr(resource, "RLIMIT_AS"):
        _set_limit(resource.RLIMIT_AS, MAX_ADDRESS_SPACE)
    _set_limit(resource.RLIMIT_FSIZE, max_file_bytes)
    if hasattr(resource, "RLIMIT_CORE"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
