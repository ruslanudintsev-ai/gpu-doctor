"""Allow running the CLI with ``python -m gpu_doctor``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
