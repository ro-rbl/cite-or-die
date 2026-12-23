#!/usr/bin/env python3
"""Entry point for cite-or-die."""

import sys
from cite_or_die.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
