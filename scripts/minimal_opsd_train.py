"""Compatibility entry point matching the implementation anchor named in the paper."""

import sys

from ccic.cli import main


if __name__ == "__main__":
    main(["train", *sys.argv[1:]])

