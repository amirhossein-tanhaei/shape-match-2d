"""Show all member 6 plots using real pipeline results."""

import sys

from main import main

if __name__ == "__main__":
    sys.exit(main(["--show"] + sys.argv[1:]))
