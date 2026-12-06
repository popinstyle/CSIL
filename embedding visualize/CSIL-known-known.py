
import sys
from run_composition import main

if __name__ == "__main__":
    sys.argv += ["--scenario", "known_known", "--full-only"]
    sys.exit(main())
