
import sys
from run_composition import main

if __name__ == "__main__":
    sys.argv += ["--scenario", "new_parent_new_parent", "--full-only"]
    sys.exit(main())
