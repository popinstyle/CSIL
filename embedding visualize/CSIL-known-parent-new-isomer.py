

import runpy
import sys
from pathlib import Path


SCENARIO = "known_parent_new_isomer"
SHARED_RUNNER = Path(__file__).resolve().with_name("MKG-FENN-task1.py")


def fixed_scenario_argv(arguments):
    
    filtered = [arguments[0]]
    skip_next = False
    for argument in arguments[1:]:
        if skip_next:
            skip_next = False
            continue
        if argument == "--split_scenario":
            skip_next = True
            continue
        if argument.startswith("--split_scenario="):
            continue
        filtered.append(argument)
    return filtered + ["--split_scenario", SCENARIO]


if __name__ == "__main__":
    sys.argv = fixed_scenario_argv(sys.argv)
    runpy.run_path(str(SHARED_RUNNER), run_name="__main__")
