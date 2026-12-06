
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("chidek855_original", Path(__file__).with_name("modeltask1 2.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
