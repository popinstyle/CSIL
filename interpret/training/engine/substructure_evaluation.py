
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from substructure_core import evaluate, normalized_metadata, PROTOCOL, REGISTRY


def evaluate_substructures(metadata, comparisons, scores, epoch, exact=False):
    ordinary = {key: list(value[:-1]) for key, value in scores.items()}
    tables = evaluate(normalized_metadata({'drugs': metadata}, 'your_method'), comparisons,
                      ordinary, 'your_method_attention', epoch, exact=exact)
    return tables, dict(PROTOCOL, score='Existing bidirectional Q marginal attention; stereo excluded from ranking only')
