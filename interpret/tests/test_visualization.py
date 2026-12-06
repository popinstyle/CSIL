
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'visualization'))
from prepare_inputs import target_atoms, coverage, prepare


class CoverageTests(unittest.TestCase):
    def test_mapped_targets_survive_atom_renumbering(self):
        smiles = 'CC(=O)C[C@H](c1ccccc1)c1c(O)c2ccccc2oc1=O'
        mol = Chem.MolFromSmiles(smiles)
        original = target_atoms(smiles)
        self.assertEqual(original['ketone'], [1, 2, 3])
        self.assertEqual(original['fused_benzene'], [14, 15, 16, 17, 18, 19])
        order = list(reversed(range(mol.GetNumAtoms())))
        reordered = Chem.RenumberAtoms(mol, order)
        new_smiles = Chem.MolToSmiles(reordered, canonical=False)
        new_mol = Chem.MolFromSmiles(new_smiles)
        mapping = mol.GetSubstructMatch(new_mol, useChirality=True)
        self.assertEqual(len(mapping), mol.GetNumAtoms())
        for name, indices in target_atoms(new_smiles).items():
            self.assertEqual(set(mapping[i] for i in indices), set(original[name]))

    def test_ties_partial_coverage_and_union_rule(self):
        motifs = [{'atom_indices': [0, 1, 2, 3]}, {'atom_indices': [0, 1]}, {'atom_indices': [5, 6]}]
        targets = {'ketone': [0, 1, 2], 'fused_benzene': [5, 6]}
        scores, _ = coverage([2, 1, 2], motifs, targets)
        self.assertEqual(scores, dict(ketone=.5, fused_benzene=.5, total=1.))
        scores, _ = coverage([1, 3, 2], motifs, targets)
        self.assertEqual(scores['ketone'], 0.)  
        scores, _ = coverage([3, 1, 2], [{'atom_indices': [0, 1, 2, 5, 6]}, *motifs[1:]], targets)
        self.assertEqual(scores['total'], 1.)  

    def test_reference_results_are_recomputed(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            qa = prepare(ROOT / 'reference_results/csil_epoch_0020', ROOT / 'reference_results/metddi',
                         ROOT / 'training/data/prepared', out)
            self.assertEqual(qa['epoch'], 20)
            data = pd.read_csv(out / 'target_coverage_summary.csv').set_index(['method', 'drug'])
            for method, side, expected in [('MeTDDI', 'R', [0, 3, 3]), ('MeTDDI', 'S', [0, 3, 3]),
                                           ('CSIL', 'R', [136, 9, 145]), ('CSIL', 'S', [78, 31, 109])]:
                np.testing.assert_allclose(data.loc[(method, side + '-warfarin'), ['ketone', 'fused_benzene', 'total']].astype(float), expected)
            states = pd.read_csv(out / 'selection_states.csv').set_index('motif')
            np.testing.assert_allclose(states.R_only_percent, np.array([53.5, 2, 2]) / 152 * 100)
            np.testing.assert_allclose(states.S_only_percent, np.array([2, 31.5, 24]) / 152 * 100)
            pairs = pd.read_csv(out / 'pair_level_coverage.csv')
            self.assertEqual(len(pairs), 608)  
            self.assertEqual(pairs[pairs.method == 'CSIL'].unit_id.nunique(), 152)
            layout = json.loads((out / 'target_layout.json').read_text())
            self.assertEqual(layout['methods']['CSIL']['R']['targets'], layout['methods']['CSIL']['S']['targets'])


if __name__ == '__main__':
    unittest.main()
