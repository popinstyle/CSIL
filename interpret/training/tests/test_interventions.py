import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Geometry import Point3D

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'engine')]
from attention_utils import load_model_module
from interventions import (center_info, encoding_table, neutral_graph, reflected_graph,
                           js_divergence)
from statistics_utils import expected_transitions, topk_inclusion, bootstrap_mean


class ReflectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model_module()
        cls.registry = json.loads((ROOT / 'substructure_registry.json').read_text())

    def _features(self, mol, mol_h, cid, smiles, edges):
        m = self.model
        centers = m._find_chiral_centers_safely(mol)
        cip, volume, det, roles = m._chirality_features(mol, mol_h, True, cid, centers=centers)
        coords = np.asarray([list(mol_h.GetConformer(cid).GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
        frames = m._chiral_local_frames(mol_h, coords, centers, mol.GetNumAtoms()) if edges else None
        edge, attr = m._make_atom_edges(mol, coords, True, 4.5, 16, 16, frames)
        member, medge, mx = m._make_motifs(mol, cip, volume, True)
        cx, mask = m._chiral_center_features(cip, volume, det, True)
        return dict(atom_x=m._atom_features(mol, cip, volume, True), atom_role=torch.tensor(roles),
            chiral_x=cx, chiral_mask=mask, atom_edge_index=edge, atom_edge_attr=attr,
            atom_to_motif=member, motif_edge_index=medge, motif_x=mx,
            explain_smiles=smiles, num_atoms=mol.GetNumAtoms(), num_motifs=len(mx),
            stereo_isomer_index=0, stereo_state_id=0)

    def test_feature_flip_equals_rebuilding_from_reflected_coordinates(self):
        for drug, anchor in self.registry['anchors'].items():
            smiles = anchor['reference_smiles']
            mol = Chem.MolFromSmiles(smiles)
            h, confs, source = self.model._embed_conformers(mol, drug, 42, 128, 1, .5)
            cid, _, valid = confs[0]
            self.assertTrue(valid)
            for edges in (False, True):
                with self.subTest(drug=drug, chiral_edges=edges):
                    native = self._features(mol, h, cid, smiles, edges)
                    flip = reflected_graph(native, edges)
                    new_mol = Chem.MolFromSmiles(flip['explain_smiles'])
                    new_h = Chem.Mol(h)
                    center = center_info(native)[0]
                    new_h.GetAtomWithIdx(center).InvertChirality()
                    Chem.AssignStereochemistry(new_h, cleanIt=True, force=True)
                    conf = new_h.GetConformer(cid)
                    for i in range(new_h.GetNumAtoms()):
                        p = conf.GetAtomPosition(i)
                        conf.SetAtomPosition(i, Point3D(-p.x, p.y, p.z))
                    rebuilt = self._features(new_mol, new_h, cid, flip['explain_smiles'], edges)
                    for key in ('atom_x', 'chiral_x', 'motif_x', 'atom_edge_attr', 'atom_edge_index', 'atom_to_motif', 'atom_role', 'chiral_mask'):
                        self.assertTrue(torch.allclose(flip[key], rebuilt[key], atol=2e-6, rtol=2e-6), (drug, edges, key))
                    back = reflected_graph(flip, edges)
                    for key, value in native.items():
                        if torch.is_tensor(value): self.assertTrue(torch.equal(back[key], value), key)
                    neutral1, neutral2 = neutral_graph(native, flip), neutral_graph(flip, native)
                    for key in ('atom_x', 'chiral_x', 'motif_x', 'atom_edge_attr'):
                        self.assertTrue(torch.equal(neutral1[key], neutral2[key]))
                    self.assertTrue(torch.equal(native['chiral_x'][:, -1], flip['chiral_x'][:, -1]), 'CIP-sign times determinant-sign must stay invariant')

    def test_reject_unrecognized_schema(self):
        m = self.model
        a = self.registry['anchors']['DB08496']
        graphs, _ = m._build_variant_conformer_graphs('DB08496', a['reference_smiles'], 0, 0, 4.5, 16, 16, 128, 1, .5)
        graph = graphs[0]
        graph['chiral_x'] = graph['chiral_x'][:, :9]
        with self.assertRaisesRegex(ValueError, 'schema'):
            reflected_graph(graph)


class EvaluationTest(unittest.TestCase):
    def test_padding_and_mask_keep_stereo_and_direct_branch(self):
        x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        stereo = torch.tensor([4., 3., 2., 1.])
        table, ids = encoding_table({'wide': (x, stereo), 'short': (x[:3], stereo), 'mask': (x[:3], stereo, 1)})
        values, masks, direct = table
        self.assertEqual(masks[ids['short']].tolist(), [True, True, True, False, False, False])
        self.assertEqual(masks[ids['mask']].tolist(), [True, False, True, False, False, False])
        self.assertTrue(torch.equal(values[ids['mask'], 2], x[2]))
        self.assertTrue(torch.equal(direct[ids['mask']], stereo))
        with self.assertRaisesRegex(ValueError, 'ordinary'):
            encoding_table({'bad': (x[:3], stereo, 2)})

    def test_tied_ranks_and_joint_probabilities(self):
        np.testing.assert_allclose(topk_inclusion([1, 1, 1], 2), [2/3] * 3)
        transitions = expected_transitions([3, 2, 1], [1, 2, 3], 1)
        np.testing.assert_allclose(sum(transitions.values()), np.ones(3))
        self.assertEqual(transitions['R_only'][0], 1)
        self.assertEqual(transitions['S_only'][2], 1)

    def test_no_effect_and_single_group_statistics(self):
        self.assertEqual(js_divergence([.25, .75], [.25, .75]), 0.)
        self.assertGreater(js_divergence([1., 0.], [0., 1.]), 0.)
        self.assertIsNone(bootstrap_mean([1.], 'one')['ci95_low'])
        self.assertEqual(bootstrap_mean([2.] * 8, 'constant')['ci95_high'], 2.)


if __name__ == '__main__':
    unittest.main()
