
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'engine')]
from attention_utils import load_model_module
import interventions


class NativeEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.module = load_model_module()
        cls.registry = json.loads((ROOT / 'substructure_registry.json').read_text())
        cls.ids = list(cls.registry['anchors'])
        graphs = []
        for drug in cls.ids:
            gg, _ = cls.module._build_variant_conformer_graphs(drug,
                cls.registry['anchors'][drug]['reference_smiles'], 0, 0, 4.5, 16, 16, 128, 5, 0.)
            for g in gg:
                g['stereo_state_id'] = cls.module.STEREO_STATE_TO_ID['pure']
            graphs.append(gg)
        cls.graphs = graphs

    def make_net(self):
        settings = dict(determinant_channels='full', rbf_bins=16, chiral_edge_features=False)
        store = self.module.MolecularGraphStore(self.ids, copy.deepcopy(self.graphs),
                                               {'explain_graph_settings': settings})
        net = self.module.CSIL(store, event_num=82, hidden_dim=128,
            atom_layers=3, motif_layers=2, heads=4, coattention_dim=32, dropout=.1).eval()
        return net

    def test_all_packed_inputs_equal_and_conditions_encoded_individually(self):
        net = self.make_net()
        original = net.graph_store
        original.prepare_device_cache(torch.device('cpu'))
        cached_tensor = original._g_atom_x
        saved = {k: v.clone() for k, v in net.state_dict().items()}
        batch_sizes = []
        real_encode = net._encode_unique_drugs
        def tracked(indices):
            batch_sizes.append(len(indices))
            return real_encode(indices)
        with mock.patch.object(net, '_encode_unique_drugs', side_effect=tracked):
            encoded, audit = interventions.checked_anchor_encodings(net, self.ids, self.module)
        self.assertEqual(batch_sizes, [1] * 12)
        self.assertIs(net.graph_store, original)
        self.assertIs(original._g_atom_x, cached_tensor)
        self.assertEqual(len(encoded), 12)
        self.assertTrue(all(r['conformers'] == 5 for r in audit))
        self.assertTrue(all(r['native_input_fields_checked'] for r in audit))
        for key, value in net.state_dict().items():
            self.assertTrue(torch.equal(saved[key], value))
        for drug in self.ids:
            direct = interventions.encode_indices(net, [self.ids.index(drug)], chunk_size=1)
            for a, b in zip(direct[self.ids.index(drug)], encoded[drug + ':native']):
                torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)

    def test_changed_native_input_is_rejected(self):
        net = self.make_net()
        original = net.graph_store
        real_builder = interventions.build_anchor_variants
        def corrupted(*args):
            variants, audit = real_builder(*args)
            variants.graphs[0][0]['atom_x'][0, 0] += .01
            return variants, audit
        with mock.patch.object(interventions, 'build_anchor_variants', side_effect=corrupted):
            with self.assertRaisesRegex(ValueError, 'Native encoder INPUT differs.*atom_x'):
                interventions.checked_anchor_encodings(net, self.ids, self.module)
        self.assertIs(net.graph_store, original)

    def test_stale_cache_is_rejected(self):
        net = self.make_net()
        net.graph_store.prepare_device_cache(torch.device('cpu'))
        net.graph_store._g_atom_x[0, 0] += .01
        with self.assertRaisesRegex(ValueError, 'Native encoder INPUT differs.*atom_x'):
            interventions.checked_anchor_encodings(net, self.ids, self.module)


if __name__ == '__main__':
    unittest.main()
