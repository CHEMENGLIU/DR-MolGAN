
# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path

# https://github.com/nicola-decao/MolGAN/blob/master/utils/sparse_molecular_dataset.py

import pickle
import numpy as np
from pathlib import Path

from rdkit import Chem
from datetime import datetime


class SparseMolecularDataset():

    def load(self, filename, subset=1):

        with open(filename, 'rb') as f:
            self.__dict__.update(pickle.load(f))     # update the current dict with the loaded one

        self.train_idx = np.random.choice(self.train_idx, int(len(self.train_idx) * subset), replace=False)
        self.test_idx = np.random.choice(self.test_idx, int(len(self.test_idx) * subset), replace=False)

        self.train_count = len(self.train_idx)
        self.test_count = len(self.test_idx)

        self.__len = self.train_count + self.test_count

    def save(self, filename):
        filename = output_path(__file__, filename)
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with open(filename, 'wb') as f:
            pickle.dump(self.__dict__, f)
        self.log('Saved dataset to {}'.format(Path(filename).resolve()))

    def generate(self, filename, add_h=False, filters=lambda x: True, size=None, test=0.1):
        self.log('Extracting {}..'.format(filename))

        filename = str(filename)
        if filename.endswith('.sdf'):
            raw = list(Chem.SDMolSupplier(filename))
        elif filename.endswith('.smi'):
            with open(filename, encoding='utf-8-sig') as handle:
                raw = [Chem.MolFromSmiles(line.strip()) for line in handle if line.strip()]
        else:
            raise ValueError('Expected .smi or .sdf input')
        self.data = [mol for mol in raw if mol is not None]

        self.data = list(map(Chem.AddHs, self.data)) if add_h else self.data
        self.data = list(filter(filters, self.data))
        self.data = self.data[:size]

        self.log('Extracted {} out of {} molecules {}adding Hydrogen!'.format(len(self.data),
                                                                              len(raw),
                                                                              '' if add_h else 'not '))

        self._generate_encoders_decoders()
        self._generate_AX()

        self.data = np.array(self.data)
        self.smiles = np.array(self.smiles)
        self.data_S = np.stack(self.data_S)
        self.data_A = np.stack(self.data_A)
        self.data_X = np.stack(self.data_X)
        self.data_D = np.stack(self.data_D)
        self.data_F = np.stack(self.data_F)
        self.data_Le = np.stack(self.data_Le)
        self.data_Lv = np.stack(self.data_Lv)

        self.vertexes = self.data_F.shape[-2]
        self.features = self.data_F.shape[-1]

        self._generate_train_test(test)




    def _generate_encoders_decoders(self):
        self.log('Creating atoms encoder and decoder..')
        atom_labels = sorted(set([atom.GetAtomicNum() for mol in self.data for atom in mol.GetAtoms()] + [0]))
        self.atom_encoder_m = {l: i for i, l in enumerate(atom_labels)}
        self.atom_decoder_m = {i: l for i, l in enumerate(atom_labels)}
        self.atom_num_types = len(atom_labels)
        self.log('Created atoms encoder and decoder with {} atom types and 1 PAD symbol!'.format(
            self.atom_num_types - 1))

        self.log('Creating bonds encoder and decoder..')
        bond_labels = [Chem.rdchem.BondType.ZERO] + list(sorted(set(bond.GetBondType()
                                                                    for mol in self.data
                                                                    for bond in mol.GetBonds())))

        self.bond_encoder_m = {l: i for i, l in enumerate(bond_labels)}
        self.bond_decoder_m = {i: l for i, l in enumerate(bond_labels)}
        self.bond_num_types = len(bond_labels)
        self.log('Created bonds encoder and decoder with {} bond types and 1 PAD symbol!'.format(
            self.bond_num_types - 1))

        self.log('Creating SMILES encoder and decoder..')
        smiles_labels = ['E'] + list(set(c for mol in self.data for c in Chem.MolToSmiles(mol)))
        self.smiles_encoder_m = {l: i for i, l in enumerate(smiles_labels)}
        self.smiles_decoder_m = {i: l for i, l in enumerate(smiles_labels)}
        self.smiles_num_types = len(smiles_labels)
        self.log('Created SMILES encoder and decoder with {} types and 1 PAD symbol!'.format(
            self.smiles_num_types - 1))


    def _generate_AX(self):
        self.log('Creating features and adjacency matrices..')

        data = []
        smiles = []
        data_S = []
        data_A = []
        data_X = []
        data_D = []
        data_F = []
        data_Le = []
        data_Lv = []

        max_length = max(mol.GetNumAtoms() for mol in self.data)
        max_length_s = max(len(Chem.MolToSmiles(mol)) for mol in self.data)

        for i, mol in enumerate(self.data):
            A = self._genA(mol, connected=True, max_length=max_length)
            D = np.count_nonzero(A, -1)
            if A is not None:
                data.append(mol)
                smiles.append(Chem.MolToSmiles(mol))
                data_S.append(self._genS(mol, max_length=max_length_s))
                data_A.append(A)
                data_X.append(self._genX(mol, max_length=max_length))
                data_D.append(D)
                data_F.append(self._genF(mol, max_length=max_length))

                L = D - A
                Le, Lv = np.linalg.eigh(L)

                data_Le.append(Le)
                data_Lv.append(Lv)

        self.log(date=False)
        self.log('Created {} features and adjacency matrices  out of {} molecules!'.format(len(data),
                                                                                           len(self.data)))

        self.data = data
        self.smiles = smiles
        self.data_S = data_S
        self.data_A = data_A
        self.data_X = data_X
        self.data_D = data_D
        self.data_F = data_F
        self.data_Le = data_Le
        self.data_Lv = data_Lv
        self.__len = len(self.data)

    def _genA(self, mol, connected=True, max_length=None):

        max_length = max_length if max_length is not None else mol.GetNumAtoms()

        A = np.zeros(shape=(max_length, max_length), dtype=np.int32)

        begin, end = [b.GetBeginAtomIdx() for b in mol.GetBonds()], [b.GetEndAtomIdx() for b in mol.GetBonds()]
        bond_type = [self.bond_encoder_m[b.GetBondType()] for b in mol.GetBonds()]

        A[begin, end] = bond_type
        A[end, begin] = bond_type

        degree = np.sum(A[:mol.GetNumAtoms(), :mol.GetNumAtoms()], axis=-1)

        return A if connected and (degree > 0).all() else None

    def _genX(self, mol, max_length=None):

        max_length = max_length if max_length is not None else mol.GetNumAtoms()

        return np.array([self.atom_encoder_m[atom.GetAtomicNum()] for atom in mol.GetAtoms()] + [0] * (
                    max_length - mol.GetNumAtoms()), dtype=np.int32)

    def _genS(self, mol, max_length=None):

        max_length = max_length if max_length is not None else len(Chem.MolToSmiles(mol))

        return np.array([self.smiles_encoder_m[c] for c in Chem.MolToSmiles(mol)] + [self.smiles_encoder_m['E']] * (
                    max_length - len(Chem.MolToSmiles(mol))), dtype=np.int32)

    def _genF(self, mol, max_length=None):

        max_length = max_length if max_length is not None else mol.GetNumAtoms()

        features = np.array([[*[a.GetDegree() == i for i in range(5)],
                              *[a.GetExplicitValence() == i for i in range(9)],
                              *[int(a.GetHybridization()) == i for i in range(1, 7)],
                              *[a.GetImplicitValence() == i for i in range(9)],
                              a.GetIsAromatic(),
                              a.GetNoImplicit(),
                              *[a.GetNumExplicitHs() == i for i in range(5)],
                              *[a.GetNumImplicitHs() == i for i in range(5)],
                              *[a.GetNumRadicalElectrons() == i for i in range(5)],
                              a.IsInRing(),
                              *[a.IsInRingSize(i) for i in range(2, 9)]] for a in mol.GetAtoms()], dtype=np.int32)

        return np.vstack((features, np.zeros((max_length - features.shape[0], features.shape[1]))))




    def matrices2mol(self, node_labels, edge_labels, strict=False, require_connected=False):
        active_nodes = [idx for idx, label in enumerate(node_labels) if int(label) != 0]
        if not active_nodes:
            return None

        active_set = set(active_nodes)
        adjacency = {idx: set() for idx in active_nodes}
        for start, end in zip(*np.nonzero(edge_labels)):
            start, end = int(start), int(end)
            if start <= end or start not in active_set or end not in active_set:
                continue
            adjacency[start].add(end)
            adjacency[end].add(start)

        components = []
        remaining = set(active_nodes)
        while remaining:
            root = remaining.pop()
            stack = [root]
            component = {root}
            while stack:
                node = stack.pop()
                for neighbor in adjacency[node]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.add(neighbor)
                        stack.append(neighbor)
            components.append(component)

        if require_connected and len(components) != 1:
            return None

        keep_nodes = max(
            components,
            key=lambda component: (
                len(component),
                sum(len(adjacency[node] & component) for node in component),
            ),
        )

        mol = Chem.RWMol()
        idx_map = {}
        for old_idx in sorted(keep_nodes):
            node_label = int(node_labels[old_idx])
            idx_map[old_idx] = mol.AddAtom(Chem.Atom(self.atom_decoder_m[node_label]))

        for start, end in zip(*np.nonzero(edge_labels)):
            start, end = int(start), int(end)
            if start > end and start in idx_map and end in idx_map:
                bond_label = int(edge_labels[start, end])
                mol.AddBond(idx_map[start], idx_map[end], self.bond_decoder_m[bond_label])

        mol = mol.GetMol()
        if strict:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                mol = None

        return mol

    def matrices2mol_with_connectivity(self, node_labels, edge_labels):
        """Return largest fragment plus a dense connectivity reward.

        Invalid graphs receive ``(None, 0)``. For a chemically valid graph,
        connectivity is the largest-component atom count divided by the total
        active-atom count.
        """
        active_nodes = [idx for idx, label in enumerate(node_labels) if int(label) != 0]
        if not active_nodes:
            return None, 0.0

        active_set = set(active_nodes)
        adjacency = {idx: set() for idx in active_nodes}
        full_mol = Chem.RWMol()
        idx_map = {}
        try:
            for old_idx in active_nodes:
                label = int(node_labels[old_idx])
                idx_map[old_idx] = full_mol.AddAtom(Chem.Atom(self.atom_decoder_m[label]))
            for start, end in zip(*np.nonzero(edge_labels)):
                start, end = int(start), int(end)
                if start <= end or start not in active_set or end not in active_set:
                    continue
                bond_label = int(edge_labels[start, end])
                full_mol.AddBond(idx_map[start], idx_map[end], self.bond_decoder_m[bond_label])
                adjacency[start].add(end)
                adjacency[end].add(start)
            Chem.SanitizeMol(full_mol.GetMol())
        except Exception:
            return None, 0.0

        components = []
        remaining = set(active_nodes)
        while remaining:
            root = remaining.pop()
            stack = [root]
            component = {root}
            while stack:
                node = stack.pop()
                for neighbor in adjacency[node]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.add(neighbor)
                        stack.append(neighbor)
            components.append(component)

        connectivity = max(map(len, components)) / float(len(active_nodes))
        largest_fragment = self.matrices2mol(
            node_labels, edge_labels, strict=True, require_connected=False
        )
        if largest_fragment is None:
            return None, 0.0
        return largest_fragment, float(connectivity)

    def seq2mol(self, seq, strict=False):
        mol = Chem.MolFromSmiles(''.join([self.smiles_decoder_m[e] for e in seq if e != 0]))

        if strict:
            try:
                Chem.SanitizeMol(mol)
            except:
                mol = None

        return mol

    def _generate_train_test(self, test):

        self.log('Creating train and test sets..')

        test = int(test * len(self))
        train = len(self) - test

        self.all_idx = np.random.permutation(len(self))
        self.train_idx = self.all_idx[0:train]
        self.test_idx = self.all_idx[train:]

        self.train_counter = 0
        self.test_counter = 0

        self.train_count = train
        self.test_count = test

        self.log('Created train ({} items) and test ({} items) sets!'.format(train, test))

    def _next_batch(self, counter, count, idx, batch_size):
        if batch_size is not None:
            if counter + batch_size >= count:
                counter = 0
                np.random.shuffle(idx)

            output = [obj[idx[counter:counter + batch_size]]
                      for obj in (self.data, self.smiles, self.data_S, self.data_A, self.data_X,
                                  self.data_D, self.data_F, self.data_Le, self.data_Lv)]

            counter += batch_size
        else:
            output = [obj[idx] for obj in (self.data, self.smiles, self.data_S, self.data_A, self.data_X,
                                           self.data_D, self.data_F, self.data_Le, self.data_Lv)]

        return [counter] + output

    def next_train_batch(self, batch_size=None):
        out = self._next_batch(counter=self.train_counter, count=self.train_count,
                               idx=self.train_idx, batch_size=batch_size)
        self.train_counter = out[0]

        return out[1:]

    def next_test_batch(self, batch_size=None):
        out = self._next_batch(counter=self.test_counter, count=self.test_count,
                               idx=self.test_idx, batch_size=batch_size)
        self.test_counter = out[0]

        return out[1:]

    @staticmethod
    def log(msg='', date=True):
        print(str(datetime.now().strftime('%Y-%m-%d %H:%M:%S')) + ' ' + str(msg) if date else str(msg))

    def __len__(self):
        return self.__len


if __name__ == '__main__':
    import argparse
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Build a new graph dataset without replacing publication data.')
    parser.add_argument('--input', type=Path, default=root/'data_processing/amine_data.smi')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'outputs/amine_data.sparsedataset')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-atoms', type=int, default=20)
    args = parser.parse_args()
    np.random.seed(args.seed)
    data = SparseMolecularDataset()
    data.generate(str(args.input), test=0.1, filters=lambda x: x.GetNumAtoms() <= args.max_atoms)
    data.save(str(output_path(__file__, args.output)))
