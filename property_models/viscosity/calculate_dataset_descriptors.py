"""Expand current descriptor tables with 2D topology, VSA and charge features."""

# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path

from pathlib import Path
from itertools import combinations, product
import sys

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
INPUT_FILES = ['viscosity_single_only_with_descriptors_expanded.csv',
               'class_3_poly_amine_with_descriptors_expanded.csv']
SMILES_COLUMN = 'smiles'
OUTPUT_SUFFIX = '_expanded'  # Preserve current filtered tables and labels.
MISSING_DISTANCE = 0
GASTEIGER_ITERATIONS = 12
TOPOLOGY_FEATURES = [
    'BertzCT', 'BalabanJ', 'Chi0', 'Chi1', 'Chi0n', 'Chi1n', 'Chi2n',
    'Chi3n', 'Chi4n', 'Chi0v', 'Chi1v', 'Chi2v', 'Chi3v', 'Chi4v',
    'Kappa1', 'Kappa2', 'Kappa3', 'LabuteASA', 'MolMR', 'FractionCSP3',
]
VSA_FEATURES = ([f'SlogP_VSA{i}' for i in range(1, 13)]
                + [f'SMR_VSA{i}' for i in range(1, 11)]
                + [f'PEOE_VSA{i}' for i in range(1, 15)])
CHARGE_FEATURES = ['Gasteiger_heavy_min', 'Gasteiger_heavy_max',
                   'Gasteiger_heavy_std', 'Gasteiger_heavy_abs_mean',
                   'Gasteiger_amine_N_min', 'Gasteiger_amine_N_max',
                   'Gasteiger_amine_N_mean']
DERIVED_FEATURES = ['n_N_atoms', 'n_O_atoms', 'amine_sites_per_kg',
                    'NH_amine_sites_per_kg']

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdPartialCharges
import json
import hashlib

sys.path.insert(0, str(ROOT.parent / 'capacity'))
from calculate_descriptors_check import calculate_descriptors, classify_amine_nitrogens

FEATURES = [
    'MW', 'TPSA', 'LogP', 'HBD', 'HBA', 'n_primary_amine',
    'n_secondary_amine', 'n_tertiary_amine', 'n_alcohol_OH',
    'n_ether_O', 'RotatableBonds', 'RingCount', 'n_cyclic_amine_N',
    'mean_alpha_C_degree', 'max_alpha_C_degree', 'n_NH_amine',
    'mean_beta_C_degree', 'max_beta_C_degree', 'min_amine_ring_size',
    'max_amine_ring_size', 'HeavyAtomCount',
]
DISTANCES = ['min_NN_distance', 'mean_NN_distance',
             'min_N_OH_distance', 'mean_N_OH_distance']
EXTRA_FEATURES = TOPOLOGY_FEATURES + VSA_FEATURES + CHARGE_FEATURES + DERIVED_FEATURES
ALL_FEATURES = FEATURES + DISTANCES + EXTRA_FEATURES


def extra_features(mol):
    values = {name: float(getattr(Descriptors, name)(mol))
              for name in TOPOLOGY_FEATURES + VSA_FEATURES}
    charged = Chem.Mol(mol)
    rdPartialCharges.ComputeGasteigerCharges(
        charged, nIter=GASTEIGER_ITERATIONS, throwOnParamFailure=True)
    charges = np.array([float(a.GetProp('_GasteigerCharge')) for a in charged.GetAtoms()])
    groups = classify_amine_nitrogens(mol)
    indices = [i for group in groups for i in group]
    if not indices:
        raise ValueError('No amine N for the amine-charge descriptors.')
    nc = charges[indices]
    values.update(zip(CHARGE_FEATURES, [charges.min(), charges.max(), charges.std(),
                                        np.abs(charges).mean(), nc.min(), nc.max(), nc.mean()]))
    mw = Descriptors.MolWt(mol)
    values.update(n_N_atoms=sum(a.GetAtomicNum() == 7 for a in mol.GetAtoms()),
                  n_O_atoms=sum(a.GetAtomicNum() == 8 for a in mol.GetAtoms()),
                  amine_sites_per_kg=1000 * len(indices) / mw,
                  NH_amine_sites_per_kg=1000 * (len(groups[0]) + len(groups[1])) / mw)
    return values


def distance_features(mol):
    """Count bonds along shortest paths; absent pairs are encoded as zero."""
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('Disconnected structures need a separate distance convention.')
    nitrogen = [i for group in classify_amine_nitrogens(mol) for i in group]
    # Carbon-bound hydroxyl oxygen, excluding water and N-OH groups.
    hydroxyl = [a.GetIdx() for a in mol.GetAtoms()
                if a.GetAtomicNum() == 8 and a.GetTotalNumHs(includeNeighbors=True) > 0
                and any(n.GetAtomicNum() == 6 for n in a.GetNeighbors())
                and all(b.GetBondType() == Chem.BondType.SINGLE for b in a.GetBonds())]
    matrix = Chem.GetDistanceMatrix(mol)
    nn = [matrix[i, j] for i, j in combinations(nitrogen, 2)]
    no = [matrix[i, j] for i, j in product(nitrogen, hydroxyl)]
    values = []
    for pairs in [nn, no]:
        values.extend([int(min(pairs)), float(np.mean(pairs))] if pairs
                      else [MISSING_DISTANCE, MISSING_DISTANCE])
    return dict(zip(DISTANCES, values))


def read_csv(path):
    for encoding in ['utf-8-sig', 'gb18030']:
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'Unsupported CSV encoding: {path}')


def main():
    manifest = {'rdkit_version': rdBase.rdkitVersion,
                'gasteiger_iterations': GASTEIGER_ITERATIONS,
                'feature_groups': {'original': FEATURES + DISTANCES,
                                   'topology': TOPOLOGY_FEATURES, 'vsa': VSA_FEATURES,
                                   'charge': CHARGE_FEATURES, 'derived': DERIVED_FEATURES},
                'datasets': []}
    for filename in INPUT_FILES:
        source = DATA_DIR / filename
        original = source.read_bytes()
        raw = read_csv(source)
        rows = []
        for index, smiles in enumerate(raw[SMILES_COLUMN]):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f'{filename}, CSV row {index + 2}: invalid SMILES')
            old = calculate_descriptors(smiles)
            try:
                rows.append({**{f: old[f] for f in FEATURES}, **distance_features(mol),
                             **extra_features(mol)})
            except Exception as exc:
                raise ValueError(f'{filename}, CSV row {index + 2}: {exc}') from exc
        descriptors = pd.DataFrame(rows, columns=ALL_FEATURES)
        assert np.isfinite(descriptors.to_numpy(float)).all(), 'Non-finite descriptor values.'
        # Existing descriptors must agree; keep their original column values/order.
        existing = [f for f in ALL_FEATURES if f in raw.columns]
        np.testing.assert_allclose(raw[existing].astype(float), descriptors[existing],
                                   rtol=1e-6, atol=1e-8)
        added = [f for f in ALL_FEATURES if f not in raw.columns]
        output = output_path(__file__, default='descriptors/' + source.name)
        if output.resolve() == source.resolve():
            raise ValueError('Output must differ from input.')
        pd.concat([raw, descriptors[added]], axis=1).to_csv(output, index=False, encoding='utf-8-sig')
        saved = read_csv(output)
        assert saved[raw.columns].equals(raw)
        np.testing.assert_allclose(saved[ALL_FEATURES].astype(float), descriptors, rtol=1e-6, atol=1e-8)
        assert source.read_bytes() == original
        constant = [f for f in ALL_FEATURES if descriptors[f].nunique() <= 1]
        manifest['datasets'].append(dict(input=filename, output=output.name, n_rows=len(raw),
            input_sha256=hashlib.sha256(original).hexdigest(), added_features=added,
            constant_features=constant))
        print(f'{output.name}: {len(raw)} rows, {len(ALL_FEATURES)} descriptors '
              f'({len(added)} added); {len(constant)} constant columns retained.')
    (output_path(__file__, default='descriptors/expanded_descriptor_manifest.json')).write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
