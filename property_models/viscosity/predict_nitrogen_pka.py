"""Predict independent N-site pKa values using the local pKaSolver ensemble."""

# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path

from pathlib import Path

# Editable settings
ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'data/class_3_poly_amine_with_descriptors_expanded.csv'
OUTPUT = output_path(__file__, default='nitrogen_pka/molecules.csv')
SITE_OUTPUT = output_path(__file__, default='nitrogen_pka/sites.csv')
CHECKPOINT = output_path(__file__, default='nitrogen_pka/checkpoint.jsonl')
PKASOLVER_ROOT = ROOT.parent / 'pkasolver'
SMILES_COLUMN = 'smiles'
PREDICTION_ATTEMPTS = 2
RETRY_FAILED_SITES = True
TORCH_THREADS = 1
PROGRESS_EVERY = 25

import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
from rdkit import Chem

sys.path.insert(0, str(PKASOLVER_ROOT))
from pkasolver.data import mol_to_paired_mol_data
from pkasolver.ml import dataset_to_dataloader
from pkasolver.query import QueryModel, selected_node_features, selected_edge_features


def protonate_nitrogen(mol, index):
    """Add exactly one H+ at index, preserving all other atoms and bonds."""
    original = mol.GetAtomWithIdx(index)
    if original.GetFormalCharge() > 0 or original.GetTotalValence() >= 4:
        raise ValueError('N is already positively charged or has no supported valence for H+ addition.')
    protonated = Chem.Mol(mol)
    atom = protonated.GetAtomWithIdx(index)
    atom.SetNumExplicitHs(original.GetTotalNumHs() + 1)
    atom.SetNoImplicit(True)
    atom.SetFormalCharge(original.GetFormalCharge() + 1)
    Chem.SanitizeMol(protonated)
    for before, after in zip(mol.GetAtoms(), protonated.GetAtoms()):
        change = int(before.GetIdx() == index)
        if (after.GetFormalCharge() - before.GetFormalCharge() != change
                or after.GetTotalNumHs() - before.GetTotalNumHs() != change):
            raise ValueError('Protonation changed an unexpected atom or hydrogen count.')
    before_bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()))
                    for b in mol.GetBonds()]
    after_bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()))
                   for b in protonated.GetBonds()]
    if before_bonds != after_bonds:
        raise ValueError('Protonation unexpectedly changed the heavy-atom bonds.')
    return protonated


def predict_site(mol, index, model):
    result = dict(n_atom_index=index, input_N_charge=mol.GetAtomWithIdx(index).GetFormalCharge(),
                  pka=None, ensemble_std=None, status='structure_failed', error='',
                  attempts=0, protonated_smiles='')
    try:
        protonated = protonate_nitrogen(mol, index)
        result['protonated_smiles'] = Chem.MolToSmiles(protonated)
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        if mol.GetAtomWithIdx(index).GetFormalCharge() > 0 or mol.GetAtomWithIdx(index).GetTotalValence() >= 4:
            result['status'] = 'not_applicable'
        return result
    errors = []
    for attempt in range(1, PREDICTION_ATTEMPTS + 1):
        result['attempts'] = attempt
        try:
            paired = mol_to_paired_mol_data(protonated, mol, index,
                                           selected_node_features, selected_edge_features)
            loader = dataset_to_dataloader([paired], batch_size=1, shuffle=False)
            with torch.no_grad():
                pka, std = model.predict_pka_value(loader)
            if not np.isfinite([pka, std]).all() or std < 0:
                raise ValueError('Non-finite prediction or invalid ensemble standard deviation.')
            result.update(pka=float(pka), ensemble_std=float(std), status='success',
                          error=' | '.join(errors))
            return result
        except Exception as exc:
            errors.append(f'Attempt {attempt}: {type(exc).__name__}: {exc}')
    result.update(status='prediction_failed', error=' | '.join(errors))
    return result


def main(limit=None):
    torch.set_num_threads(TORCH_THREADS)
    data = pd.read_csv(INPUT, encoding='utf-8-sig')
    if limit is not None: data = data.head(limit)
    CHECKPOINT.unlink(missing_ok=True)
    input_hash = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    # A configuration fingerprint prevents stale records from other model/code versions.
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for path in sorted((PKASOLVER_ROOT / 'pkasolver/trained_model_without_epik').glob('*.pt')):
        digest.update(path.read_bytes())
    run_hash = digest.hexdigest()
    cached = {}
    if CHECKPOINT.exists():
        for line in CHECKPOINT.read_text(encoding='utf-8').splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # An interrupted final write must not block recovery.
            if record.get('input_sha256') == input_hash and record.get('run_sha256') == run_hash:
                cached[(record['row_index'], record['n_atom_index'])] = record
    print('Loading the 25-model pKaSolver ensemble...', flush=True)
    model = QueryModel()
    site_rows, summary_rows = [], []
    with CHECKPOINT.open('a', encoding='utf-8') as checkpoint:
        for row_index, row in data.iterrows():
            smiles = str(row[SMILES_COLUMN])
            mol = Chem.MolFromSmiles(smiles)
            indices = [] if mol is None else [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7]
            sites = []
            for index in indices:
                result = cached.get((row_index, index))
                if result is None or (RETRY_FAILED_SITES and result['status'] not in ('success', 'not_applicable')):
                    result = dict(row_index=int(row_index), smiles=smiles,
                                  input_sha256=input_hash, run_sha256=run_hash,
                                  **predict_site(mol, index, model))
                    checkpoint.write(json.dumps(result, allow_nan=False) + '\n')
                    checkpoint.flush()
                sites.append(result)
                site_rows.append({**row.to_dict(), **{k: v for k, v in result.items()
                                                     if k not in ('input_sha256', 'run_sha256', 'smiles')},
                                  'input_smiles': smiles})
            valid = [s['pka'] for s in sites if s['status'] == 'success']
            status = ('invalid_smiles' if mol is None else 'no_nitrogen' if not sites
                      else 'success' if len(valid) == len(sites) else 'partial_success' if valid else 'failed')
            summary = dict(n_N_atoms=len(indices), n_valid_pka=len(valid), pka_status=status,
                           N_pka_min=min(valid) if valid else None,
                           N_pka_mean=float(np.mean(valid)) if valid else None,
                           N_pka_max=max(valid) if valid else None)
            for number, site in enumerate(sites, 1):
                for name in ('n_atom_index', 'pka', 'ensemble_std', 'status', 'error'):
                    summary[f'N{number}_{name}'] = site[name]
            summary_rows.append(summary)
            if (row_index + 1) % PROGRESS_EVERY == 0 or row_index + 1 == len(data):
                print(f'Processed {row_index + 1}/{len(data)} molecules', flush=True)
    summary = pd.DataFrame(summary_rows)
    if 'n_N_atoms' in data:
        np.testing.assert_array_equal(data.n_N_atoms, summary.n_N_atoms)
    import joblib
    cfg = json.loads((REPO/'pretrained/viscosity/model_config.json').read_text())
    model = joblib.load(REPO/'pretrained/viscosity/GBDT_Descriptors_viscosity.joblib')
    combined = pd.concat([data.drop(columns=[c for c in summary if c in data]), summary], axis=1)
    combined['predicted_viscosity'] = model.predict(data[cfg['features']].to_numpy(float))
    combined['prediction_unit'] = cfg['target_unit']
    combined.to_csv(OUTPUT, index=False, encoding='utf-8-sig')
    sites = pd.DataFrame(site_rows)
    sites.to_csv(SITE_OUTPUT, index=False, encoding='utf-8-sig')
    print(summary.pka_status.value_counts().to_string())
    print(f'Site status counts:\n{sites.status.value_counts().to_string()}')
    print(f'Saved: {OUTPUT}\nSaved: {SITE_OUTPUT}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    main(args.limit)
