"""Recalculate site-level amine pKa values and aggregate them as descriptors.

This script does NOT summarize the existing pKa_1/pKa_2/... columns.  It uses
pKaSolver to predict every ordinary aliphatic amine N independently from the
same input molecular charge state, then calculates molecular min/mean/max.

Run in the pka conda environment:
    python recalculate_pka_descriptors.py
    python recalculate_pka_descriptors.py --dataset prediction
"""
from __future__ import annotations

# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path


import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from pkasolver.chem import create_conjugate
from pkasolver.data import mol_to_paired_mol_data
from pkasolver.ml import dataset_to_dataloader
from pkasolver.query import QueryModel, selected_edge_features, selected_node_features


# ======================== Settings you may modify ==========================
RETRY_INCOMPLETE = True
# ===========================================================================

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs"

# Reuse the maintained ordinary-amine definition from capacity.
sys.path.insert(0, str(ROOT.parent / "capacity"))
from calculate_descriptors import is_basic_aliphatic_amine_n  # noqa: E402


DATASETS = {
    "prediction": {
        "input": ROOT.parent / "classification/prediction_amine.csv",
        "output": OUTPUT_ROOT / "prediction_amine_with_descriptors_recalculated_pka.csv",
        "checkpoint": OUTPUT_ROOT / "prediction_recalculated_pka_descriptor_checkpoint.jsonl",
    },
}


def parse_molecule(smiles):
    if pd.isna(smiles) or not str(smiles).strip():
        return None
    return Chem.MolFromSmiles(str(smiles).strip())


def make_nitrogen_pair(mol, atom_index):
    """Build a conjugate pair differing by one proton at the selected N."""
    atom = mol.GetAtomWithIdx(atom_index)
    charge_before = atom.GetFormalCharge()
    reference_pka = 13.5 if charge_before > 0 else 0.0
    conjugate = create_conjugate(
        mol, atom_index, pka=reference_pka, pH=7.4,
        ignore_danger=True, known_pka_values=False,
    )
    charge_after = conjugate.GetAtomWithIdx(atom_index).GetFormalCharge()
    if charge_after > charge_before:
        protonated, deprotonated = conjugate, mol
    elif charge_after < charge_before:
        protonated, deprotonated = mol, conjugate
    else:
        raise RuntimeError("No charge change after conjugate generation")
    Chem.SanitizeMol(protonated)
    Chem.SanitizeMol(deprotonated)
    return protonated, deprotonated


def predict_one(smiles, query_model):
    mol = parse_molecule(smiles)
    if mol is None:
        return {
            "status": "invalid_smiles", "error": "SMILES could not be parsed",
            "n_target": 0, "sites": [],
        }

    nitrogen_indices = [
        atom.GetIdx() for atom in mol.GetAtoms()
        if is_basic_aliphatic_amine_n(atom)
    ]
    if not nitrogen_indices:
        return {
            "status": "no_ordinary_amine_n", "error": "",
            "n_target": 0, "sites": [],
        }

    sites, errors = [], []
    for atom_index in nitrogen_indices:
        try:
            protonated, deprotonated = make_nitrogen_pair(mol, atom_index)
            paired_data = mol_to_paired_mol_data(
                protonated, deprotonated, atom_index,
                selected_node_features, selected_edge_features,
            )
            loader = dataset_to_dataloader([paired_data], batch_size=1, shuffle=False)
            pka, std = query_model.predict_pka_value(loader)
            sites.append({
                "atom_index": int(atom_index),
                "pka": float(pka),
                "std": float(std),
            })
        except Exception as exc:
            errors.append(f"N{atom_index}: {type(exc).__name__}: {exc}")

    sites.sort(key=lambda item: item["atom_index"])
    if len(sites) == len(nitrogen_indices):
        status = "success"
    elif sites:
        status = "partial_success"
    else:
        status = "failed"
    return {
        "status": status,
        "error": " | ".join(errors),
        "n_target": len(nitrogen_indices),
        "sites": sites,
    }


def load_checkpoint(path):
    records = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                records[int(record["row_id"])] = record
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return records


def append_checkpoint(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def add_aggregate_columns(data, records):
    output = data.copy()
    new_columns = {
        "recalc_pka_status": "not_processed",
        "recalc_pka_error": "",
        "n_target_amine_N": 0,
        "n_valid_amine_pKa": 0,
        "amine_pKa_coverage": np.nan,
        "amine_pKa_min": np.nan,
        "amine_pKa_mean": np.nan,
        "amine_pKa_max": np.nan,
        "amine_pKa_site_values": "",
        "amine_pKa_site_std": "",
    }
    for column, default in new_columns.items():
        output[column] = default

    for row_id, record in records.items():
        if row_id >= len(output):
            continue
        sites = record.get("sites", [])
        values = [float(site["pka"]) for site in sites]
        target = int(record.get("n_target", 0))
        output.at[row_id, "recalc_pka_status"] = record.get("status", "failed")
        output.at[row_id, "recalc_pka_error"] = record.get("error", "")
        output.at[row_id, "n_target_amine_N"] = target
        output.at[row_id, "n_valid_amine_pKa"] = len(values)
        output.at[row_id, "amine_pKa_coverage"] = len(values) / target if target else np.nan
        if values:
            output.at[row_id, "amine_pKa_min"] = min(values)
            output.at[row_id, "amine_pKa_mean"] = float(np.mean(values))
            output.at[row_id, "amine_pKa_max"] = max(values)
            output.at[row_id, "amine_pKa_site_values"] = "; ".join(
                f'N{site["atom_index"]}:{site["pka"]:.6f}' for site in sites
            )
            output.at[row_id, "amine_pKa_site_std"] = "; ".join(
                f'N{site["atom_index"]}:{site["std"]:.6f}' for site in sites
            )
    return output


def run_dataset(name, query_model, limit=None):
    config = DATASETS[name]
    config["checkpoint"].unlink(missing_ok=True)
    data = pd.read_csv(config["input"])
    if "smiles" not in data:
        raise KeyError(f'{config["input"].name} does not contain a smiles column')

    records = load_checkpoint(config["checkpoint"])
    row_ids = list(range(len(data)))
    if limit is not None:
        row_ids = row_ids[:limit]

    for row_id in tqdm(row_ids, desc=f"{name} site-pKa"):
        previous = records.get(row_id)
        same_molecule = previous and previous.get("smiles") == data.at[row_id, "smiles"]
        if same_molecule and (previous.get("status") == "success" or not RETRY_INCOMPLETE):
            continue
        result = predict_one(data.at[row_id, "smiles"], query_model)
        record = {"row_id": row_id, "smiles": data.at[row_id, "smiles"], **result}
        append_checkpoint(config["checkpoint"], record)
        records[row_id] = record

    output = add_aggregate_columns(data, records)
    config["output"].parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(config["output"], index=False, encoding="utf-8-sig")
    print(f"\n{name}: {len(output)} rows -> {config['output']}")
    print(output["recalc_pka_status"].value_counts(dropna=False).to_string())
    print("\nAggregate descriptor statistics:")
    print(output[["amine_pKa_min", "amine_pKa_mean", "amine_pKa_max",
                  "amine_pKa_coverage"]].describe().T.to_string())


def main(dataset, limit):
    print("Loading the 25-model pKaSolver ensemble...")
    query_model = QueryModel()
    names = [dataset]
    for name in names:
        run_dataset(name, query_model, limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Recalculate every ordinary amine-N pKa and aggregate min/mean/max"
    )
    parser.add_argument("--dataset", choices=list(DATASETS), default="prediction")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N rows for a quick test")
    args = parser.parse_args()
    main(args.dataset, args.limit)
