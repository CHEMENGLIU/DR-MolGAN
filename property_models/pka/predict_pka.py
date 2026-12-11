"""Predict all nitrogen-centred microstate pKa values with pKaSolver.

Examples
--------
python predict_pka.py                 # run the prediction table
python predict_pka.py --dataset prediction
python predict_pka.py --limit 3       # test the first three rows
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
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm

from pkasolver.query import QueryModel, calculate_microstate_pka_values


# ======================== Settings you may modify ==========================
ONLY_DIMORPHITE = False          # False: robust state-by-state enumeration
RETRY_FAILED = True              # Retry failed rows when the script is rerun
PKA_MIN = 0.5                    # Range used internally by pKaSolver
PKA_MAX = 13.5
# ===========================================================================

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs"

DATASETS = {
    "prediction": {
        "input": ROOT.parent / "classification/prediction_amine.csv",
        "output": OUTPUT_ROOT / "prediction_amine_pka.csv",
        "checkpoint": OUTPUT_ROOT / "prediction_amine_pka_checkpoint.jsonl",
    },
}


def valid_molecule(smiles):
    """Return an RDKit molecule or None without raising an exception."""
    if pd.isna(smiles) or not str(smiles).strip():
        return None
    return Chem.MolFromSmiles(str(smiles).strip())


def choose_smiles(row):
    """Prefer canonical_smiles, then fall back to smiles."""
    for column in ("canonical_smiles", "smiles"):
        if column in row.index:
            mol = valid_molecule(row[column])
            if mol is not None:
                return str(row[column]).strip(), column, mol
    raise ValueError("Neither canonical_smiles nor smiles can be parsed by RDKit")


def nitrogen_states(states):
    """Keep N-centred states and sort by molecular atom index, then pKa."""
    results = []
    for state in states:
        atom_index = int(state.reaction_center_idx)
        reference = state.deprotonated_mol
        if atom_index >= reference.GetNumAtoms():
            continue
        if reference.GetAtomWithIdx(atom_index).GetAtomicNum() != 7:
            continue
        results.append({
            "atom_index": atom_index,
            "pka": float(state.pka),
            "std": float(state.pka_stddev),
            "protonated_smiles": Chem.MolToSmiles(state.protonated_mol, isomericSmiles=True),
            "deprotonated_smiles": Chem.MolToSmiles(state.deprotonated_mol, isomericSmiles=True),
        })
    return sorted(results, key=lambda item: (item["atom_index"], item["pka"]))


def predict_one(row, query_model):
    """Predict one molecule and return a JSON-serializable checkpoint record."""
    smiles, source_column, mol = choose_smiles(row)
    try:
        states = calculate_microstate_pka_values(
            mol,
            only_dimorphite=ONLY_DIMORPHITE,
            query_model=query_model,
        )
    finally:
        # The bundled Dimorphite-DL bridge uses this fixed temporary filename.
        (REPO / "property_models/pkasolver/pkasolver/scripts/outputs/test.pkl").unlink(missing_ok=True)
    results = nitrogen_states(states)
    return {
        "status": "success" if results else "no_nitrogen_pka_found",
        "error": "",
        "used_smiles": smiles,
        "smiles_source": source_column,
        "n_pka": len(results),
        "states": results,
    }


def load_checkpoint(path):
    """Read valid JSONL records; the last record for each row wins."""
    records = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                records[int(record["row_id"])] = record
            except (json.JSONDecodeError, KeyError, ValueError):
                continue  # tolerate an incomplete final line after interruption
    return records


def append_checkpoint(path, record):
    """Durably save one molecule immediately after it finishes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def wide_output(data, records):
    """Append dynamically sized pKa_1, pKa_2, ... columns to original rows."""
    output = data.copy()
    output["pka_status"] = "not_processed"
    output["pka_error"] = ""
    output["pka_used_smiles"] = ""
    output["pka_smiles_source"] = ""
    output["n_predicted_nitrogen_pka"] = 0
    maximum = max((record.get("n_pka", 0) for record in records.values()), default=0)

    for number in range(1, maximum + 1):
        for suffix in ("", "_atom_index", "_std", "_protonated_smiles", "_deprotonated_smiles"):
            output[f"pKa_{number}{suffix}"] = np.nan if suffix in ("", "_std", "_atom_index") else ""

    for row_id, record in records.items():
        if row_id >= len(output):
            continue
        output.at[row_id, "pka_status"] = record.get("status", "failed")
        output.at[row_id, "pka_error"] = record.get("error", "")
        output.at[row_id, "pka_used_smiles"] = record.get("used_smiles", "")
        output.at[row_id, "pka_smiles_source"] = record.get("smiles_source", "")
        output.at[row_id, "n_predicted_nitrogen_pka"] = record.get("n_pka", 0)
        for number, state in enumerate(record.get("states", []), start=1):
            output.at[row_id, f"pKa_{number}"] = state["pka"]
            output.at[row_id, f"pKa_{number}_atom_index"] = state["atom_index"]
            output.at[row_id, f"pKa_{number}_std"] = state["std"]
            output.at[row_id, f"pKa_{number}_protonated_smiles"] = state["protonated_smiles"]
            output.at[row_id, f"pKa_{number}_deprotonated_smiles"] = state["deprotonated_smiles"]
    return output


def run_dataset(name, query_model, limit=None):
    config = DATASETS[name]
    config["checkpoint"].unlink(missing_ok=True)
    data = pd.read_csv(config["input"])
    if limit is not None:
        data = data.iloc[:limit].copy()
    records = load_checkpoint(config["checkpoint"])

    for row_id, row in tqdm(data.iterrows(), total=len(data), desc=name):
        previous = records.get(int(row_id))
        if previous and (previous.get("status") == "success" or not RETRY_FAILED):
            continue
        try:
            result = predict_one(row, query_model)
        except Exception as exc:
            result = {
                "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "used_smiles": "", "smiles_source": "", "n_pka": 0, "states": [],
            }
        record = {"row_id": int(row_id), **result}
        append_checkpoint(config["checkpoint"], record)
        records[int(row_id)] = record

    result = wide_output(data, records)
    config["output"].parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(config["output"], index=False, encoding="utf-8-sig")
    counts = result["pka_status"].value_counts(dropna=False).to_dict()
    print(f"{name}: rows={len(result)}, status={counts}, output={config['output']}")


def main(dataset, limit):
    print("Loading the 25-model pKaSolver ensemble once...")
    query_model = QueryModel()
    names = [dataset]
    for name in names:
        run_dataset(name, query_model, limit=limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch-predict nitrogen-centred amine pKa values")
    parser.add_argument("--dataset", choices=list(DATASETS), default="prediction")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N rows for a quick test")
    args = parser.parse_args()
    main(args.dataset, args.limit)
