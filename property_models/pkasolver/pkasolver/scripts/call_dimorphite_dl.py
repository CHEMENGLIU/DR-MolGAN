
# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path

import argparse
import pickle

from pkasolver import run_with_mol_list
from rdkit import Chem

parser = argparse.ArgumentParser()
parser.add_argument("--smiles", default="CCN", help="training set filename, type: .pkl")
parser.add_argument("--min_ph", default="7", help="training set filename, type: .pkl")
parser.add_argument("--max_ph", default="7", help="training set filename, type: .pkl")
parser.add_argument("--pka_precision", default="1", help="training set filename, type: .pkl")
args = parser.parse_args()

mol = Chem.MolFromSmiles(args.smiles)
print(args.smiles)
print(mol)
mol = run_with_mol_list(
    [mol],
    min_ph=float(args.min_ph),
    max_ph=float(args.max_ph),
    pka_precision=float(args.pka_precision),
)
pickle.dump(mol, open(output_path(__file__, default="test.pkl"), "wb"))

