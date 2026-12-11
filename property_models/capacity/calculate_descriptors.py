"""Recalculate capacity descriptors and compare them with the saved descriptor table."""
from __future__ import annotations

# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "outputs/descriptors/cycle_capacity_with_pka.csv"
REFERENCE = None
OUTPUT = HERE / "outputs/descriptors"
CANDIDATE_OUTPUT = HERE / "outputs/candidate_descriptors"

DESCRIPTOR_COLUMNS = [
    "n_primary_amine", "n_secondary_amine", "n_tertiary_amine", "n_amine_N",
    "n_NH_amine", "mean_alpha_C_degree", "max_alpha_C_degree",
    "mean_beta_C_degree", "max_beta_C_degree", "has_cyclic_amine",
    "n_cyclic_amine_N", "min_amine_ring_size", "max_amine_ring_size",
    "n_alcohol_OH", "n_phenol_OH", "n_ether_O", "n_carbonyl_O", "MW",
    "TPSA", "LogP", "HBD", "HBA", "RotatableBonds", "FractionCSP3",
    "HeavyAtomCount", "RingCount", "AromaticRingCount",
]

INTEGER_COLUMNS = {
    "n_primary_amine", "n_secondary_amine", "n_tertiary_amine", "n_amine_N",
    "n_NH_amine", "max_alpha_C_degree", "max_beta_C_degree",
    "has_cyclic_amine", "n_cyclic_amine_N", "min_amine_ring_size",
    "max_amine_ring_size", "n_alcohol_OH", "n_phenol_OH", "n_ether_O",
    "n_carbonyl_O", "HBD", "HBA", "RotatableBonds", "HeavyAtomCount",
    "RingCount", "AromaticRingCount",
}


def is_carbonyl_carbon(atom):
    return atom.GetAtomicNum() == 6 and any(
        bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetOtherAtom(atom).GetAtomicNum() in (8, 16)
        for bond in atom.GetBonds()
    )


def is_sulfonyl_or_phosphoryl(atom):
    return atom.GetAtomicNum() in (15, 16) and any(
        bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetOtherAtom(atom).GetAtomicNum() == 8
        for bond in atom.GetBonds()
    )


def is_basic_aliphatic_amine_n(atom):
    if atom.GetAtomicNum() != 7 or atom.GetIsAromatic() or atom.GetFormalCharge() != 0:
        return False
    if atom.GetHybridization() != Chem.HybridizationType.SP3:
        return False
    if any(bond.GetBondType() != Chem.BondType.SINGLE for bond in atom.GetBonds()):
        return False
    neighbors = list(atom.GetNeighbors())
    if not 1 <= len(neighbors) <= 3:
        return False
    if any(neighbor.GetIsAromatic() for neighbor in neighbors):
        return False
    if any(is_carbonyl_carbon(n) or is_sulfonyl_or_phosphoryl(n) for n in neighbors):
        return False
    if any(neighbor.GetAtomicNum() not in (6, 7) for neighbor in neighbors):
        return False
    return atom.GetTotalNumHs(includeNeighbors=True) + len(neighbors) == 3


def classify_amine_nitrogens(mol):
    groups = {2: [], 1: [], 0: []}
    for atom in mol.GetAtoms():
        if is_basic_aliphatic_amine_n(atom):
            groups[atom.GetTotalNumHs(includeNeighbors=True)].append(atom.GetIdx())
    return groups[2], groups[1], groups[0]


def local_carbon_degrees(mol, nitrogen_indices):
    alpha = {
        neighbor.GetIdx()
        for nitrogen_index in nitrogen_indices
        for neighbor in mol.GetAtomWithIdx(nitrogen_index).GetNeighbors()
        if neighbor.GetAtomicNum() == 6
    }
    beta = {
        neighbor.GetIdx()
        for alpha_index in alpha
        for neighbor in mol.GetAtomWithIdx(alpha_index).GetNeighbors()
        if neighbor.GetAtomicNum() == 6
    }
    alpha_values = [mol.GetAtomWithIdx(index).GetDegree() for index in alpha]
    beta_values = [mol.GetAtomWithIdx(index).GetDegree() for index in beta]
    return (
        float(np.mean(alpha_values)) if alpha_values else 0.0,
        int(max(alpha_values)) if alpha_values else 0,
        float(np.mean(beta_values)) if beta_values else 0.0,
        int(max(beta_values)) if beta_values else 0,
    )


def cyclic_descriptors(mol, nitrogen_indices):
    rings = list(mol.GetRingInfo().AtomRings())
    cyclic = [index for index in nitrogen_indices if mol.GetAtomWithIdx(index).IsInRing()]
    sizes = [len(ring) for ring in rings if any(index in ring for index in cyclic)]
    return int(bool(cyclic)), len(cyclic), min(sizes, default=0), max(sizes, default=0)


def oxygen_descriptors(mol):
    alcohol = phenol = ether = carbonyl = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 8:
            continue
        bonds = list(atom.GetBonds())
        if any(
            bond.GetBondType() == Chem.BondType.DOUBLE
            and bond.GetOtherAtom(atom).GetAtomicNum() == 6
            for bond in bonds
        ):
            carbonyl += 1
            continue
        carbons = [neighbor for neighbor in atom.GetNeighbors() if neighbor.GetAtomicNum() == 6]
        has_h = atom.GetTotalNumHs(includeNeighbors=True) > 0
        if has_h and any(neighbor.GetIsAromatic() for neighbor in carbons):
            phenol += 1
        elif has_h and carbons:
            alcohol += 1
        elif (
            not has_h
            and atom.GetFormalCharge() == 0
            and len(carbons) == 2
            and all(bond.GetBondType() == Chem.BondType.SINGLE for bond in bonds)
        ):
            ether += 1
    return alcohol, phenol, ether, carbonyl


def calculate_descriptors(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    primary, secondary, tertiary = classify_amine_nitrogens(mol)
    nitrogen_indices = primary + secondary + tertiary
    mean_alpha, max_alpha, mean_beta, max_beta = local_carbon_degrees(mol, nitrogen_indices)
    has_ring, cyclic_count, min_ring, max_ring = cyclic_descriptors(mol, nitrogen_indices)
    alcohol, phenol, ether, carbonyl = oxygen_descriptors(mol)
    return {
        "n_primary_amine": len(primary), "n_secondary_amine": len(secondary),
        "n_tertiary_amine": len(tertiary), "n_amine_N": len(nitrogen_indices),
        "n_NH_amine": len(primary) + len(secondary),
        "mean_alpha_C_degree": mean_alpha, "max_alpha_C_degree": max_alpha,
        "mean_beta_C_degree": mean_beta, "max_beta_C_degree": max_beta,
        "has_cyclic_amine": has_ring, "n_cyclic_amine_N": cyclic_count,
        "min_amine_ring_size": min_ring, "max_amine_ring_size": max_ring,
        "n_alcohol_OH": alcohol, "n_phenol_OH": phenol, "n_ether_O": ether,
        "n_carbonyl_O": carbonyl, "MW": Descriptors.MolWt(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol), "LogP": Crippen.MolLogP(mol),
        "HBD": Lipinski.NumHDonors(mol), "HBA": Lipinski.NumHAcceptors(mol),
        "RotatableBonds": Lipinski.NumRotatableBonds(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "HeavyAtomCount": Lipinski.HeavyAtomCount(mol),
        "RingCount": Lipinski.RingCount(mol),
        "AromaticRingCount": Lipinski.NumAromaticRings(mol),
    }


def compare(source_path, reference_path, output_dir, tolerance):
    source = pd.read_csv(source_path)
    reference = pd.read_csv(reference_path)
    if len(source) != len(reference):
        raise RuntimeError(f"Row count differs: source={len(source)}, reference={len(reference)}")
    if not source["SMILES"].astype(str).equals(reference["SMILES"].astype(str)):
        raise RuntimeError("SMILES order differs between source and reference tables")

    recalculated = pd.DataFrame(
        [calculate_descriptors(smiles) for smiles in source["SMILES"]],
        columns=DESCRIPTOR_COLUMNS,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    recalculated.to_csv(output_dir / "recalculated_descriptors.csv", index=False, encoding="utf-8-sig")

    report = []
    mismatch_masks = []
    for column in DESCRIPTOR_COLUMNS:
        expected = pd.to_numeric(reference[column], errors="raise").to_numpy(float)
        actual = recalculated[column].to_numpy(float)
        difference = np.abs(actual - expected)
        mismatch = difference > tolerance
        mismatch_masks.append(mismatch)
        report.append({
            "descriptor": column,
            "mismatch_count": int(mismatch.sum()),
            "max_absolute_difference": float(difference.max()),
            "mean_absolute_difference": float(difference.mean()),
            "same_within_tolerance": bool(not mismatch.any()),
        })
    report_frame = pd.DataFrame(report)
    report_frame.to_csv(output_dir / "descriptor_comparison_report.csv", index=False, encoding="utf-8-sig")

    mismatch_rows = np.any(np.column_stack(mismatch_masks), axis=1)
    differing = reference.loc[mismatch_rows, ["SMILES"] + DESCRIPTOR_COLUMNS].copy()
    for column in DESCRIPTOR_COLUMNS:
        differing[f"recalculated_{column}"] = recalculated.loc[mismatch_rows, column].to_numpy()
    differing.to_csv(output_dir / "descriptor_mismatches.csv", index=False, encoding="utf-8-sig")

    print(f"Rows checked: {len(source)}")
    print(f"Descriptors checked: {len(DESCRIPTOR_COLUMNS)}")
    print(f"Tolerance: {tolerance:g}")
    print(f"Descriptors matching: {int(report_frame['same_within_tolerance'].sum())}/{len(report_frame)}")
    print(f"Rows with any mismatch: {int(mismatch_rows.sum())}/{len(source)}")
    print(f"Report directory: {output_dir}")
    if mismatch_rows.any():
        print("Mismatched descriptors:")
        print(report_frame.loc[~report_frame["same_within_tolerance"], [
            "descriptor", "mismatch_count", "max_absolute_difference"
        ]].to_string(index=False))
    else:
        print("All descriptors match the reference table within tolerance.")


def calculate_candidate_file(input_path, output_dir):
    """Recalculate descriptors for a candidate file using its lowercase smiles column."""
    data = pd.read_csv(input_path)
    if 'SMILES' in data and 'smiles' not in data:
        data = data.rename(columns={'SMILES': 'smiles'})
    if "smiles" not in data.columns:
        raise ValueError(f"Missing smiles column in {input_path}")
    recalculated = pd.DataFrame(
        [calculate_descriptors(smiles) for smiles in data["smiles"]],
        columns=DESCRIPTOR_COLUMNS,
    )
    output = data.drop(columns=[column for column in DESCRIPTOR_COLUMNS if column in data])
    descriptor_position = min(
        [data.columns.get_loc(column) for column in DESCRIPTOR_COLUMNS if column in data],
        default=len(output.columns),
    )
    output = pd.concat(
        [output.iloc[:, :descriptor_position], recalculated,
         output.iloc[:, descriptor_position:]],
        axis=1,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{input_path.stem}_with_descriptors.csv"
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"{input_path.name}: {len(output)} rows -> {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--candidate-files", nargs="+", type=Path)
    parser.add_argument("--candidate-output-dir", type=Path, default=CANDIDATE_OUTPUT)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()
    args.output_dir = output_path(__file__, args.output_dir)
    args.candidate_output_dir = output_path(__file__, args.candidate_output_dir)
    if args.candidate_files:
        for candidate_file in args.candidate_files:
            calculate_candidate_file(candidate_file, args.candidate_output_dir)
    else:
        if args.reference is None:
            calculate_candidate_file(args.source, args.output_dir)
        else:
            compare(args.source, args.reference, args.output_dir, args.tolerance)


if __name__ == "__main__":
    main()
