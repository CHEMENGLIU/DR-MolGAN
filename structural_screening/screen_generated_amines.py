"""Structure-only first screen for GAN-generated aqueous CO2-capture amines."""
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
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.rdchem import BondType, HybridizationType


INVALID_N_CATEGORIES = [
    "nitrile_n", "nitro_n", "amide_n", "lactam_n", "imide_n",
    "amidine_n", "guanidine_n", "imine_n", "aromatic_n",
    "charged_n", "n_n_bond", "n_o_bond", "other_nonconventional_n",
]


def carbonyl_carbon(atom: Chem.Atom) -> bool:
    return atom.GetAtomicNum() == 6 and any(
        b.GetBondType() == BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 8
        for b in atom.GetBonds()
    )


def carbon_double_bonded_to_n(atom: Chem.Atom) -> bool:
    return atom.GetAtomicNum() == 6 and any(
        b.GetBondType() == BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 7
        for b in atom.GetBonds()
    )


def classify_invalid_n(atom: Chem.Atom) -> set[str]:
    """Return all nonconventional-N labels applicable to one nitrogen atom."""
    labels: set[str] = set()
    bonds = list(atom.GetBonds())
    neighbors = list(atom.GetNeighbors())

    if atom.GetFormalCharge() != 0:
        labels.add("charged_n")
    if atom.GetIsAromatic():
        labels.add("aromatic_n")
    if any(n.GetAtomicNum() == 7 for n in neighbors):
        labels.add("n_n_bond")
    if any(n.GetAtomicNum() == 8 for n in neighbors):
        labels.add("n_o_bond")
    if any(b.GetBondType() == BondType.TRIPLE and b.GetOtherAtom(atom).GetAtomicNum() == 6 for b in bonds):
        labels.add("nitrile_n")
    if any(b.GetBondType() == BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 6 for b in bonds):
        labels.add("imine_n")

    oxygen_neighbors = [n for n in neighbors if n.GetAtomicNum() == 8]
    if atom.GetFormalCharge() > 0 and len(oxygen_neighbors) >= 2:
        labels.add("nitro_n")

    carbonyl_neighbors = [n for n in neighbors if carbonyl_carbon(n)]
    if len(carbonyl_neighbors) >= 2:
        labels.add("imide_n")
    elif len(carbonyl_neighbors) == 1:
        if atom.IsInRing() and carbonyl_neighbors[0].IsInRing():
            labels.add("lactam_n")
        else:
            labels.add("amide_n")

    amidine_carbons = [n for n in neighbors if carbon_double_bonded_to_n(n)]
    for carbon in amidine_carbons:
        n_neighbors = [x for x in carbon.GetNeighbors() if x.GetAtomicNum() == 7]
        if len(n_neighbors) >= 3:
            labels.add("guanidine_n")
        elif len(n_neighbors) >= 2:
            labels.add("amidine_n")

    # Allowed capture sites: neutral, non-aromatic, sp3 N with only single
    # bonds to carbon (implicit/explicit H is allowed). This retains primary,
    # secondary, tertiary, cyclic amines, amino alcohols and polyamines.
    conventional = (
        atom.GetFormalCharge() == 0
        and not atom.GetIsAromatic()
        and atom.GetHybridization() == HybridizationType.SP3
        and 1 <= sum(n.GetAtomicNum() == 6 for n in neighbors) <= 3
        and all(b.GetBondType() == BondType.SINGLE for b in bonds)
        and all(n.GetAtomicNum() in (1, 6) for n in neighbors)
        and not carbonyl_neighbors
        and not amidine_carbons
    )
    if not conventional and not labels:
        labels.add("other_nonconventional_n")
    return labels


def amine_class(atom: Chem.Atom) -> str:
    carbon_neighbors = sum(n.GetAtomicNum() == 6 for n in atom.GetNeighbors())
    return {1: "primary", 2: "secondary", 3: "tertiary"}.get(carbon_neighbors, "other")


def profile_smiles(smiles: str) -> dict:
    out = {"input_smiles": smiles}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        out.update(valid_rdkit=False, canonical_smiles="", fragment_count=np.nan,
                   nitrogen_count=np.nan, conventional_amine_count=np.nan,
                   invalid_n_categories="invalid_rdkit")
        return out

    nitrogens = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 7]
    invalid_by_atom = [classify_invalid_n(a) for a in nitrogens]
    invalid_categories = sorted(set().union(*invalid_by_atom)) if invalid_by_atom else []
    conventional_ns = [a for a, labels in zip(nitrogens, invalid_by_atom) if not labels]
    classes = [amine_class(a) for a in conventional_ns]
    elements = sorted({a.GetSymbol() for a in mol.GetAtoms()})
    atom_rings = [set(ring) for ring in Chem.GetSymmSSSR(mol)]
    spiro_pair_count = fused_pair_count = bridged_pair_count = 0
    shared_sizes = []
    for i in range(len(atom_rings)):
        for j in range(i + 1, len(atom_rings)):
            common = atom_rings[i] & atom_rings[j]
            shared_sizes.append(len(common))
            if len(common) == 1:
                spiro_pair_count += 1
            elif len(common) == 2:
                a, b = tuple(common)
                if mol.GetBondBetweenAtoms(a, b) is not None:
                    fused_pair_count += 1
                else:
                    bridged_pair_count += 1
            elif len(common) >= 3:
                bridged_pair_count += 1
    max_shared_ring_atoms = max(shared_sizes, default=0)
    has_spiro = spiro_pair_count > 0
    has_fused = fused_pair_count > 0
    has_bridged = bridged_pair_count > 0
    has_shared_ring_system = has_spiro or has_fused or has_bridged
    shared_ring_types = ";".join(
        name for name, present in (("spiro", has_spiro), ("fused", has_fused),
                                   ("bridged", has_bridged)) if present
    )

    out.update(
        valid_rdkit=True,
        canonical_smiles=Chem.MolToSmiles(mol, canonical=True),
        fragment_count=len(Chem.GetMolFrags(mol)),
        elements="".join(elements),
        nitrogen_count=len(nitrogens),
        conventional_amine_count=len(conventional_ns),
        primary_amine_count=classes.count("primary"),
        secondary_amine_count=classes.count("secondary"),
        tertiary_amine_count=classes.count("tertiary"),
        invalid_n_atom_count=sum(bool(x) for x in invalid_by_atom),
        invalid_n_categories=";".join(invalid_categories),
        all_n_conventional=bool(nitrogens) and not invalid_categories,
        molecular_weight=Descriptors.MolWt(mol),
        clogp=Crippen.MolLogP(mol),
        tpsa=rdMolDescriptors.CalcTPSA(mol),
        hbd=Lipinski.NumHDonors(mol),
        hba=Lipinski.NumHAcceptors(mol),
        rotatable_bonds=Lipinski.NumRotatableBonds(mol),
        ring_count=rdMolDescriptors.CalcNumRings(mol),
        has_shared_ring_system=has_shared_ring_system,
        max_shared_ring_atoms=max_shared_ring_atoms,
        shared_ring_types=shared_ring_types,
        has_spiro=has_spiro,
        has_fused=has_fused,
        has_bridged=has_bridged,
        spiro_pair_count=spiro_pair_count,
        fused_pair_count=fused_pair_count,
        bridged_pair_count=bridged_pair_count,
        spiro_atom_count=rdMolDescriptors.CalcNumSpiroAtoms(mol),
        bridgehead_atom_count=rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
        fraction_csp3=rdMolDescriptors.CalcFractionCSP3(mol),
    )
    for category in INVALID_N_CATEGORIES:
        out[f"has_{category}"] = category in invalid_categories
    return out


def apply_screen(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["screen_status"] = "retained"
    result["primary_exclusion_reason"] = ""

    # Sequential reason is exclusive and suitable for a screening funnel.
    rules = [
        ("invalid_rdkit", ~result["valid_rdkit"].fillna(False)),
        ("multiple_fragments", result["valid_rdkit"].fillna(False) & (result["fragment_count"] != 1)),
        ("no_nitrogen", result["valid_rdkit"].fillna(False) & (result["nitrogen_count"].fillna(0) == 0)),
        ("contains_nonconventional_n", result["valid_rdkit"].fillna(False)
         & (result["nitrogen_count"].fillna(0) > 0) & ~result["all_n_conventional"].fillna(False)),
        ("shared_ring_system", result["has_shared_ring_system"].fillna(False)),
        ("nitrogen_count_above_3", result["nitrogen_count"].fillna(0) > 3),
    ]
    active = pd.Series(True, index=result.index)
    for reason, failed in rules:
        hit = active & failed.fillna(False)
        result.loc[hit, "screen_status"] = "excluded"
        result.loc[hit, "primary_exclusion_reason"] = reason
        active &= ~hit
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(REPO / "data/generated_5000/generated_smiles_scores_30000_valid0_unique5000.csv"))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "outputs"))
    args = parser.parse_args()
    out_dir = output_path(__file__, args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(args.input)
    profiles = pd.DataFrame(profile_smiles(x) for x in source["smiles"].astype(str))
    full = apply_screen(pd.concat([source.reset_index(drop=True), profiles], axis=1))
    retained = full[full.screen_status == "retained"].copy()
    excluded = full[full.screen_status == "excluded"].copy()

    full.to_csv(out_dir / "all_molecules_with_descriptors_and_screening.csv", index=False, encoding="utf-8-sig")
    retained.to_csv(out_dir / "retained_candidates.csv", index=False, encoding="utf-8-sig")
    excluded.to_csv(out_dir / "excluded_molecules.csv", index=False, encoding="utf-8-sig")

    funnel_order = ["invalid_rdkit", "multiple_fragments", "no_nitrogen",
                    "contains_nonconventional_n", "shared_ring_system",
                    "nitrogen_count_above_3"]
    funnel = excluded.primary_exclusion_reason.value_counts().reindex(funnel_order, fill_value=0)
    pd.DataFrame({"exclusion_reason": funnel.index, "count": funnel.values}).to_csv(
        out_dir / "screening_funnel.csv", index=False, encoding="utf-8-sig")

    # These counts deliberately overlap: one molecule can contain several bad-N motifs.
    overlap = []
    for category in INVALID_N_CATEGORIES:
        col = f"has_{category}"
        overlap.append({"invalid_n_category": category, "molecule_count": int(full[col].fillna(False).sum())})
    pd.DataFrame(overlap).to_csv(out_dir / "invalid_n_category_overlap_counts.csv", index=False, encoding="utf-8-sig")

    # Ring subtype reporting follows the sequential funnel: only molecules
    # whose primary exclusion reason is shared_ring_system are counted here.
    ring_report_set = full[full["primary_exclusion_reason"] == "shared_ring_system"].copy()
    ring_subtypes = []
    for subtype in ("spiro", "fused", "bridged"):
        ring_subtypes.append({
            "shared_ring_subtype": subtype,
            "molecule_count": int(ring_report_set[f"has_{subtype}"].fillna(False).sum()),
            "ring_pair_count": int(ring_report_set[f"{subtype}_pair_count"].fillna(0).sum()),
        })
    pd.DataFrame(ring_subtypes).to_csv(
        out_dir / "shared_ring_subtype_overlap_counts.csv", index=False, encoding="utf-8-sig")

    # Exact, mutually exclusive subtype combinations for an UpSet-style plot.
    shared_only = ring_report_set.copy()
    shared_only["ring_subtype_combination"] = shared_only.apply(
        lambda row: ";".join(
            name for name in ("spiro", "fused", "bridged")
            if bool(row[f"has_{name}"])
        ), axis=1
    )
    combination_order = [
        "spiro", "fused", "bridged", "spiro;fused", "spiro;bridged",
        "fused;bridged", "spiro;fused;bridged",
    ]
    combination_counts = (shared_only["ring_subtype_combination"].value_counts()
                          .reindex(combination_order, fill_value=0))
    combination_table = pd.DataFrame({
        "combination": combination_counts.index,
        "molecule_count": combination_counts.values,
        "has_spiro": ["spiro" in x.split(";") for x in combination_counts.index],
        "has_fused": ["fused" in x.split(";") for x in combination_counts.index],
        "has_bridged": ["bridged" in x.split(";") for x in combination_counts.index],
    })
    combination_table.to_csv(
        out_dir / "shared_ring_subtype_intersections.csv", index=False, encoding="utf-8-sig")

    class_counts = {
        "primary": int((retained.primary_amine_count.fillna(0) > 0).sum()),
        "secondary": int((retained.secondary_amine_count.fillna(0) > 0).sum()),
        "tertiary": int((retained.tertiary_amine_count.fillna(0) > 0).sum()),
    }
    pd.DataFrame({"amine_class": class_counts.keys(), "molecule_count": class_counts.values()}).to_csv(
        out_dir / "amine_class_distribution.csv", index=False, encoding="utf-8-sig")

    numeric = ["molecular_weight", "clogp", "tpsa", "conventional_amine_count",
               "synthetic_accessibility_sa_score"]
    full[numeric].apply(pd.to_numeric, errors="coerce").describe(
        percentiles=[.05, .10, .25, .50, .75, .90, .95]
    ).T.to_csv(out_dir / "descriptor_distribution.csv", encoding="utf-8-sig")

    rules = [
        (1, "RDKit-valid structure", "Invalid structures are excluded"),
        (2, "Single fragment", "Dot-disconnected structures are excluded"),
        (3, "At least one nitrogen", "N-free molecules are excluded"),
        (4, "Every N is a conventional neutral sp3 amine", "Any nonconventional N excludes the whole molecule"),
        (5, "No shared-ring system", "Exclude rings sharing >=1 atom; retain independent rings"),
        (6, "Total nitrogen count <= 3", "Molecules with more than 3 N atoms are excluded"),
        (7, "SA/MW/cLogP/TPSA", "Reported only; not used for exclusion"),
    ]
    pd.DataFrame(rules, columns=["order", "criterion", "treatment"]).to_csv(
        out_dir / "screening_rules.csv", index=False, encoding="utf-8-sig")

    summary = {
        "input_count": int(len(full)), "retained_count": int(len(retained)),
        "excluded_count": int(len(excluded)),
        "sequential_exclusion_counts": {k: int(v) for k, v in funnel.items()},
        "invalid_n_overlap_counts": {x["invalid_n_category"]: x["molecule_count"] for x in overlap},
        "amine_class_molecule_counts_in_retained_set": class_counts,
        "shared_ring_subtype_overlap_counts": {
            x["shared_ring_subtype"]: {
                "molecule_count": x["molecule_count"], "ring_pair_count": x["ring_pair_count"]
            } for x in ring_subtypes
        },
        "shared_ring_exact_intersections": {
            str(k): int(v) for k, v in combination_counts.items()
        },
        "note": "SA score, MW, cLogP and TPSA are descriptive only and do not affect screening.",
    }
    (out_dir / "screening_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
