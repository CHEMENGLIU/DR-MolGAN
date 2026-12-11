from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem import Draw
from rdkit.Chem import rdMolDescriptors

import gzip
import math
import numpy as np
import os
import pickle


REWARD_COMPONENT_WEIGHTS = {
    'synthetic_accessibility': 1,
}

class MolecularMetrics(object):
    _sa_fragment_scores = None

    @staticmethod
    def _sa_score_model_path():
        project_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(project_dir, 'data_processing', 'SA_score.pkl.gz'),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return candidates[0]

    @staticmethod
    def _load_sa_fragment_scores():
        if MolecularMetrics._sa_fragment_scores is not None:
            return MolecularMetrics._sa_fragment_scores

        model_path = MolecularMetrics._sa_score_model_path()
        if not os.path.exists(model_path):
            raise FileNotFoundError('SA score model file not found: {}'.format(model_path))

        with gzip.open(model_path, 'rb') as handle:
            fragment_rows = pickle.load(handle)

        fragment_scores = {}
        for row in fragment_rows:
            score = float(row[0])
            for fragment_id in row[1:]:
                fragment_scores[int(fragment_id)] = score

        MolecularMetrics._sa_fragment_scores = fragment_scores
        return fragment_scores

    @staticmethod
    def sanitized_mol(mol):
        if mol is None:
            return None

        try:
            mol = Chem.Mol(mol)
            Chem.SanitizeMol(mol)
            smiles = Chem.MolToSmiles(mol)
        except Exception:
            return None

        if smiles == '' or '*' in smiles or '.' in smiles:
            return None

        return mol

    @staticmethod
    def valid_lambda(mol):        
        return MolecularMetrics.sanitized_mol(mol) is not None

    @staticmethod
    def valid_scores(mols):
        return np.array(list(map(MolecularMetrics.valid_lambda, mols)), dtype=np.float32)

    @staticmethod
    def valid_total_score(mols):
        return MolecularMetrics.valid_scores(mols).mean()

    @staticmethod
    def synthetic_accessibility_score(mol):
        """Return RDKit-style SA score in [1, 10]; lower values are easier to synthesize."""
        mol = MolecularMetrics.sanitized_mol(mol)
        if mol is None:
            return 10.0

        fragment_scores = MolecularMetrics._load_sa_fragment_scores()
        fingerprint = rdMolDescriptors.GetMorganFingerprint(mol, 2)
        fragment_counts = fingerprint.GetNonzeroElements()

        score1 = 0.0
        nf = 0
        for fragment_id, count in fragment_counts.items():
            nf += count
            score1 += fragment_scores.get(int(fragment_id), -4.0) * count
        score1 /= float(max(nf, 1))

        n_atoms = mol.GetNumAtoms()
        n_chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        n_bridgeheads = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        n_macrocycles = sum(1 for ring in mol.GetRingInfo().AtomRings() if len(ring) > 8)

        size_penalty = n_atoms ** 1.005 - n_atoms
        stereo_penalty = math.log10(n_chiral_centers + 1)
        spiro_penalty = math.log10(n_spiro + 1)
        bridge_penalty = math.log10(n_bridgeheads + 1)
        macrocycle_penalty = math.log10(2) if n_macrocycles > 0 else 0.0
        score2 = -size_penalty - stereo_penalty - spiro_penalty - bridge_penalty - macrocycle_penalty

        score3 = 0.0
        if n_atoms > len(fragment_counts) and len(fragment_counts) > 0:
            score3 = math.log(float(n_atoms) / len(fragment_counts)) * 0.5

        sascore = score1 + score2 + score3
        min_score = -4.0
        max_score = 2.5
        sascore = 11.0 - (sascore - min_score + 1.0) / (max_score - min_score) * 9.0

        if sascore > 8.0:
            sascore = 8.0 + math.log(sascore + 1.0 - 9.0)
        if sascore > 10.0:
            sascore = 10.0
        elif sascore < 1.0:
            sascore = 1.0
        return float(sascore)

    @staticmethod
    def synthetic_accessibility_scores(mols):
        return np.array(
            list(map(MolecularMetrics.synthetic_accessibility_score, mols)),
            dtype=np.float32,
        )

    @staticmethod
    def synthetic_accessibility_total_score(mols):
        scores = MolecularMetrics.synthetic_accessibility_scores(mols)
        return float(scores.mean()) if len(scores) > 0 else 0.0

    @staticmethod
    def synthetic_feasibility_score(mol):
        """Return a reward in [0, 1] where easier synthesis receives a higher score."""
        sa_score = MolecularMetrics.synthetic_accessibility_score(mol)
        return float(np.clip((10.0 - sa_score) / 9.0, 0.0, 1.0))

    @staticmethod
    def synthetic_feasibility_scores(mols):
        return np.array(
            list(map(MolecularMetrics.synthetic_feasibility_score, mols)),
            dtype=np.float32,
        )

    @staticmethod
    def synthetic_feasibility_total_score(mols):
        scores = MolecularMetrics.synthetic_feasibility_scores(mols)
        return float(scores.mean()) if len(scores) > 0 else 0.0

    @staticmethod
    def component_scores(mols):
        """Return each independent reward component as an array in [0, 1]."""
        return {
            'synthetic_accessibility': MolecularMetrics.synthetic_feasibility_scores(mols),
        }

    @staticmethod
    def reward_scores(mols, metrics=None, weights=None):
        """Combine modular rewards using hard validity plus selected soft rewards."""
        components = MolecularMetrics.component_scores(mols)
        weights = dict(REWARD_COMPONENT_WEIGHTS if weights is None else weights)
        metrics = list(weights.keys()) if metrics is None else list(metrics)
        selected_metrics = [m for m in metrics if m in weights]

        if not selected_metrics:
            return MolecularMetrics.valid_scores(mols).reshape(-1, 1)

        weight_total = float(sum(weights[m] for m in selected_metrics))
        valid = MolecularMetrics.valid_scores(mols)
        weighted = np.zeros_like(valid, dtype=np.float32)
        for metric in selected_metrics:
            weighted += float(weights[metric]) * components[metric]

        weighted /= max(weight_total, 1e-8)
        reward = valid * np.clip(weighted, 0.0, 1.0)
        return reward.astype(np.float32).reshape(-1, 1)

    @staticmethod
    def quality_scores(mols):
        return MolecularMetrics.reward_scores(mols).reshape(-1)

    @staticmethod
    def quality_score(mol):
        return float(MolecularMetrics.quality_scores([mol])[0])

    @staticmethod
    def ring_sizes(mol):
        mol = MolecularMetrics.sanitized_mol(mol)
        if mol is None:
            return []
        return sorted(len(ring) for ring in mol.GetRingInfo().AtomRings())

    @staticmethod
    def rank_smiles_by_quality(smiles_list):
        ranked = []
        for index, smiles in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smiles)
            ranked.append((
                smiles,
                MolecularMetrics.quality_score(mol),
                MolecularMetrics.synthetic_feasibility_score(mol),
                MolecularMetrics.synthetic_accessibility_score(mol),
                index,
            ))
        return sorted(ranked, key=lambda item: (-item[1], item[3], item[4]))


def sanitize_single_mol(mol):
    """Return an RDKit-sanitized single-fragment molecule, or None if invalid."""
    if mol is None:
        return None
    
    try:
        mol = Chem.Mol(mol)
    except Exception:
        return None
    
    if mol.GetNumAtoms() == 0:
        return None
    
    try:
        Chem.SanitizeMol(mol)
        smiles = Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None
    
    if smiles == '' or '*' in smiles or '.' in smiles:
        return None
    return mol


def canonical_smiles_from_mol(mol):
    """Canonicalize a molecule after RDKit sanitization."""
    mol = sanitize_single_mol(mol)
    if mol is None:
        return None

    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def canonical_smiles_from_smiles(smiles):
    """Canonicalize a SMILES string with the same validity rules as generated molecules."""
    if smiles is None:
        return None

    try:
        mol = Chem.MolFromSmiles(str(smiles))
    except Exception:
        return None

    return canonical_smiles_from_mol(mol)


def valid_molecule_records(mols):
    """Return ordered (canonical_smiles, sanitized_mol) records for valid generated molecules."""
    records = []
    for mol in mols:
        sanitized = sanitize_single_mol(mol)
        if sanitized is None:
            continue

        smiles = canonical_smiles_from_mol(sanitized)
        if smiles is not None:
            records.append((smiles, sanitized))

    return records


def unique_molecule_records(records):
    """Deduplicate valid molecules by canonical SMILES while preserving first occurrence order."""
    unique = []
    seen = set()
    for smiles, mol in records:
        if smiles in seen:
            continue

        seen.add(smiles)
        unique.append((smiles, mol))

    return unique


def training_canonical_smiles(data):
    """Return canonical SMILES for the training split of a SparseMolecularDataset."""
    smiles = getattr(data, 'smiles', [])
    train_idx = getattr(data, 'train_idx', range(len(smiles)))
    train_smiles = set()

    for idx in train_idx:
        canonical = canonical_smiles_from_smiles(smiles[int(idx)])
        if canonical is not None:
            train_smiles.add(canonical)

    return train_smiles


def validity_score(mols):
    total_count = len(mols)
    valid_count = len(valid_molecule_records(mols))
    return float(valid_count) / float(total_count) if total_count > 0 else 0.0


def uniqueness_score(valid_smiles):
    valid_count = len(valid_smiles)
    unique_count = len(set(valid_smiles))
    return float(unique_count) / float(valid_count) if valid_count > 0 else 0.0


def novelty_score(unique_smiles, train_smiles):
    unique_count = len(unique_smiles)
    if unique_count == 0:
        return 0.0

    train_smiles = set(train_smiles)
    novel_count = sum(1 for smiles in unique_smiles if smiles not in train_smiles)
    return float(novel_count) / float(unique_count)


def morgan_fingerprints(mols, radius=2, n_bits=2048):
    fingerprints = []
    for mol in mols:
        if mol is None:
            continue

        try:
            fingerprints.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
        except Exception:
            continue

    return fingerprints


def average_pairwise_tanimoto(fingerprints):
    if len(fingerprints) < 2:
        return 0.0

    similarity_sum = 0.0
    pair_count = 0
    for index in range (1, len(fingerprints)):
        similarities = DataStructs.BulkTanimotoSimilarity(fingerprints[index], fingerprints[:index])
        similarity_sum += float(sum(similarities))
        pair_count += len(similarities)

    return similarity_sum / float(pair_count) if pair_count > 0 else 0.0


def diversity_score(mols, radius=2, n_bits=2048):
    fingerprints = morgan_fingerprints(mols, radius=radius, n_bits=n_bits)
    if len(fingerprints) < 2:
        return 0.0
    return 1.0 - average_pairwise_tanimoto(fingerprints)


def generation_metrics(mols, train_smiles, radius=2, n_bits=2048):
    """Compute strict connected validity and downstream generation metrics.

    Callers must preserve invalid/disconnected graphs as ``None`` rather than
    replacing them with their largest connected fragment.
    """
    total_count = len(mols)
    valid_records = valid_molecule_records(mols)
    unique_records = unique_molecule_records(valid_records)

    valid_smiles = [smiles for smiles, _ in valid_records]
    unique_smiles = [smiles for smiles, _ in unique_records]
    unique_mols = [mol for _, mol in unique_records]
    train_smiles = set(train_smiles)
    novel_count = sum(1 for smiles in unique_smiles if smiles not in train_smiles)
    pairwise_similarity = average_pairwise_tanimoto(
        morgan_fingerprints(unique_mols, radius=radius, n_bits=n_bits)
    )
    sa_scores = MolecularMetrics.synthetic_accessibility_scores(unique_mols)
    average_sa_score = float(sa_scores.mean()) if len(sa_scores) > 0 else 0.0
    min_sa_score = float(sa_scores.min()) if len(sa_scores) > 0 else 0.0
    max_sa_score = float(sa_scores.max()) if len(sa_scores) > 0 else 0.0

    return {
        'sampled_count': total_count,
        'valid_count': len(valid_records),
        'unique_count': len(unique_records),
        'novel_count': novel_count,
        'train_count': len(train_smiles),
        'strict_connected_validity': (
            float(len(valid_records)) / float(total_count) if total_count > 0 else 0.0
        ),
        'uniqueness': uniqueness_score(valid_smiles),
        'novelty': novelty_score(unique_smiles, train_smiles),
        'diversity': 1.0 - pairwise_similarity if len(unique_mols) >= 2 else 0.0,
        'average_pairwise_similarity': pairwise_similarity,
        'average_sa_score': average_sa_score,
        'min_sa_score': min_sa_score,
        'max_sa_score': max_sa_score,
    }


def mols2grid_image(mols, molsPerRow):
    mols = [mol if mol is not None else Chem.RWMol() for mol in mols]
    for mol in mols:
        AllChem.Compute2DCoords(mol)
    return Draw.MolsToGridImage(mols, molsPerRow=molsPerRow, subImgSize=(150, 150))


def all_scores(mols, data, norm=False, reconstruction=False):
    return {}, {
        'strict connected validity': MolecularMetrics.valid_total_score(mols) * 100,
        'synthetic feasibility score': MolecularMetrics.synthetic_feasibility_total_score(mols) * 100,
        'synthetic accessibility score': MolecularMetrics.synthetic_accessibility_total_score(mols),
        'final reward score': MolecularMetrics.quality_scores(mols).mean() * 100,
    }
