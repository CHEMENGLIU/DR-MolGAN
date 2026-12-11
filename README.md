# DR-MolGAN

Core implementation for amine generation and property-based screening for CO2 capture: diversity-regularized MolGAN, independent random forests for absorption capacity and cyclic capacity, a viscosity GBDT, and pretrained pKaSolver inference.


## Repository contents

| Path | Contents |
|---|---|
| Root Python scripts | DR-MolGAN training, generation, and evaluation |
| `data_processing/` | Training data and graph preparation |
| `property_models/` | Qa/Qc random forests, viscosity GBDT, pKaSolver inference, and Pareto selection |
| `pretrained/` | Trained model weights and feature metadata |
| `structural_screening/` | Structural filtering |
| `sustainability_screening/` | Screening using supplied OPERA predictions |
| `data/generated_5000/` | 5,000 generated molecular structures |
