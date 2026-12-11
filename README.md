# DR-MolGAN

Core implementation for amine generation and property-based screening for CO2 capture: diversity-regularized MolGAN, independent random forests for absorption capacity (Qa) and cyclic capacity (Qc), a viscosity GBDT, and pretrained pKaSolver inference.


## Repository contents

| Path | Purpose |
|---|---|
| `main.py`, `solver.py`, `models.py`, `layers.py`, `utils.py`, `logger.py` | GAN training, generation, rewards and metrics |
| `data_processing/` | Original 114 amines, graph dataset preparation and SA fragment scores |
| `property_models/capacity/` | Qa/Qc RF models, descriptors and preprocessing |
| `property_models/viscosity/` | Viscosity GBDT, descriptors, site pKa and Pareto selection |
| `property_models/pka/` | pKa inference interfaces |
| `property_models/pkasolver/` | Third-party pKaSolver inference code and 25 pretrained models |
| `pretrained/` | Selected GAN, RF and GBDT weights and feature metadata |
| `structural_screening/`, `sustainability_screening/` | Structural rules and screening of supplied OPERA predictions |
| `data/generated_5000/` | Supplied generated molecule table |
