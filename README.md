# DR-MolGAN

This repository provides the core code and pretrained models for generating and screening candidate amines for CO₂ capture. The workflow combines diversity-regularized MolGAN (DR-MolGAN) with structural and property-based screening. Independent random forest models predict absorption capacity and cyclic capacity for monoamine ranking, while pretrained pKaSolver inference and a gradient-boosted decision tree viscosity model support Pareto-based selection of polyamines with different basicity–viscosity trade-offs.


## Repository contents

| Path | Contents |
|---|---|
| Root Python scripts | DR-MolGAN training, generation, and evaluation |
| `data_processing/` | Training data and graph preparation |
| `property_models/` | Qa/Qc random forests, viscosity GBDT, pKaSolver inference, and Pareto selection |
| `pretrained/` | Trained model weights and feature metadata |
| `structural_screening/` | Structural filtering |
| `sustainability_screening/` | Screening using supplied OPERA predictions |
| `data/` | 5,000 generated molecular structures |
