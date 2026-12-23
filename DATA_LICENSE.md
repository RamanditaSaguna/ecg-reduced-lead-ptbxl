# Data licence

This repository contains 20 PTB-XL recordings (100 Hz), used by the demo, in `demo/records/`. They are unchanged copies, checked
against the official SHA256 list. The other recordings are not included; the notebooks download them from PhysioNet.

- Dataset: PTB-XL, a large publicly available electrocardiography dataset, version 1.0.3
- Source: https://physionet.org/content/ptb-xl/1.0.3/ (DOI https://doi.org/10.13026/kfzx-aw45)
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

The files under `results/` are derived from PTB-XL: record identifiers (`ecg_id`), the pseudonymised `patient_id`
as published in PTB-XL, the five diagnostic superclass labels, and model outputs. They are shared under the same
attribution: please cite Wagner et al. (2020) and the PhysioNet record above (see README.md, "Sitasi data").
Changes made: labels were mapped to the five diagnostic superclasses; 411 records without a diagnostic statement
were left out; signals were scaled with one global mean and standard deviation from folds 1-8.
