# Data
Raw files are not stored here. Source: [DfT road safety data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data), Open Government Licence v3.0.

Download the collision, vehicle and casualty files for **the last 5 years (2021–2025, main analysis)** and **provisional 2026 (supplementary; only 1 January–30 June is used)**. The DfT files are updated over time, so a later download may give slightly different numbers. The 2026 file used in the paper was downloaded on 17 December 2026.

The notebook also has `RUN_EXTERNAL = True`, which needs Victoria (Australia) and New Zealand crash data in an `external/` subfolder. Set it to `False` to skip external validation. Sources are cited in the paper.

The demo uses small derived files in `demo/Required_Assets/`.
