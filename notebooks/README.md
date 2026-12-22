### `STATS19_MODEL_2026.ipynb` — Main Research Notebook

This is the main research notebook containing the end-to-end experimental workflow of the STATS19 study. It covers data loading, preprocessing, feature engineering, model development, temporal evaluation, calibration analysis, IBRS-related analysis, external validation, and the supplementary 2026 extension.

The notebook is organized into the following stages:

**1. Data Loading and Integration**
- Load the STATS19 collision, vehicle, and casualty datasets for 2021–2025, together with the provisional 2026 datasets.
- Check differences in dataset structures and align common columns where necessary.
- Integrate the three data tables using `collision_index` as the collision-level identifier.

**2. Data Preprocessing and Quality Checks**
- Define the binary target variable: KSI (Fatal or Serious) versus Slight.
- Restrict the supplementary 2026 dataset to 1 January–30 June 2026, excluding records dated after 30 June.
- Exclude records with unknown collision severity under the configured analysis setting.
- Convert invalid negative age values to missing values before aggregation.
- Validate collision identifiers, date and time fields, severity labels, speed-limit values, and the consistency of linked vehicle and casualty records.

**3. Feature Engineering**
- Aggregate vehicle-level information into collision-level features, including counts of bicycles, motorcycles, cars, buses, and heavy goods vehicles.
- Derive minimum and maximum driver ages.
- Aggregate casualty-level information, including pedestrian counts, the number of casualties under 16, and minimum and maximum casualty ages.
- Construct temporal features such as month and hour.
- Combine these derived variables with road, junction, environmental, and location-related attributes.
- Prepare three feature sets: `full`, `no_cas`, and `no_cas_xy`.

**4. Model Development and Temporal Evaluation**
- Develop HistGradientBoosting as the primary classification model.
- Compare its performance with Logistic Regression and LightGBM.
- Apply a rolling-origin evaluation design, training on earlier years and testing on subsequent years.
- Evaluate performance using multiple random seeds and classification metrics.

**5. Calibration and Probability Reliability**
- Examine calibration curves and Brier score decomposition.
- Evaluate reliability, resolution, and uncertainty.
- Conduct intercept adjustment and Platt scaling experiments to assess recalibration performance.

**6. IBRS and Reporting-Regime Analysis**
- Construct official police-force adoption groups using DfT reporting information.
- Examine differences in collision-severity reporting across adoption groups.
- Conduct clustered bootstrap, jackknife, event-study, and sensitivity analyses.
- Investigate changes in feature coding and their relationship with temporal model performance.

**7. Model Updating and Feature-Shift Analysis**
- Compare annual retraining, frozen models, and sliding-window training.
- Compare raw and adjusted KSI outcomes.
- Examine covariate shift, missing or special-coded values, and permutation-based feature importance.

**8. External Validation**
- Map comparable features between STATS19 and external datasets from Victoria, Australia, and New Zealand.
- Evaluate model transferability using the available common features.
- Examine performance before and after intercept adjustment.

**9. Supplementary 2026 Extension**
- Extend the temporal evaluation to provisional January–June 2026 data.
- Compare HistGradientBoosting, LightGBM, and Logistic Regression.
- Conduct supplementary calibration, recalibration, and frozen-versus-retraining experiments.
- Examine monthly data coverage and IBRS reporting patterns.

The 2026 analysis is supplementary and exploratory. It is kept separate from the main 2021–2025 research period.

**10. Results Export and Reproducibility**
- Export experimental metrics, calibration results, sensitivity analyses, and supporting tables.
- Generate figures and consolidated Excel result tables.
- Save checkpoints and package research outputs for further inspection and reporting.

**Research scope:** The notebook evaluates the reliability of models classifying the severity of already-recorded road collisions. It does not predict when road accidents will occur. All reporting-regime findings are observational and should not be interpreted as causal effects.
