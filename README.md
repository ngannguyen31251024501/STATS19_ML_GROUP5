# Evaluating the Reliability of Road Collision Severity Classification Under Temporal Shift and Reporting-Regime Change: A Study Using STATS19

## Overview
This study asks how reliable a severity classifier stays on later years, while police rules for recording injury severity are changing (injury-based reporting, IBRS). It classifies the severity of **collisions that have already been recorded**. It does not predict when or where a collision will happen.

## Research questions
- **RQ1.** How do discrimination and probability calibration change when a model trained on earlier years is applied to later years, and how much does updating matter?
- **RQ2a.** How do raw and DfT-adjusted KSI rates change around each force's official IBRS date (association only)?
- **RQ2b** (exploratory). Does AUC change differently in switching and other forces?
- **RQ3.** How do results differ between a full feature set and one without casualty-derived variables (descriptive)?

## Data and target
STATS19 road safety data, Department for Transport (Open Government Licence v3.0). Main analysis: **513,801 collisions, 44 police forces, 2021–2025**. Supplementary only: 49,589 provisional collisions, **January–June 2026**. Target: **KSI** (killed or seriously injured) vs **Slight**. See [data/README.md](data/README.md).

## Models and workflow
Logistic Regression, HistGradientBoosting (main) and LightGBM.

Data → Preprocessing → Model development → Rolling-origin experiments → Evaluation → Paper → Interactive demo

Metrics: ROC-AUC, PR-AUC, Brier score, Brier Skill Score, calibration-in-the-large (CITL), expected calibration error (ECE).

## Key findings (2021–2025)
- ROC-AUC of the main model declines from 0.7375 (test year 2023) to 0.7206 (2025).
- In 2025, a single-seed model frozen on 2021–2022 data under-predicts risk (CITL −0.048 vs −0.005 with annual retraining) and loses 0.010 in AUC.
- Raw KSI shares in forces adopting IBRS in 2024–2025 are 3.9 points higher than in control forces in the adoption year and 4.3 points a year later; DfT-adjusted estimates are about 1.1 points and not statistically significant. Permutation tests (p = 0.061 and 0.149) make this suggestive only.
- There is no reliable evidence that adopting forces lost more AUC than other forces over 2023–2025.

### Supplementary evaluation: provisional January–June 2026
Exploratory, not a full year, not part of the main results: AUC 0.718; the retrained model over-predicts (CITL +0.030); group contrasts are mixed.

## Limitations
The target is an administrative police label and only injury collisions are recorded. There are three temporal test years. The updating comparison uses one seed. Casualty and vehicle features are recorded after the collision. Results are observational, not causal. Provisional 2026 data may be revised. See the paper for the full list.

## Repository structure
```
data/        data sources and download instructions
notebooks/   research notebook (preprocessing to evaluation)
results/     result tables and paper figures
paper/       PDF, DOCX and LaTeX source
demo/        Gradio app and its data assets
```

## Installation
```bash
pip install -r requirements.txt
```
The saved notebook run used Python 3.13, scikit-learn 1.6.1, pandas 2.2.3 and numpy 2.4.6.

## Running the notebook
Open `notebooks/STATS19_MODEL_2026.ipynb` in Google Colab, place the data files in `MyDrive/stats19`, and run all cells. See [notebooks/README.md](notebooks/README.md).

## Running the demo
```bash
cd demo
pip install -r requirements.txt
python Gradio_Demo.py          # set SHARE=0 to disable the public link
```

## Authors
Bao Thien Nguyen, Ngan Thi Kim Nguyen, Truc Pham Kim Nguyen, Tu Thanh Diem Le, Anh Minh Ly. University of Economics Ho Chi Minh City (UEH), Vietnam.

## Citation
Nguyen, B. T., Nguyen, N. T. K., Nguyen, T. P. K., Le, T. T. D., Ly, A. M. *Evaluating the Reliability of Road Collision Severity Classification Under Temporal Shift and Reporting-Regime Change: A Study Using STATS19.* Manuscript: [paper/paper.pdf](paper/paper.pdf).
