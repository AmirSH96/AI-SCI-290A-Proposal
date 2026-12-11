# Predicting Primary Scene Visual Imagery Strategy from Hippocampal Subfield Volumes and Cognitive Profiles

**290A Project Proposal (in preparation for 290B)**

## 1. Question

Can a participant's hippocampal subfield volumes, baseline cognitive and imagery profile, and task descriptors predict whether they rely on Scene Visual Imagery as their primary strategy across 38 memory and cognitive tasks better than a task-only empirical baseline, measured by ROC-AUC?

## 2. Motivation

According to Maguire's Scene Construction Theory, the hippocampus supports memory, navigation, and imagination by building spatially coherent mental scenes. In practice, healthy adults vary widely in how often they use scene visual imagery rather than verbal or non-scene strategies, ranging from 0% to 100% of tasks across individuals in this sample. Testing whether an unseen person's primary strategy can be predicted beforehand from manual hippocampal subfield volumes and baseline imagery and cognitive scores helps clarify how brain structure and cognitive style shape how people solve mental tasks. Cognitive neuroscientists can use this result to separate task demands from individual strategy choice in hippocampal studies, and clinical neuropsychologists can use it when interpreting memory assessments across imagery extremes such as aphantasia.

## 3. Data

- **Source and access:** Clark & Maguire (2023), *Scientific Data* 10, 540, released publicly under a CC0 license on Dryad ([doi:10.5061/dryad.2v6wwpzt3](https://doi.org/10.5061/dryad.2v6wwpzt3)). Because the three required Excel spreadsheets and Dryad README total only `1.42 MB`, they are committed directly under `data/` so the notebook runs immediately without downloads or credentials.
- **Size and time span:** Cross-sectional UCL study of healthy adults (ages 20–41, mean 29) who completed three behavioral visits and 3T MRI scans (study papers published 2019–2023; full Dryad release September 2023). Restricting to the **201 participants** with manual hippocampal subfield MRI segmentations (16 of 217 had low-quality scans excluded) across **38 strategy-rated tasks** gives `7,638` participant-task rows and **`7,627` labeled samples** (`11` missing targets, `0.14%`).
- **Inputs (`117` pre-task features; `113` complete):** `34` hippocampal MRI measures (33 manual volumes across 6 subfields: DG/CA4, CA2/3, CA1, Subiculum, Pre/Parasubiculum, and Uncus, plus totals and scan quality; manual rater ID excluded), `4` demographic/scanner variables (age, sex, education, 3T scanner), `47` subscales from 9 imagery and memory questionnaires (MEQ, OSIVQ, PSIQ, SAM, SBSOD, SUIS, SMQ, One Sentence Questionnaire, Visualizer–Verbalizer), `30` general laboratory cognitive scores (FSIQ, Matrix Reasoning, Brixton, F-A-S, Digit/Symbol Span, Paper Folding, Scene Description, Boundary Extension), and `2` task descriptors (`task_name`, `task_domain`). Performance scores on the 38 target tasks (`Real-World Tests` and `Laboratory Memory Tests` sheets) and all non-target strategy columns are excluded to avoid leakage.
- **Target:** Binary `rank1_scene_imagery` (`1` if any `Scene Visual Imagery` strategy was ranked `#1` on that task; `0` otherwise).

## 4. The ML Task

One sample is one **`(participant, task)` pair** (`n = 7,627`). Inputs are the `113` complete pre-task features plus `1` lightly missing (`1.5%`) Boundary Extension column (dropping the `3` conditional confidence columns with `>30%` `"N/A"` missingness during modeling); the output is the probability `P(rank1_scene_imagery = 1)`. This is a **supervised binary classification** task with balanced classes (**4,544 positive [59.6%]**, **3,083 negative [40.4%]**).

## 5. Approach

- **Baseline:** A **task-only empirical baseline** that predicts each task's training-set Scene Visual Imagery rate using `task_name` alone. Since task rates span `8.5%` to `94.0%`, beating this baseline on unseen participants shows real person-level predictive signal beyond the task itself.
- **Models and feature ablation:** Inside leak-free `scikit-learn` pipelines (median imputation, scaling, and one-hot encoding fit only on training folds), I will compare: (1) L2 Logistic Regression (with and without task-by-trait interactions), (2) Random Forest, (3) `HistGradientBoosting`, and (4) a regularized MLP. I will also run a step-by-step ablation (`Task only` → `+Demographics` → `+Hippocampal Subfields` → `+Questionnaires` → `+General Cognition`) to measure how much each feature group adds.
- **Split and justification:** An **80/20 participant-grouped split** using `StratifiedGroupKFold` on `participant_id` (**161 train / 6,112 rows [59.6% pos]** vs. **40 untouched test / 1,515 rows [59.4% pos]**, `0` overlap), with 5-fold `StratifiedGroupKFold` CV inside training for tuning. Grouping by participant is required because each person appears 38 times with identical MRI and questionnaire values; a random row split would leak participant identity between train and test.
- **Metrics:** Primary metric is **ROC-AUC** (threshold-independent ranking across tasks with very different base rates), paired with fold-averaged **mean within-task ROC-AUC** (where the task-only baseline is `0.500`) and **Brier score** (calibration).

## 6. Initial Data Exploration

[`explore_data.ipynb`](explore_data.ipynb) loads the spreadsheets from `data/` and confirms: `7,638` raw rows → **`7,627` labeled samples × `117` features** (`201` participants × `38` tasks); `11` missing targets (`0.14%`); `0` missing across `113/117` features; `4` conditional Boundary Extension `"N/A"` columns (`1.5%`, `30.8%`, `56.7%`, `97.5%`); **`4,544` Yes (59.6%) vs. `3,083` No (40.4%)**; individual propensity `0.0%–100.0%` (`59.6% ± 20.4%`); per-task rates `8.5%–94.0%` (`22/38` tasks in `25%–75%`); and a Train-only 5-fold grouped CV task-only baseline of **`0.7795 ± 0.0048` pooled ROC-AUC**, **`0.5000` within-task ROC-AUC**, and **`0.1848` Brier score**.

<p align="center"><img src="figures/target_overview.png" width="580" alt="Overview of target class balance, participant propensity, and per-task rates across 38 tasks"></p>

## 7. Risks

- **Small MRI gain and overfitting (`N = 201`):** Hippocampal volumes may add little accuracy beyond self-report imagery questionnaires, and repeated rows per person can cause complex models to overfit. The feature-block ablation will measure MRI lift directly, and grouped CV, strong regularization, and shallow trees will limit overfitting.
- **Extreme tasks and fallback:** Tasks near `94%` or `8.5%` leave little room for within-task improvement. **Fallback:** narrow the dataset to the **22 intermediate tasks** (`25%–75%` rate, `~4,415` samples), or predict participant-level high-vs.-low scene imagery propensity (`N = 201`) with regularized linear and tree models.

## 8. Timeline (10 Weeks of 290B)

| Weeks | Milestone | Deliverable |
|---|---|---|
| **1–2** | Clean preprocessing pipeline, drop `>30%` sparse cols, freeze 161/40 split & baseline | Reproducible baseline CV benchmark |
| **3–4** | Train L2 Logistic Regression (+ interactions) & 5-stage feature-block ablation | Linear CV table & MRI vs. trait lift |
| **5–6** | Tune Random Forest, `HistGradientBoosting`, and MLP with grouped CV | Full model comparison table |
| **7–8** | Per-task error breakdown, feature importance, calibration, scanner/quality check | Diagnostic & interpretability plots |
| **9–10** | Final evaluation on untouched 40-participant test set, final report & slides | Final 290B repo & presentation |

---

**Run locally:** `conda env create -f environment.yml && conda activate hippocampus-strategy-290b && jupyter lab explore_data.ipynb` · **Ref:** Clark & Maguire (2023), *Sci. Data* 10, 540, https://doi.org/10.5061/dryad.2v6wwpzt3
