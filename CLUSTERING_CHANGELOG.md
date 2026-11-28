# Clustering (Task C) – Change Log

**Project:** CSE382 End-to-End ML Project – City Hotel (H2) booking data
**Task owner:** Mohamed Atef – Task C (Clustering)
**Branch:** `Mohamed_Atef_PreProccessing` (GitHub spelling; local branch is `Mohamed_Atef_PreProcessing`)
**Tools:** VS Code, Python 3.11 (`torch_env`), pandas, NumPy, scikit-learn, PyYAML, matplotlib, Git/GitHub
**AI tools used:** Claude (guidance and code drafts) – *edit this line to match your course policy*

**How to read this file:** every change has a number (C1, C2, ...), what changed, why, and the evidence (numbers).
`Status` = **Done** (confirmed by your outputs or screenshots) or **Apply** (file was sent to you, tick it once it is in your repo).

---

## 1. Files in the clustering work

| File | Folder | What it does | Status |
|---|---|---|---|
| `inspect_and_clean_h2.ipynb` | `notebooks/` | Cleans `H2.csv`, builds new features, saves the cleaned tables | Done |
| `clustering_experiments.yaml` | `config/datasets/` | Settings and experiment list (no code) | Done (new version, C20) |
| `Run experiments.ipynb` | `notebooks/` | Reads the YAML, runs K-Means per experiment, compares them | Done (new version, C21) |
| `eda_clustering.ipynb` | `notebooks/` | EDA graphs and cluster-quality graphs | Done (C22; fixed in C27) |
| `h2_clean_all_columns.csv` | `data/processed/` | Cleaned data with ALL columns (input of the experiments) | Done |
| `h2_clustering.csv` | `data/processed/` | Cleaned data with the clustering columns only | Done |
| `h2_after_drop.csv` | `data/` | Copy of the table after dropping columns | Done |
| `clustering_experiment_results.csv` | `outputs/` | Results table saved by the experiments notebook | Done (not committed) |
| `features.py` | `src/clustering/` | Chosen columns, reasons for the excluded ones, leakage check | Done (C28) |
| `preprocess.py` | `src/clustering/` | Log, scaling, one-hot, optional PCA in one pipeline | Done (C29) |
| `evaluate.py` | `src/clustering/` | Scores, noise handling, `pick_best` | Done (C30) |

Data flow:

```
H2.csv -> inspect_and_clean_h2.ipynb -> h2_clean_all_columns.csv
                                              |
clustering_experiments.yaml --> Run experiments.ipynb --> results table
```

---

## 2. Change log

### 2026-11-01 – Data cleaning

| # | Change | Why | Evidence |
|---|---|---|---|
| C1 | Loaded `data/H2.csv` with `skipinitialspace=True` | The raw file has spaces after commas | Shape `(79330, 31)` matches the PDF |
| C2 | Stripped spaces from every text column | Values like `"HB       "` would count as different categories | – |
| C3 | Replaced the text `"NULL"` with real missing values (`NaN`) | pandas cannot count or fill the word NULL | Missing (raw): `Children` 4, `Country` 24, `Agent` 8,131 (10.25%), `Company` 75,641 (95.35%) |
| C4 | Removed exact duplicate rows | Copies inflate dense areas and would leak across train/test | 25,902 duplicates (32.7%) -> `(53428, 31)` |
| C5 | Removed impossible bookings: 0 guests, 0 nights, or `ADR` > 1000 | Not real stays; one `ADR` of 5,400 distorts scaling | 386 rows removed -> **53,042 rows** |
| C6 | Filled the missing `Children` values with 0 | Only 4 rows; assume no children | 0 missing values left in `Children` |

**Important finding for the whole team (C4):** the duplicates are 65.8% canceled, while the unique rows are 30.0% canceled.
Removing them changes the class balance for the classification task (overall cancel rate in the raw data was 41.7%). Dedupe must happen **before** any train/test split.

### 2026-11-01 – New features

| # | Change | Why | Evidence |
|---|---|---|---|
| C7 | Built `ArrivalDate` from `ArrivalDateYear` + `ArrivalDateMonth` + `ArrivalDateDayOfMonth` (format `%Y %B %d`) | Stepping stone to get the weekday | Range 2015-07-01 -> 2017-08-31, no missing dates |
| C8 | Built `ArrivalWeekday` (Monday ... Sunday) from `ArrivalDate` | Weekday arrivals (business) differ from weekend arrivals (leisure) | – |
| C9 | Dropped `ArrivalDate` after C8 | A date only grows over time (2015 -> 2017), so clusters would split by *when* the booking happened, not by guest type. It also cannot be scaled | – |
| C10 | Built `WasWaitlisted` = 1 if `DaysInWaitingList` > 0, else 0 | Replaces the very skewed `DaysInWaitingList` (98.7% zeros) | 718 of 53,428 bookings (1.3%) waitlisted |
| C11 | Saved the table **with all columns** as `data/processed/h2_clean_all_columns.csv` before dropping columns | The experiments notebook needs to pick columns from the full set | Shape `(53042, 34)` |

### 2026-11-01 – Column decisions (analysis point: "at booking confirmation")

Clustering must not use outcomes or information known only later (PDF section 10).

| Columns | Decision | Reason | Evidence |
|---|---|---|---|
| `IsCanceled`, `ReservationStatus`, `ReservationStatusDate` | **Dropped** | They are the outcome itself (leakage) | `ReservationStatus` maps almost one-to-one to `IsCanceled` |
| `AssignedRoomType` | **Dropped** | Assigned at check-in; a canceled booking never gets a room | Raw data: canceled 5.8% when the assigned room differs from the reserved one, 45.3% otherwise |
| `BookingChanges` | **Dropped** | Grows over the booking lifecycle (changes before check-in or cancellation) | Raw data: canceled 16.4% with changes vs 45.5% without |
| `Agent`, `Company`, `Country` | **Dropped** | IDs or too sparse; distances between IDs are meaningless | 223 agent IDs; `Company` 95% missing; 166 countries, 123 of them with fewer than 50 rows |
| `ArrivalDateYear`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth` | **Dropped** | Redundant: `ArrivalDateMonth` and `ArrivalWeekday` are enough | – |
| `DaysInWaitingList` | **Dropped**, replaced by `WasWaitlisted` | Almost always 0 and has extreme values (max 391 days) | 1.3% non-zero |
| `DepositType` | **Dropped** (borderline) | Known at booking, but it almost reveals the outcome | `Non Refund` canceled 97.2% (845 bookings) vs `No Deposit` 28.9% |
| `RequiredCarParkingSpaces` | **Dropped** (borderline) | Seems recorded only for guests who arrive; almost always 0 | 96.5% zeros; none of the 1,896 bookings with parking were canceled |
| `TotalOfSpecialRequests` | **Kept** (borderline) | Can be added after booking, but it describes guest behavior | Tested with and without it (C23) |

**Kept for clustering (18 base columns):** `LeadTime`, `ArrivalDateMonth`, `ArrivalWeekday`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `Meal`, `MarketSegment`, `DistributionChannel`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `ReservedRoomType`, `CustomerType`, `ADR`, `TotalOfSpecialRequests`.
(The first version also had `WasWaitlisted`, giving 19 columns.)

### 2026-11-01 – Preprocessing and experiments setup

| # | Change | Why |
|---|---|---|
| C12 | Numbers scaled with `StandardScaler` | K-Means uses distances; without scaling `ADR` (hundreds) would dominate `Adults` (1-2) |
| C13 | Text columns turned into 0/1 columns with `OneHotEncoder(sparse_output=False)` | Text has no distance; one-hot gives about 58 numeric features |
| C14 | Both steps put in one `ColumnTransformer` | Same preprocessing for every experiment |
| C15 | Created `config/datasets/clustering_experiments.yaml` (seed 42, k = 4, base columns, experiments) | Test ideas by editing a config file instead of the code (instructor's suggestion) |
| C16 | Created `Run experiments.ipynb` (reads the YAML, runs K-Means, prints Silhouette, Davies-Bouldin and the smallest cluster size) | Fair, repeatable comparison |
| C17 | Notebook moves to the main folder if it runs inside `notebooks/` | Fixes the "wrong folder" problem (files were saved in `notebooks/data/processed`) |

**First results (K-Means, k = 4, original `LeadTime`, no log):**

| Experiment | Columns | Silhouette | Davies-Bouldin | Smallest cluster |
|---|---|---|---|---|
| baseline (with `WasWaitlisted`) | 19 | 0.129 | 1.935 | 710 |
| without_waiting_info | 18 | 0.093 | 2.302 | 1,548 |
| with_waiting_days | 19 | 0.094 | 2.254 | 1,547 |
| with_deposit_and_parking | 21 | 0.110 | 2.123 | 1,549 |

The best score came from a tiny 710-booking cluster (the waitlisted bookings), so it is **not** a better segmentation.

### 2026-11-02 – Git

| # | Change | Detail |
|---|---|---|
| C18 | Turned off VS Code's `git.addAICoAuthor` setting | Stops the automatic `Co-authored-by: Copilot` line in commits |
| C19 | Committed `clustering_experiments.yaml`, `inspect_and_clean_h2.ipynb`, `Run experiments.ipynb` | Commit `9301451`: "Add clustering data cleaning and experiments config" (author `mohamedatefx`, no co-author line) |
| – | First push was rejected | The remote branch had 5 newer teammate commits (preprocessing pipeline, leakage-aware column lists, tests) |
| – | Merged them with `git pull origin Mohamed_Atef_PreProccessing --no-rebase --no-edit` | Merge commit `ff5f240`, no conflicts. It brought in `src/features`, `src/preprocessing`, `src/data/split.py`, `tests/`, `config.yaml`, `requirements.txt` changes |
| – | Pushed with `git push origin Mohamed_Atef_PreProcessing:Mohamed_Atef_PreProccessing` | GitHub showed "Mohamed_Atef_PreProccessing had recent pushes". Local and remote names differ by one letter, so the push needs the `local:remote` form |

Not committed on purpose: the two deleted teammate notebooks (`01_data_understanding_cleaning...`, `02_eda_overview_fixed.ipynb`), the `preprocessor_*` files, generated CSVs.

### 2026-11-04 – Improvements (applied on 2026-11-15)

| # | Change | Why |
|---|---|---|
| C20 | **New YAML:** `WasWaitlisted` removed from the base columns; added `log_columns: [LeadTime]`; new experiments `with_waitlist_flag` and `without_special_requests`; old `without_waiting_info` became the new `baseline` | The flag creates a tiny cluster, so it should be an experiment, not the baseline |
| C21 | **New `Run experiments.ipynb`:** log transform from the YAML, cluster sizes and encoded-feature count in the table, score charts (Step 7), group profile for any experiment (Step 8), saves the profile CSV | More evidence for the report; same numbers as the EDA notebook |
| C22 | **New `eda_clustering.ipynb`:** 9 graphs (missing values, duplicates, skew, nights/guests, text columns, months, correlation, k = 2..8 quality, PCA map) | PDF asks for EDA plots, a PCA visualization and a sensible choice of k |
| C23 | Log transform applied to `LeadTime` **only** | `LeadTime` skew 1.57 -> -0.78. `ADR` is already balanced (skew 0.76); the log makes the 722 free bookings (`ADR` = 0) a far-away group (skew -5.02) |

**Results with the new setup (K-Means, k = 4, log on `LeadTime`):**

| Experiment | Columns | Silhouette | Davies-Bouldin | Cluster sizes |
|---|---|---|---|---|
| baseline | 18 | 0.105 | 2.122 | 29,565 / 17,198 / 4,731 / 1,548 |
| with_waitlist_flag | 19 | 0.118 | 1.928 | 31,023 / 19,760 / 1,549 / **710** |
| with_waiting_days | 19 | 0.098 | 2.203 | 25,751 / 21,017 / 4,728 / 1,546 |
| with_deposit_and_parking | 20 | 0.091 | 2.250 | 25,643 / 21,145 / 4,708 / 1,546 |
| without_special_requests | 17 | 0.120 | 2.026 | 30,587 / 16,207 / 4,699 / 1,549 |

Reading: adding the waitlist flag removes the families cluster and creates the 710 cluster; adding deposit and parking gives the worst scores (supports dropping them); removing special requests gives the best Silhouette, but 0.120 vs 0.105 is a small difference.

**Number of clusters (k = 2..8, baseline columns):**

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Silhouette | 0.558 | 0.109 | 0.105 | 0.103 | 0.100 | 0.096 | 0.104 |
| Davies-Bouldin | 1.186 | 2.333 | 2.122 | 1.953 | 1.954 | 1.939 | 1.753 |

k = 2 scores best only because it separates the repeat guests (about 3%) from everyone else. The elbow has no sharp bend. k = 4 is used as the baseline.

**The 4 groups at k = 4 (baseline):**

| Group | Bookings | Lead time | ADR | Nights | Guests | Notes |
|---|---|---|---|---|---|---|
| Early-booking leisure | 29,565 (55.7%) | 104 | 115 | 3.8 | 2.1 | no children, mostly online travel agencies |
| Short-notice short stays | 17,198 (32.4%) | 36 | 96 | 2.1 | 1.5 | fewest special requests (0.36) |
| Families | 4,731 (8.9%) | 89 | 156 | 3.4 | 3.3 | every booking has children, mostly July and August |
| Repeat guests (corporate) | 1,548 (2.9%) | 13 | 71 | 1.8 | 1.3 | 99% repeat guests, mostly Corporate |

Cluster numbers change between runs; the descriptions stay the same.

### 2026-11-15 – Yes/no columns, PCA option, EDA fix

| # | Change | Why | Evidence |
|---|---|---|---|
| C24 | Cleaning notebook: built `HasPreviousCancellation` and `HasPreviousBooking` (1 if the count is above 0) | `PreviousCancellations` and `PreviousBookingsNotCanceled` are 97% zeros with a few extreme values | All-columns table `(53042, 34)` -> `(53042, 36)` |
| C25 | YAML: new experiment `previous_as_flags` (adds the two flags, removes the two counts) | Check that the flags describe the data better | Silhouette 0.105 -> 0.112, Davies-Bouldin 2.122 -> 2.073, sizes [29594, 17232, 4732, 1484]; the other rows unchanged |
| C26 | Experiments notebook: PCA option (`pca_components` in the YAML); experiments `baseline_pca10` and `flags_pca10` | The PDF wants PCA with justified components | 0.157 / 1.644 and 0.163 / 1.614 with the same group sizes. Not comparable with the 58-feature scores |
| C27 | `eda_clustering.ipynb`: deleted `columns.remove("WasWaitlisted")` in Step 4 | The new YAML no longer has `WasWaitlisted` in `base_columns`, so the line crashed | `grep` finds no `columns.remove` in the notebook |

### 2026-11-28 – Clustering code in `src/clustering`

| # | Change | Why | Evidence |
|---|---|---|---|
| C28 | `features.py`: `EXCLUDED_COLUMNS` is now a dictionary of reasons; `check_columns()`; missing-value check; `.copy()` | The leakage audit can reuse the reasons; an excluded column cannot slip in | `check_columns` raises an error if `DepositType` is added |
| C29 | `preprocess.py`: log only on `LeadTime` and `TotalNights` (not `ADR`); `build_cluster_pipeline(pca_components=...)`; feature names | The log on `ADR` (skew 0.76 -> -5.02) created a 810-booking cluster, 89% free bookings; one pipeline object can be saved with joblib | `(53042, 14)` -> 48 features -> 9 components for 80% |
| C30 | `evaluate.py`: noise (-1) left out and reported; one cluster returns NaN; `pick_best` uses a 1% minimum share, at least 3 clusters, and combined ranks of Silhouette and Davies-Bouldin | The old 3% limit removed the repeat guests (2.9% of bookings) and picked k=2 | `pick_best`: k=2 (0.178 / 2.231) -> k=3 (0.146 / 2.084) |
| C31 | Checked the new files against the team's `load_clean` | The loader gives the same rows as our own notebook | 53,042 rows (25,902 duplicates, 1 ADR above 1000, 154 zero guests, 231 zero nights); 39 tests passed, 1 skipped |
| C32 | Committed `004ab04`, `193e59a`, `192b3d6` and pushed to `Mohamed_Atef_PreProccessing` | One commit per file | GitHub showed `ff5f240..192b3d6` |
| C33 | Committed `c56f32a` "Add clustering experiments, PCA option and EDA notebook" (YAML, 3 notebooks) | Keep the evidence in the repo | 4 files changed |
| C34 | Merged `origin/main` into the branch (Classification notebook, `src/data/audit.py`, `groups.py`, `preparation.py`, README, `config.yaml`, `main.py`) | Stay in sync with the team | No conflicts; 60 tests passed, 1 skipped. Merge commit: `5041e35` |
| C35 | `git push` failed: the local branch `Mohamed_Atef_PreProcessing` tracks `origin/Mohamed_Atef_PreProccessing` (different spelling) | Git's default only pushes to a branch with the same name | Use `git push origin HEAD:Mohamed_Atef_PreProccessing` |
| C36 | Pushed with the full command, then ran `git config push.default upstream` | Publish the work and let a plain `git push` work | `192b3d6..5041e35`; a later `git push` printed "Everything up-to-date" |
| C37 | Re-ran `load_cluster_data()` after the merge (no code change) | The merge changed `src/data/load.py` | Shape `(53042, 14)`, as expected |
| C38 | Checked the teammate branch `omar/clustering-core` (no code change) | Possible overlapping clustering work | 6 commits; it adds `features.py`, `preprocess.py`, `evaluate.py` in `src/clustering/` compared with `main` (122 lines). Pull request on hold until compared and agreed with Omar |

---

## 3. Corrections and reversed decisions

| What was said or done first | What is correct now | Why |
|---|---|---|
| `DaysInWaitingList` was described as "only known later" | It is known at booking confirmation; it is dropped because it is 98.7% zeros and has extreme values | The waiting time ends when the booking is confirmed |
| Log transform on both `LeadTime` and `ADR` | Log on `LeadTime` only | The log of `ADR` turns the 722 free bookings into outliers |
| `DepositType` cancel rate quoted as 99.8% | 97.2% after removing duplicates (845 bookings) | The first figure was from the data before dedupe |
| `WasWaitlisted` in the baseline | `WasWaitlisted` is its own experiment | It creates a 710-booking cluster that inflates the scores |
| First baseline Silhouette 0.129 | 0.105 with the new baseline | Different columns and a log on `LeadTime`; the 0.129 came from the tiny cluster |
| PCA with 10 components (a round number) | Keep at least 80% of the information: 12 components for the 58-column setup, **9 for the 48-column `src` setup** | 10 was a test value, not justified |
| Experiments `flags_pca12` and `flags_pca20` planned | Not needed | Numbers for the report now come from `src/clustering` |
| Log transform on all numeric columns in the first `src` draft | Log on `LeadTime` and `TotalNights` only | See C29 |

---

## 4. Not done yet

**Milestone 1 (due 5 Nov 2026)**
- [x] (Milestone 1 is past) Report section: analysis point, kept/dropped columns with reasons, duplicates decision, preliminary leakage audit, baseline result interpretation
- [ ] Member contributions and the plan for Milestone 2
- [ ] README: GitHub URL and the submitted commit SHA, environment setup and run commands
- [ ] `requirements.txt` contains `pyyaml`, `scikit-learn`, `matplotlib`
- [ ] Check that the cleaned row count matches the team's `h2.yaml` output (ours: 53,042)
- [ ] One ZIP of the repository, without trained model files

**Milestone 2 (due 11 Dec 2026)**
- [ ] Two or more extra algorithms (GMM, agglomerative, DBSCAN), each with a baseline and a tuned result, search space and optimization criterion
- [ ] Stronger justification of k (k up to 10, BIC for GMM, stability across seeds)
- [ ] Dendrogram on a documented sample
- [ ] PCA plot for each algorithm
- [ ] Group names and interpretation inside a notebook or the report
- [x] Column choice, preprocessing and scoring moved to `src/clustering/` (C28 to C30)
- [ ] Algorithms in `src/clustering/` and the command `python main.py cluster --algorithm kmeans`; save the fitted pipeline with `joblib`
- [ ] Full leakage audit for clustering
- [ ] Agree with Omar which `src/clustering/` version to keep, then open the pull request

---

## 5. How to reproduce

1. Put `H2.csv` in `data/`.
2. Run `notebooks/inspect_and_clean_h2.ipynb` (top to bottom). It creates `data/processed/h2_clean_all_columns.csv`.
3. Run `notebooks/Run experiments.ipynb` (top to bottom). It creates `outputs/clustering_experiment_results.csv`.
4. Run `notebooks/eda_clustering.ipynb` for the graphs.
5. Source code: `src/clustering/features.py`, `preprocess.py`, `evaluate.py` (data loaded with `src/data/load.py`). Check: `python -c "from src.clustering.features import load_cluster_data; print(load_cluster_data().shape)"` should print `(53042, 14)`.

Seed: 42 everywhere. Libraries: pandas, NumPy, scikit-learn, PyYAML, matplotlib.

---

## 6. Template for the next change

Copy this and fill it in every time you change something:

```
### YYYY-MM-DD – short title
| # | Change | Why | Evidence |
|---|---|---|---|
| C__ | what you changed (file + setting) | the reason | the numbers before and after |
```

Branch tip when this file was last updated: `5041e35`.
