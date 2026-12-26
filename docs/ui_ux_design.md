# City Hotel Booking ML — UI/UX Design Specification

## 1. Design Philosophy & Visual Direction

1. **Intent:** An editorial revenue-and-risk ledger that balances dense model diagnostics with generous breathing room, giving hotel analysts quiet confidence in every forecast.
2. **Signature:** Warm alabaster paper (`#FAF8F5`) paired with deep slate ink (`#18222F`), terracotta-amber (`#C25E2E`) for active models and primary actions, pine-teal (`#1F6E6C`) for baseline improvements and consensus readouts, and tabular monospace numerals for every rate, probability, and rank.
3. **Constraint:** No dark-mode neon gradients, decorative glassmorphism, or duplicate feature engineering—every metric, schema rule, and prediction binds directly to `hotel_booking.serving.InferenceService` and tracked pipeline outputs.

### Stack Choice
**Streamlit (`streamlit>=1.66`) + Altair (`altair`, bundled with Streamlit)** is selected as the lightweight UI framework because the repository is Python-first, declares `streamlit` in `pyproject.toml`, already boots from `app.py`, and imports `hotel_booking.serving.InferenceService` directly in-process with zero separate backend server or build pipeline.

### Color & Typography Tokens

| Token | Value | Role |
|---|---|---|
| `bg_canvas` | `#FAF8F5` | Primary page canvas (warm paper) |
| `bg_surface` | `#F1ECE4` | Sidebar, grouped cards, metric tiles |
| `bg_card` | `#FFFFFF` | Elevated result & chart containers (`1px solid #DFD7CC`) |
| `ink_primary` | `#18222F` | Headings, body copy, table values |
| `ink_muted` | `#5B6573` | Captions, axis labels, field hints |
| `accent_terracotta` | `#C25E2E` | Primary CTA, selected model highlight, warning delta |
| `accent_teal` | `#1F6E6C` | Positive improvement delta, `LIVE ARTIFACT` badge, low-risk status |
| `status_demo` | `#B45309` | `DEMO SAMPLE DATA` badge & fallback alert border |
| `status_danger` | `#B42318` | Validation error, incompatible artifact, cancellation high-risk |
| `font_sans` | `"Inter", system-ui, -apple-system, sans-serif` | Navigation, section headers, form labels |
| `font_mono` | `"JetBrains Mono", "SFMono-Regular", monospace` | Metric cards, ADR/probability figures, ranks, JSON editor |

---

## 2. Information Architecture & Navigation

```
app.py (Persistent Shell)
├── Sidebar: Global Context & Controls
│   ├── Task Track Selector       (Regression · ADR | Classification · IsCanceled | Clustering · Segments)
│   ├── Active View Mode          (Rankings & Leaderboard | Reports & Diagnostics | Live Inference | Dataset Health & EDA)
│   ├── Inference Mode            (Single Model | Multi-Model Compare)
│   ├── Active Model Selector     (Single dropdown OR Multi-select synced to active task + rank/stage badges)
│   └── Environment & Artifacts   (Artifact dir override, Demo / Empty-Artifact preview toggle, artifact count)
│
├── Top Status Bar (Persistent across all views)
│   └── Active Task Badge · Active Mode · Selected Model(s) · Data Source Badge (LIVE ARTIFACT vs DEMO SAMPLE DATA)
│
└── Primary Workspace (1 of 4 views)
    ├── 1. Rankings & Leaderboard     (Leaderboard table, CV-vs-Holdout chart, delta vs baseline, ensemble breakdown)
    ├── 2. Reports & Diagnostics      (Split/leakage contract, residual/threshold/calibration/dominance plots, Markdown reports)
    ├── 3. Live Inference Intake      (Grouped dynamic form / presets / raw JSON + single & multi-model prediction panel)
    └── 4. Dataset Health & EDA       (H2 CSV schema validator, missingness/duplicate summary, EDA PNG gallery)
```

### Core User Journeys
1. **Compare & Select Champion Model:** User opens **Rankings & Leaderboard** → selects task track (`Regression`, `Classification`, or `Clustering`) → filters by stage (`ensemble`, `optimized`, `baseline`) → inspects CV vs. Holdout chart & Δ vs. Baseline → switches view to **Live Inference** with the chosen model(s) already active.
2. **Audit Diagnostics & Split Protocol:** User opens **Reports & Diagnostics** → confirms chronological split & duplicate-grouping contract → inspects residual slices by ADR band / room type (regression), threshold/calibration curves (classification), or segment profiles & feature dominance (clustering) → downloads raw CSV or Markdown report.
3. **Run On-Demand Live Prediction (Single or Multi-Model):** User switches to **Live Inference** → selects `Single Model` or `Multi-Model Compare` → clicks a preset (`Summer Leisure`, `Last-Minute Corporate`, `High-Risk Group`) or edits grouped fields (or pastes JSON) → reviews inline validation → inspects predicted ADR/cancellation probability, ensemble spread, consensus, and latency → optionally appends to `outputs/live_inference_log.jsonl`.

---

## 3. Wireframes & Layout Specifications

The wireframes below describe the initial design. The implemented workbench
uses a Georgia display heading, Streamlit’s Source Sans body text, and tabular
monospace metrics. `src/hotel_booking/ui/workbench.css` holds the responsive
styles. The rankings table places paired score bars next to exact values.
Narrow screens retain the numbers. The best baseline comparison, detailed
leaderboard and ensemble breakdown expand below the table. Filters update the
leader and the shortcuts to matching models. Colab runs stay separate.

Live Inference also accepts a UTF-8 booking CSV of up to 100 rows and 2 MB.
`ui/batch.py` validates the entire batch with the selected schema and reports
issues by booking number. After explicit submission, results belong to the
current file, model selection, source and threshold. Batch output stays in
the Streamlit session until downloaded or replaced. In the guided and JSON
views, edits hide the previous forecast and log action until the user scores
the revised input.

### 3.1 Global Controls (Sidebar + Top Status Bar)

```
+---------------------------+-------------------------------------------------------------------+
| SIDEBAR (280px)           | TOP STATUS RIBBON (full width, 1px hairline bottom)               |
| ------------------------- | [TASK: Regression (ADR)] [MODE: Live Inference · Compare (3)]     |
| Task Track:               | [SELECTED: #1 StackingRegressor, #4 RandomForest, #5 LinearSVR]   |
|  (•) Regression (ADR)     | [STATUS: LIVE ARTIFACT · 20 local models]                         |
|  ( ) Classification       +-------------------------------------------------------------------+
|  ( ) Clustering           |                                                                   |
|                           |                                                                   |
| View Mode:                |                    MAIN WORKSPACE (max-width 1400px)              |
|  [ Rankings           ]   |                                                                   |
|  [ Reports & Diag.    ]   |                                                                   |
|  [ Live Inference     ]   |                                                                   |
|  [ Dataset & EDA      ]   |                                                                   |
|                           |                                                                   |
| Inference Execution:      |                                                                   |
|  ( ) Single  (•) Compare  |                                                                   |
| Model Selector:           |                                                                   |
|  [x] #1 StackingRegressor |                                                                   |
|  [x] #5 LinearSVR         |                                                                   |
|                           |                                                                   |
| > Artifact & Demo Options |                                                                   |
+---------------------------+-------------------------------------------------------------------+
```

### 3.2 Rankings & Leaderboard View

```
+-----------------------------------------------------------------------------------------------+
| KPI STRIP (4 equal columns)                                                                   |
| [ Champion: StackingRegressor ] [ Primary CV: 16.6012 MAE ] [ Holdout: 20.6770 ] [ Δ: -0.5850 ]|
+-----------------------------------------------------------------------------------------------+
| FILTER BAR (3 columns)                                                                        |
| Source: [Tracked docs/reports v] | Stage: [ensemble, optimized, baseline] | Search: [       ] |
+----------------------------------------------+------------------------------------------------+
| LEFT PANEL (55%): CV vs Holdout Bar Chart    | RIGHT PANEL (45%): Delta vs Best Baseline      |
| Horizontal grouped/layered Altair bars       | Diverging horizontal bar chart                 |
| Highlight selected sidebar models in #C25E2E | Teal (#1F6E6C) improvement, Slate regression   |
+----------------------------------------------+------------------------------------------------+
| SORTABLE LEADERBOARD TABLE (full width)                                                       |
| Rank | Model | Stage | Family | CV Mean | CV Std | Holdout | Δ vs Baseline | Run ID           |
+-----------------------------------------------------------------------------------------------+
| ENSEMBLE & CONSENSUS BREAKDOWN (from docs/reports/ensemble_breakdown.csv)                     |
+-----------------------------------------------------------------------------------------------+
```

### 3.3 Reports & Diagnostics View

```
+-----------------------------------------------------------------------------------------------+
| SPLIT & LEAKAGE CONTRACT STRIP                                                                |
| Split: chronological_holdout | CV: forward_chaining_group_disjoint | Train/Holdout windows    |
+-----------------------------------------------------------------------------------------------+
| DIAGNOSTIC CHARTS (2 columns, task-adaptive)                                                  |
| - Regression:                                                                                 |
|   [Left] Residual Slices by ADR Band / Room / Segment / Month (MAE + signed Bias)             |
|   [Right] Permutation Feature Importance + CV Fold Stability                                  |
| - Classification:                                                                             |
|   [Left] Threshold Sweep Curve (F1 / Precision / Recall / Balanced Acc)                       |
|   [Right] Calibration Reliability Diagram (Mean Predicted vs Observed Rate) + Importance        |
| - Clustering:                                                                                 |
|   [Left] Segment Profiles (Cluster size, mean LeadTime, Requests, ADR/Cancel summary)         |
|   [Right] Feature Dominance (Mutual Info Share / Spread) + Stability Table                    |
+-----------------------------------------------------------------------------------------------+
| REPORT ARCHIVE & DOWNLOADS (Tabbed Markdown viewer + Download CSV / Download MD buttons)      |
| Tabs: [Summary Report] [Full Leaderboard] [Final Recommendation]                              |
+-----------------------------------------------------------------------------------------------+
```

### 3.4 Live Inference Intake View

```
+---------------------------------------------------+-------------------------------------------+
| LEFT COLUMN (55%): SCHEMA-DRIVEN INTAKE           | RIGHT COLUMN (45%): PREDICTION OUTPUT     |
| ------------------------------------------------- | ----------------------------------------- |
| Preset Bar:                                       | Model Badge:                              |
| [Summer Leisure] [Corporate] [High-Risk] [Reset]  | [LIVE ARTIFACT] #1 StackingRegressor      |
|                                                   | CV MAE: 16.6012 | Holdout: 20.6770        |
| Input Mode: (•) Guided Form  ( ) Raw JSON         |                                           |
|                                                   | --- Single Mode Result Card ---           |
| [v] Stay & Timing (7 fields, 2-col grid)          |   €142.24 ADR                             |
|     LeadTime [45]          ArrivalDateYear [2017] |   Ensemble spread: €126.00 – €142.90      |
|     ArrivalDateMonth [July] ...                   |   Latency: 48.2 ms                        |
|                                                   |                                           |
| [v] Guest Party (3 fields)                        | --- OR Multi-Model Compare Panel ---      |
| [v] Booking Channel & Origin (4 fields)           |   Altair bar chart across models          |
| [v] Rates & Requests (4 fields)                   |   Side-by-side comparison table           |
| [v] Guest History (3 fields)                      |   Consensus: mean €138.04 | spread €8.40  |
|                                                   |                                           |
| (If classification) Threshold Slider [0.05..0.95] | [x] Save to outputs/live_inference_log    |
| [ Run Inference ]                                 | [ Append Prediction to Log ]              |
+---------------------------------------------------+-------------------------------------------+
```

---

## 4. UX States & Data Contracts

### UX States
| State | Trigger | UI Behavior |
|---|---|---|
| **Empty (No Artifacts)** | `InferenceService.list_artifacts()` returns `[]` | Shows an informative callout with exact training commands (`python main.py run --task regression --quick`) and automatically enables the clearly-badged **`DEMO SAMPLE DATA`** fallback so Rankings, Reports, and Live Inference remain interactive. |
| **Demo Preview Mode** | User checks *"Preview demo data"* | Forces demo artifacts and `build_demo_reports_bundle()` with a persistent top warning banner (`DEMO SAMPLE DATA — predictions are heuristic examples, not trained models`). |
| **Loading / Model Thinking** | First `load_model()` or live inference execution | Displays the animated `thinking-orbs` 2D canvas status card (`src/hotel_booking/ui/thinking_orb.py` powered by `node_modules/thinking-orbs`): `connecting` while loading fitted pipelines & schemas, `solving` during single-model inference, and `weaving` during multi-model comparison (honors `prefers-reduced-motion`; caches loaded models via `@st.cache_resource` keyed by `(path, mtime_ns)`). |
| **Schema / Artifact Error** | `ModelLoadError` (e.g., cross-branch pickle mismatch) | Renders an inline error alert explaining why the model failed its dry-probe and pointing to the working models or re-train command; never crashes the app. |
| **Validation Error** | Invalid JSON, out-of-range number, or impossible date (e.g. Feb 30) | Lists exact per-field validation errors inline above the Predict button and disables prediction submission until resolved. |

### File & Data Contracts

| Layer | File / Symbol | Contract |
|---|---|---|
| **Core Service** | `src/hotel_booking/serving/service.py` (`InferenceService`) | Single entry point for discovery, caching, schema extraction, validation, prediction, comparison, and JSONL/CSV logging. |
| **Artifact Model** | `ModelArtifact` (`schemas.py`) | `model_id` (`<task>/<model_name>/<stage>`), `task`, `model_name`, `stage`, `path`, `rank`, `primary_metric_cv`, `primary_metric_holdout`, `decision_threshold`, `run_id`. |
| **Input Schema** | `InputSchema` & `FeatureSpec` (`schemas.py`) | Dynamically derived from `estimator.feature_names_in_`, `ColumnTransformer` (`SimpleImputer.statistics_`, `OneHotEncoder.categories_`), and `NativeCategoricalCaster.categories_`. |
| **Prediction Output** | `PredictionResult` (`schemas.py`) | `prediction`, `prediction_label`, `probability`, `probabilities`, `decision_threshold`, `uncertainty` (`min`, `max`, `std`, `p10`, `p90`, `n_members`), `latency_ms`, `metadata`. |
| **Model Artifacts** | `artifacts/<task>_<Model>_<suffix>.joblib`, `mlartifacts/*.joblib`, `experiments/<task>/artifacts/best_model.joblib` | Self-contained fitted scikit-learn `Pipeline` / ensemble objects. |
| **Tracked Reports** | `docs/reports/<task>_summary.csv`, `<task>_leaderboard.md`, `<task>_report.md`, `ensemble_breakdown.csv`, `final_recommendation.md` | Written by `hotel_booking.reporting.leaderboard` and read by `load_reports_bundle()`. |
| **Diagnostics** | `experiments/<task>/results/*.csv`, `colab_runs/run-v2-prod/reports/regression_holdout_diagnostics.csv`, `outputs/classification_thresholds.json`, `outputs/eda/*.png` | Optional diagnostic enrichments; gracefully omitted when absent. |
| **Thinking Indicator** | `src/hotel_booking/ui/thinking_orb.py` (`thinking-orbs` npm engine) | Self-contained 2D canvas orb card tinted in `#C25E2E` (`connecting`, `solving`, `weaving` states) with graceful fallback when `node_modules/` is absent. |
| **Inference Log** | `outputs/live_inference_log.jsonl` (or `.csv`) | Append-only record `{timestamp, model_id, task, prediction, prediction_label, probability, decision_threshold, latency_ms, is_demo, input}`. |
