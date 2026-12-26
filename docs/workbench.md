## Streamlit workbench

[Open the hosted workbench](https://city-hotel-ml-workbench.vercel.app)
to explore tracked reports and aggregate dataset statistics. Hosted predictions
use labeled demo rules. Use synthetic bookings only. The hosted app excludes
the raw H2 data, trained models, filesystem inputs and local logging.

For trained inference, run the app locally from the repository root with the
Python environment active.

```bash
npm ci --ignore-scripts  # optional canvas engine, also used by the full test suite
streamlit run app.py --server.address 127.0.0.1
```

The Python-only app uses a fallback loading indicator. Keep the workbench local
and load only trusted model directories. The app reads local CSV files and
deserializes fitted pipelines.

- **Rankings & Leaderboard** shows filtered cross-validation and holdout scores.
  Choose **Predict with leader** or **Compare top 3** when matching models are
  available. Expand **Full Leaderboard** to sort runs and export the filtered CSV.
- **Reports & Diagnostics** shows split dates, grouping, task-specific plots and
  downloadable reports. Clustering currently supports analysis only.
- **Live Inference** estimates ADR or cancellation risk from a guided form, JSON
  or **Batch CSV**. Download the template for your selected models, replace the
  examples with up to 100 bookings (UTF-8 CSV, 2 MB maximum) and fix any row
  errors before scoring. The export has one result per booking and model, with
  booking numbers starting at 1. Only the single-booking log button writes
  inputs and predictions to `outputs/live_inference_log.jsonl`.
- **Dataset Health & EDA** profiles the local H2 file, including cancellations,
  duplicate rows and missing values, and displays saved EDA figures.

If no fitted models are available, Live Inference uses labeled demo predictions.
Tracked reports remain available independently. Use **Artifact & demo settings**
to preview sample reports or choose a different artifact folder.

### Deploy the hosted workbench

Run these commands from the repository root. The preparation step copies only
the UI, its Python dependencies from this repository, and aggregate reports
into the ignored deployment bundle. Vercel installs Streamlit and pandas
separately using `deploy/vercel/requirements.txt`.

```bash
python scripts/prepare_vercel.py
vercel deploy --cwd deploy/vercel
```

The ASGI entry point in `deploy/vercel/api/workbench.py` sets hosted mode.
Deploy only the prepared directory. A fresh checkout needs the preparation
step before deployment.

The Vercel project points at the repository root. The root `vercel.json`
skips automatic Git deployments on `main` and the two workbench PR branches.
A root build would serve the repository without the ASGI function. Publish
the prepared package explicitly with `vercel deploy --cwd deploy/vercel --prod`
when releasing the app.

Hosted uploads and downloads travel through the active Streamlit session.
The browser saves each export locally so another Vercel worker never has to
look up a temporary file. To check the hosted flow, start the staged app
with `uvicorn api.workbench:app` from `deploy/vercel` and test each task's
rankings and report downloads. In Live Inference, upload the matching CSV
template, score the three examples and download the results.
