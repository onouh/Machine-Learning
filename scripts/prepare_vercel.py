"""Stage only workbench code and aggregate reports for the hosted app."""

from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy/vercel"
BUNDLE = DEPLOY / "bundle"
SOURCES = (
    "app.py",
    "src/hotel_booking/__init__.py",
    "src/hotel_booking/data/__init__.py",
    "src/hotel_booking/data/load.py",
    "src/hotel_booking/data/profiling.py",
    "src/hotel_booking/data/validate.py",
    "src/hotel_booking/services/__init__.py",
    "src/hotel_booking/services/analysis.py",
    "src/hotel_booking/serving/__init__.py",
    "src/hotel_booking/serving/discovery.py",
    "src/hotel_booking/serving/loader.py",
    "src/hotel_booking/serving/schemas.py",
    "src/hotel_booking/serving/service.py",
    "src/hotel_booking/ui/*.py",
    "src/hotel_booking/ui/workbench.css",
    "src/hotel_booking/utils/__init__.py",
    "src/hotel_booking/utils/mlflow_utils.py",
    "src/hotel_booking/utils/paths.py",
    "docs/reports/*_summary.csv",
    "docs/reports/ensemble_breakdown.csv",
    "docs/reports/dataset_profile.json",
    "docs/reports/*.md",
    "experiments/*/results/cv_folds.csv",
    "experiments/*/results/permutation_importance.csv",
    "experiments/classification/results/threshold_analysis.csv",
    "experiments/classification/results/reliability_table.csv",
    "experiments/regression/results/residual_slices.csv",
    "experiments/clustering/results/cluster_profiles.csv",
    "experiments/clustering/results/feature_dominance.csv",
    "experiments/clustering/results/stability.csv",
)


def main() -> None:
    for pattern in SOURCES:
        for source in ROOT.glob(pattern):
            target = BUNDLE / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)

    config = DEPLOY / ".streamlit/config.toml"
    config.parent.mkdir(exist_ok=True)
    config.write_text(
        (ROOT / ".streamlit/config.toml").read_text()
        + '\n[server]\nheadless = true\nfileWatcherType = "none"\n'
        + "\n[browser]\ngatherUsageStats = false\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
