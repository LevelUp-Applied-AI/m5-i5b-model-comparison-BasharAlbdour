import os
import pandas as pd
import wandb
from joblib import load
 
PROJECT_NAME = "petra-telecom-churn"
RESULTS_PATH = "results/comparison_table.csv"
BEST_MODEL_PATH = "results/best_model.joblib"
 
 
def log_all_models(results_df):
    """Log each model as a separate W&B run with all CV metrics."""
    print("\n--- Logging all models to Weights & Biases ---\n")

    project_url = None

    for _, row in results_df.iterrows():
        run = wandb.init(
            project=PROJECT_NAME,
            name=row["model"],
            tags=["module-5b", "churn", "cv-comparison"],
            config={
                "model_name":   row["model"],
                "n_splits":     5,
                "test_size":    0.2,
                "random_state": 42,
                "dataset":      "petra_telecom_churn",
                "n_features":   8,
                "pr_auc":       float(row["pr_auc_mean"]),
                "precision":    float(row["precision_mean"]),
                "recall":       float(row["recall_mean"]),
                "f1":           float(row["f1_mean"]),
            },
            reinit=True
        )

        wandb.log({
            "accuracy":       float(row["accuracy_mean"]),
            "precision":      float(row["precision_mean"]),
            "recall":         float(row["recall_mean"]),
            "f1":             float(row["f1_mean"]),
            "pr_auc":         float(row["pr_auc_mean"]),
            "accuracy_std":   float(row["accuracy_std"]),
            "precision_std":  float(row["precision_std"]),
            "recall_std":     float(row["recall_std"]),
            "f1_std":         float(row["f1_std"]),
            "pr_auc_std":     float(row["pr_auc_std"]),
        })

        print(f"  ✓ Logged: {row['model']:15s} | PR-AUC: {row['pr_auc_mean']:.4f} | "
              f"Recall: {row['recall_mean']:.4f} | Precision: {row['precision_mean']:.4f}")

        project_url = f"https://wandb.ai/{wandb.run.entity}/{PROJECT_NAME}"
        run.finish()

    return project_url
 
 
def log_best_model_artifact(results_df):
    """Upload best_model.joblib as a versioned W&B artifact."""
    best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    best_row  = results_df[results_df["model"] == best_name].iloc[0]
 
    print(f"\n--- Uploading best model artifact: {best_name} ---\n")
 
    run = wandb.init(
        project=PROJECT_NAME,
        name="best-model-artifact",
        tags=["artifact", "best-model"],
        config={
            "best_model":  best_name,
            "pr_auc":      best_row["pr_auc_mean"],
            "recall":      best_row["recall_mean"],
            "precision":   best_row["precision_mean"],
            "selection_metric": "pr_auc_mean",
        },
        reinit=True
    )
 
    artifact = wandb.Artifact(
        name="best_churn_model",
        type="model",
        description=(
            f"Best model: {best_name}, selected by PR-AUC={best_row['pr_auc_mean']:.4f}. "
            f"Trained on Petra Telecom churn dataset (~3600 samples, 8 features)."
        ),
        metadata={
            "model_name": best_name,
            "pr_auc":     best_row["pr_auc_mean"],
            "recall":     best_row["recall_mean"],
            "precision":  best_row["precision_mean"],
            "f1":         best_row["f1_mean"],
        }
    )
 
    artifact.add_file(BEST_MODEL_PATH)
    wandb.log_artifact(artifact)
 
    print(f"  ✓ Artifact uploaded: {best_name} (PR-AUC={best_row['pr_auc_mean']:.4f})")
 
    run.finish()
 
 
def log_pr_curves_plot():
    """Upload the PR curves and calibration plots as W&B media."""
    print("\n--- Uploading plots ---\n")
 
    run = wandb.init(
        project=PROJECT_NAME,
        name="plots",
        tags=["plots"],
        reinit=True
    )
 
    wandb.log({
        "pr_curves":   wandb.Image("results/pr_curves.png",
                                   caption="Precision-Recall Curves — Top 3 Models"),
        "calibration": wandb.Image("results/calibration.png",
                                   caption="Calibration Curves — Top 3 Models"),
    })
 
    print("  ✓ Uploaded: pr_curves.png")
    print("  ✓ Uploaded: calibration.png")
 
    run.finish()
 
 
def main():
    # Check results exist
    if not os.path.exists(RESULTS_PATH):
        print("ERROR: results/comparison_table.csv not found.")
        print("Run python model_comparison.py first.")
        return
 
    if not os.path.exists(BEST_MODEL_PATH):
        print("ERROR: results/best_model.joblib not found.")
        print("Run python model_comparison.py first.")
        return
 
    # Load results
    results_df = pd.read_csv(RESULTS_PATH)
    print(f"Loaded results for {len(results_df)} models from {RESULTS_PATH}")
 
    # Log all models
    project_url = log_all_models(results_df)
 
    # Upload best model artifact
    log_best_model_artifact(results_df)
 
    # Upload plots
    log_pr_curves_plot()
 
    # Print final link
    print("\n" + "="*60)
    print("All runs logged to Weights & Biases!")
    print(f"\n Dashboard link:\n   {project_url}")
    print("\nPaste this link in your PR description.")
    print("="*60)
 
 
if __name__ == "__main__":
    main()