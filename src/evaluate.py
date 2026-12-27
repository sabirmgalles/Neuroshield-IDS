"""
evaluate.py
-----------
Calcule et compare les métriques (section 10 du cahier des charges) pour
tous les modèles déjà entraînés dans le dossier artifacts/ :
Accuracy, Precision, Recall, F1-Score, ROC-AUC, taux de faux positifs,
taux de faux négatifs.

Utilisation :
    python evaluate.py --artifacts-dir artifacts
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)


def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    try:
        auc = roc_auc_score(y_true, y_pred, multi_class="ovr", average="weighted")
    except ValueError:
        auc = float("nan")

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
    else:
        fpr = fnr = float("nan")

    return {
        "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1,
        "ROC-AUC": auc, "Taux faux positifs": fpr, "Taux faux négatifs": fnr,
    }


def main():
    parser = argparse.ArgumentParser(description="Comparaison des modèles IDS")
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args()

    rows = []
    for pred_file in sorted(glob.glob(os.path.join(args.artifacts_dir, "*_y_pred.npy"))):
        model_name = os.path.basename(pred_file).replace("_y_pred.npy", "")
        true_file = os.path.join(args.artifacts_dir, f"{model_name}_y_true.npy")
        if not os.path.exists(true_file):
            continue
        y_true = np.load(true_file)
        y_pred = np.load(pred_file)
        metrics = compute_metrics(y_true, y_pred)
        metrics["Modèle"] = model_name.upper()
        rows.append(metrics)

    if not rows:
        print("Aucun modèle entraîné trouvé dans", args.artifacts_dir)
        print("Lancez d'abord train.py pour au moins un modèle.")
        return

    df = pd.DataFrame(rows).set_index("Modèle")
    df = df[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC",
              "Taux faux positifs", "Taux faux négatifs"]]

    print("\n=== Comparaison des modèles ===\n")
    print(df.round(4).to_string())

    out_csv = os.path.join(args.artifacts_dir, "model_comparison.csv")
    df.round(4).to_csv(out_csv)
    print(f"\n✓ Tableau comparatif sauvegardé : {out_csv}")


if __name__ == "__main__":
    main()
