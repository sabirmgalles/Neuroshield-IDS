"""
preprocessing.py
-----------------
Pipeline de prétraitement générique pour les datasets IDS
(CICIDS2017, CICIoT2023, UNSW-NB15). Réalise le nettoyage, l'encodage,
la normalisation, l'équilibrage des classes et la division train/test,
conformément à la section 6.3 du cahier des charges du PFE.

Utilisation typique :
    from preprocessing import load_and_prepare
    X_train, X_test, y_train, y_test, meta = load_and_prepare(
        "data/cicids2017.csv", label_col="Label", dataset_type="cicids2017"
    )
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


def load_dataset(path: str) -> pd.DataFrame:
    """Charge un CSV et nettoie les noms de colonnes (espaces parasites
    fréquents dans CICIDS2017)."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime doublons, valeurs infinies et lignes incomplètes."""
    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    return df


def binarize_labels(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Ajoute une colonne 'binary_label' : 0 = trafic normal (BENIGN /
    Normal), 1 = attaque. Utile pour un premier classifieur binaire."""
    benign_tokens = {"benign", "normal", "0"}
    df["binary_label"] = df[label_col].astype(str).str.strip().str.lower().apply(
        lambda v: 0 if v in benign_tokens else 1
    )
    return df


def encode_multiclass_labels(df: pd.DataFrame, label_col: str):
    """Encode les catégories d'attaques (DDoS, PortScan, Botnet, BruteForce,
    WebAttack, ...) en entiers pour la classification multi-classes."""
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str).str.strip())
    return y, le


def balance_classes(X: np.ndarray, y: np.ndarray, max_ratio: float = 3.0, seed: int = 42):
    """Rééquilibrage simple par sur-échantillonnage des classes minoritaires
    (sans dépendance externe type imbalanced-learn). Chaque classe est
    ramenée à au plus `max_ratio` x la taille de la classe minoritaire."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.min() * max_ratio)

    idx_list = []
    for c, n in zip(classes, counts):
        idx = np.where(y == c)[0]
        if n < target:
            extra = rng.choice(idx, size=target - n, replace=True)
            idx = np.concatenate([idx, extra])
        idx_list.append(idx)

    final_idx = np.concatenate(idx_list)
    rng.shuffle(final_idx)
    return X[final_idx], y[final_idx]


def load_and_prepare(
    path: str,
    label_col: str = "Label",
    dataset_type: str = "cicids2017",
    multiclass: bool = True,
    balance: bool = True,
    test_size: float = 0.2,
    seed: int = 42,
):
    """Pipeline complet : chargement -> nettoyage -> encodage -> mise à
    l'échelle -> équilibrage -> split train/test.

    Retourne X_train, X_test, y_train, y_test, meta
    où meta contient le scaler, le label encoder et les noms de features
    (nécessaires pour ré-appliquer le même prétraitement en production).
    """
    df = load_dataset(path)
    df = clean_data(df)

    if multiclass:
        y, label_encoder = encode_multiclass_labels(df, label_col)
        n_classes = len(label_encoder.classes_)
    else:
        df = binarize_labels(df, label_col)
        y = df["binary_label"].values
        label_encoder = None
        n_classes = 2

    feature_cols = [
        c for c in df.columns
        if c not in (label_col, "binary_label") and pd.api.types.is_numeric_dtype(df[c])
    ]
    X = df[feature_cols].values.astype(np.float32)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    if balance:
        X_train, y_train = balance_classes(X_train, y_train, seed=seed)

    meta = {
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_names": feature_cols,
        "n_classes": n_classes,
        "n_features": X.shape[1],
    }
    return X_train, X_test, y_train, y_test, meta


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prétraitement d'un dataset IDS")
    parser.add_argument("path", help="Chemin vers le fichier CSV (CICIDS2017 / UNSW-NB15 / CICIoT2023)")
    parser.add_argument("--label-col", default="Label")
    parser.add_argument("--dataset-type", default="cicids2017")
    parser.add_argument("--binary", action="store_true", help="Classification binaire (normal/attaque)")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test, meta = load_and_prepare(
        args.path, label_col=args.label_col, dataset_type=args.dataset_type,
        multiclass=not args.binary,
    )
    print(f"Features : {meta['n_features']} | Classes : {meta['n_classes']}")
    print(f"Train : {X_train.shape} | Test : {X_test.shape}")
