"""
train.py
--------
Script d'entraînement en ligne de commande pour les 4 architectures.

Exemples :
    python train.py --data data/cicids2017.csv --model cnn --epochs 20
    python train.py --data data/cicids2017.csv --model lstm --epochs 20
    python train.py --data data/cicids2017.csv --model transformer --epochs 15
    python train.py --data data/cicids2017.csv --model autoencoder --epochs 30 --binary

Nécessite TensorFlow (voir requirements.txt) et un dataset réel
(CICIDS2017 / CICIoT2023 / UNSW-NB15) téléchargé localement — voir README.md.
"""

import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf

from preprocessing import load_and_prepare
from models import (
    build_cnn, build_lstm, build_transformer, build_autoencoder,
    autoencoder_anomaly_threshold, autoencoder_predict_anomaly,
)


def reshape_for_sequence_models(X):
    """CNN/LSTM/Transformer attendent une entrée (batch, features, 1)."""
    return X.reshape((X.shape[0], X.shape[1], 1))


def main():
    parser = argparse.ArgumentParser(description="Entraînement d'un modèle IDS")
    parser.add_argument("--data", required=True, help="Chemin vers le CSV du dataset")
    parser.add_argument("--model", required=True, choices=["cnn", "lstm", "transformer", "autoencoder"])
    parser.add_argument("--label-col", default="Label")
    parser.add_argument("--binary", action="store_true", help="Classification binaire normal/attaque")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out-dir", default="artifacts")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("→ Chargement et prétraitement des données...")
    X_train, X_test, y_train, y_test, meta = load_and_prepare(
        args.data, label_col=args.label_col,
        multiclass=not args.binary,
        balance=(args.model != "autoencoder"),
    )
    print(f"  Features: {meta['n_features']}  |  Classes: {meta['n_classes']}")
    print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
    ]

    start = time.time()

    if args.model == "autoencoder":
        # Entraîné uniquement sur le trafic normal (label 0)
        X_normal = X_train[y_train == 0]
        model = build_autoencoder(meta["n_features"])
        history = model.fit(
            X_normal, X_normal, epochs=args.epochs, batch_size=args.batch_size,
            validation_split=0.1, callbacks=callbacks, verbose=2,
        )
        threshold = autoencoder_anomaly_threshold(model, X_normal[-2000:])
        y_pred, _ = autoencoder_predict_anomaly(model, X_test, threshold)
        y_true = (y_test != 0).astype(int)
        with open(os.path.join(args.out_dir, "autoencoder_threshold.json"), "w") as f:
            json.dump({"threshold": threshold}, f)
    else:
        builders = {"cnn": build_cnn, "lstm": build_lstm, "transformer": build_transformer}
        model = builders[args.model](meta["n_features"], meta["n_classes"])
        X_train_r = reshape_for_sequence_models(X_train)
        X_test_r = reshape_for_sequence_models(X_test)
        history = model.fit(
            X_train_r, y_train, epochs=args.epochs, batch_size=args.batch_size,
            validation_split=0.1, callbacks=callbacks, verbose=2,
        )
        y_pred = np.argmax(model.predict(X_test_r, verbose=0), axis=1)
        y_true = y_test

    elapsed = time.time() - start

    model_path = os.path.join(args.out_dir, f"{args.model}_model.keras")
    model.save(model_path)

    np.save(os.path.join(args.out_dir, f"{args.model}_y_true.npy"), y_true)
    np.save(os.path.join(args.out_dir, f"{args.model}_y_pred.npy"), y_pred)

    with open(os.path.join(args.out_dir, f"{args.model}_history.json"), "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f)

    print(f"\n✓ Modèle sauvegardé : {model_path}")
    print(f"✓ Temps d'entraînement : {elapsed:.1f}s")
    print("→ Lancez evaluate.py pour les métriques détaillées et la comparaison des modèles.")


if __name__ == "__main__":
    main()
