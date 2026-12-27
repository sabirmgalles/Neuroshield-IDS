"""
models.py
---------
Quatre architectures de Deep Learning pour la détection d'intrusions,
conformément à la section 7 du cahier des charges du PFE :

  - CNN 1D          : extraction automatique de caractéristiques locales
  - LSTM            : analyse temporelle / comportementale du trafic
  - Autoencoder     : détection d'anomalies / attaques inconnues
  - Transformer     : dépendances complexes entre caractéristiques

Chaque fonction build_* attend un vecteur de features tabulaires
(flow statistics façon CICIDS2017 / UNSW-NB15 / CICIoT2023) et retourne
un modèle tf.keras compilé, prêt à entraîner.

NB : nécessite TensorFlow >= 2.15 (voir requirements.txt). Ce module ne
s'exécute pas dans un environnement sans TensorFlow — utilisez
demo_synthetic.py pour une validation rapide du pipeline sans TF.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


# ---------------------------------------------------------------------------
# 1. CNN 1D — extraction automatique de caractéristiques + classification
# ---------------------------------------------------------------------------
def build_cnn(input_dim: int, n_classes: int, lr: float = 1e-3) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_dim, 1), name="flow_features")

    x = layers.Conv1D(64, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(256, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="IDS_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# 2. LSTM — analyse temporelle / comportementale du trafic
# ---------------------------------------------------------------------------
def build_lstm(input_dim: int, n_classes: int, lr: float = 1e-3) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_dim, 1), name="flow_sequence")

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="IDS_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# 3. Autoencoder — détection d'anomalies / attaques inconnues
#    Entraîné uniquement sur du trafic normal ; une erreur de
#    reconstruction élevée signale une anomalie potentielle.
# ---------------------------------------------------------------------------
def build_autoencoder(input_dim: int, lr: float = 1e-3) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_dim,), name="flow_features")

    # Encodeur
    x = layers.Dense(64, activation="relu")(inputs)
    x = layers.Dense(32, activation="relu")(x)
    bottleneck = layers.Dense(16, activation="relu", name="bottleneck")(x)

    # Décodeur
    x = layers.Dense(32, activation="relu")(bottleneck)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(input_dim, activation="linear")(x)

    model = models.Model(inputs, outputs, name="IDS_Autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
    return model


def autoencoder_anomaly_threshold(autoencoder, X_normal_val, percentile: float = 95.0):
    """Calcule le seuil d'erreur de reconstruction (percentile choisi sur
    un jeu de validation composé uniquement de trafic normal)."""
    import numpy as np
    recon = autoencoder.predict(X_normal_val, verbose=0)
    mse = ((X_normal_val - recon) ** 2).mean(axis=1)
    return float(np.percentile(mse, percentile))


def autoencoder_predict_anomaly(autoencoder, X, threshold: float):
    """Retourne 1 (anomalie/attaque) si l'erreur de reconstruction
    dépasse le seuil, 0 sinon."""
    import numpy as np
    recon = autoencoder.predict(X, verbose=0)
    mse = ((X - recon) ** 2).mean(axis=1)
    return (mse > threshold).astype(int), mse


# ---------------------------------------------------------------------------
# 4. Transformer — modélisation des dépendances complexes entre features
# ---------------------------------------------------------------------------
def _transformer_encoder_block(x, head_size, num_heads, ff_dim, dropout=0.2):
    attn_out = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(x, x)
    x = layers.Add()([x, attn_out])
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(x.shape[-1])(ff)
    x = layers.Add()([x, ff])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return x


def build_transformer(
    input_dim: int, n_classes: int, lr: float = 1e-3,
    head_size: int = 32, num_heads: int = 4, ff_dim: int = 128, num_blocks: int = 2,
) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_dim, 1), name="flow_features")

    # Projection dans un espace d'embedding
    x = layers.Dense(head_size * num_heads)(inputs)

    for _ in range(num_blocks):
        x = _transformer_encoder_block(x, head_size, num_heads, ff_dim)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="IDS_Transformer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


MODEL_REGISTRY = {
    "cnn": build_cnn,
    "lstm": build_lstm,
    "transformer": build_transformer,
    "autoencoder": build_autoencoder,  # signature différente (voir train.py)
}
