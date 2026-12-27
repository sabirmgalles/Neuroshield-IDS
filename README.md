# NeuroShield IDS — Implémentation réelle

Code source correspondant au PFE *« Conception et Développement d'un Système
Intelligent de Détection d'Intrusions Basé sur le Deep Learning pour la
Détection des Cyberattaques en Temps Réel »*.

## ⚠️ À lire avant de commencer

Ce code a été écrit dans un environnement **sans accès Internet** et
**sans TensorFlow installé**. Concrètement :

| Élément | Statut |
|---|---|
| `demo_synthetic.py` (RandomForest + MLP, données synthétiques) | ✅ **Exécuté et validé ici** — résultats réels dans `model_comparison_demo.csv` et `confusion_matrix_demo.png` |
| `src/preprocessing.py` | ✅ Code fonctionnel, testable avec n'importe quel CSV numérique dès maintenant |
| `src/models.py`, `src/train.py`, `src/evaluate.py` (CNN/LSTM/Autoencoder/Transformer) | ⚠️ **Non exécutés ici** (TensorFlow indisponible dans ce sandbox) — à lancer dans votre environnement (Google Colab avec GPU, ou machine locale avec `pip install tensorflow`) |
| Datasets réels (CICIDS2017, CICIoT2023, UNSW-NB15) | ⚠️ À télécharger vous-même — voir liens plus bas |

Autrement dit : l'**architecture, la logique et le code sont réels et
complets** (pas un mockup), mais je n'ai pas pu les faire tourner sur les
vrais réseaux de neurones faute de TensorFlow et d'accès Internet dans cet
environnement. La démo synthétique prouve que le pipeline (prétraitement →
entraînement → évaluation → comparaison) fonctionne de bout en bout.

## Structure du projet

```
neuroshield/
├── demo_synthetic.py       # ✅ Démo exécutable maintenant (sans TF)
├── requirements.txt
├── src/
│   ├── preprocessing.py    # Nettoyage, encodage, normalisation, split
│   ├── models.py           # CNN / LSTM / Autoencoder / Transformer (Keras)
│   ├── train.py            # CLI d'entraînement
│   └── evaluate.py         # Comparaison des modèles (Accuracy/Precision/Recall/F1/ROC-AUC/FPR/FNR)
└── README.md
```

## Étape 1 — Tester dès maintenant (aucune installation lourde)

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
python demo_synthetic.py
```

Cela entraîne de vrais modèles (RandomForest, MLP) sur un trafic réseau
synthétique à 6 classes (Normal, DDoS, PortScan, Botnet, BruteForce,
WebAttack) et affiche des métriques réelles. Utile pour valider la
logique avant de passer aux vrais réseaux de neurones.

## Étape 2 — Récupérer un vrai dataset

- **CICIDS2017** : https://www.unb.ca/cic/datasets/ids-2017.html (aussi
  disponible sur Kaggle, format CSV pré-traité)
- **CICIoT2023** : https://www.unb.ca/cic/datasets/iotdataset-2023.html
- **UNSW-NB15** : https://research.unsw.edu.au/projects/unsw-nb15-dataset

Placez le(s) CSV dans un dossier `data/`.

## Étape 3 — Entraîner les vrais modèles Deep Learning

Recommandé : **Google Colab** (GPU gratuit, TensorFlow préinstallé) —
uploadez le dossier `src/` et votre CSV, puis :

```bash
pip install tensorflow
cd src

python train.py --data ../data/cicids2017.csv --model cnn --epochs 20
python train.py --data ../data/cicids2017.csv --model lstm --epochs 20
python train.py --data ../data/cicids2017.csv --model transformer --epochs 15
python train.py --data ../data/cicids2017.csv --model autoencoder --epochs 30 --binary

python evaluate.py --artifacts-dir artifacts
```

`evaluate.py` produit `artifacts/model_comparison.csv` avec Accuracy,
Precision, Recall, F1-Score, ROC-AUC, taux de faux positifs et taux de
faux négatifs pour chaque modèle — directement réutilisable dans le
chapitre "Résultats et comparaison" de votre mémoire.

## Étape 4 — Notes pour l'utilisation avec CICIDS2017

- Les noms de colonnes contiennent souvent des espaces parasites
  (` Label` au lieu de `Label`) — déjà géré par `load_dataset()`.
- Le fichier complet est volumineux ; commencez par un seul jour
  (ex. `Wednesday-workingHours.pcap_ISCX.csv`) pour itérer plus vite.
- `--binary` entraîne une détection normal/attaque à 2 classes (utile
  pour l'Autoencoder). Sans `--binary`, la classification est
  multi-classes (DDoS, PortScan, Botnet, BruteForce, WebAttack...).

## Prochaine étape suggérée

Une fois un modèle entraîné et évalué, je peux vous aider à :
- exposer le meilleur modèle via une API FastAPI (`/predict`),
- connecter cette API à l'interface `neuroshield-ids-dashboard.html`
  déjà créée, pour remplacer les données simulées par de vraies
  prédictions,
- rédiger la section "Résultats et comparaison" du mémoire à partir de
  `model_comparison.csv`.
