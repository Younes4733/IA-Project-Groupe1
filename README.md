# IA-Project-Groupe1 : Comparaison VAE et GAN pour la génération de régimes critiques d'émissions CO et NOx sur turbine à gaz

## 📌 Description
Ce projet compare deux modèles génératifs (**VAE** et **GAN conditionnel avec pénalité de gradient / WGAN-GP**) pour générer des données synthétiques de régimes critiques d'émissions de monoxyde de carbone (CO) et d'oxydes d'azote (NOx) d'une turbine à gaz. L'objectif est de pallier le déséquilibre des classes en produisant des échantillons réalistes pour améliorer la détection des régimes critiques.

## 📊 Dataset
- **Source** : UCI Machine Learning Repository (id = 551) — *Gas Turbine CO and NOx Emission Data Set*
- **Variables utilisées** : `AT`, `AP`, `AH`, `AFDP`, `GTEP`, `TIT`, `TAT`, `TEY`, `CDP`, `CO`, `NOX`
- **Découpage temporel** :
  - **Entraînement** : années 2011 à 2013
  - **Validation** : année 2014
  - **Test** : année 2015
- **Définition d'un régime critique** : dépassement du quantile 95 % sur `CO` ou `NOX` (calculé sur le train).

## ⚙️ Prétraitement
- Transformation logarithmique `log1p` sur `CO` (distribution très asymétrique).
- Standardisation (`StandardScaler`) ajustée sur le train.
- Tirage équilibré pondéré pour donner plus de poids aux rares cas critiques.

## 🧠 Modèles implémentés
1. **VAE conditionnel** (Encodeur / Décodeur MLP)
   - Latent `Z = 8`
   - Conditionnement par le label critique `c`
   - Perte : erreur de reconstruction + `BETA * KL` (β = 0.1)
   - 4000 itérations, Adam lr = 1e-3
2. **GAN conditionnel (WGAN-GP)**
   - Générateur MLP + Critique MLP
   - Pénalité de gradient (λ = 10), 5 mises à jour du critique par itération
   - 4000 itérations, Adam lr = 2e-4, betas = (0.5, 0.9)

## 📈 Évaluation
- **Distance de Wasserstein** moyenne (train et test)
- **Écart de corrélation** entre variables
- **Diversité** (distance moyenne au plus proche voisin)
- **Couverture des cas réels**
- **Pourcentage hors plage physique**
- **Pourcentage de cas réellement critiques générés**
- **Temps d'entraînement**
- Visualisations : histogrammes comparatifs (`CO`, `NOX`, `TIT`, `TEY`) et ACP 2D
- **Test aval** : classification binaire des cas critiques (`MLPClassifier`) avec comparaison :
  - Réel seul
  - Sur-échantillonnage naïf
  - Réel + VAE
  - Réel + GAN
  - Métriques : PR-AUC, F1, Rappel, Précision

## 🛠️ Prérequis et installation
```bash
pip install numpy pandas matplotlib torch scikit-learn scipy ucimlrepo ipython
