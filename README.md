# Travaux pratiques — IA générative visuelle

Huit notebooks en français accompagnés de modules PyTorch réutilisables.

| Notebook | Sujet |
|---|---|
| [01](01_Probabilites.ipynb) | Probabilités, images gaussiennes et modèles autorégressifs |
| [02](02_AE_VAE_PixelCNN.ipynb) | AE, VAE, CVAE et PixelCNN |
| [03 GAN](TP3_GAN/03_GAN.ipynb) et [03 StyleGAN](TP3_GAN/03_StyleGAN.ipynb) | TP3, GAN, espace latent et StyleGAN |
| [04](04_DDPM.ipynb) | DDPM |
| [05](05_DDIM_Scores.ipynb) | DDIM, scores et SDE |
| [06](06_Comparaison_3D.ipynb) | Comparaison GAN et diffusion 3D |
| [07](07_Diffusion_Latente.ipynb) | Diffusion latente et texte-image |

## Environnement

Le fichier [environment.yml](environment.yml) décrit un environnement Conda Python 3.11. Depuis la racine du dépôt, lancer `conda env create -f environment.yml`, puis `conda activate tps-iavisuelle`.

## Installation

Python 3.10 ou supérieur est recommandé. Depuis la racine du dépôt, créer un environnement virtuel puis installer les dépendances avec `python -m pip install -r requirements.txt`. Lancer ensuite `jupyter lab` et ouvrir les notebooks dans l’ordre.

Pour CUDA, installer une version de PyTorch adaptée au matériel selon les instructions officielles de PyTorch. Le CPU et MPS sont également pris en charge. Les entraînements peuvent être longs. Les données sont téléchargées par les bibliothèques à la première exécution.

## État des résultats

Les huit notebooks ont été exécutés sur CPU. Les sorties et figures sont intégrées. Les entraînements utilisent un profil réduit de 2 000 exemples au maximum et deux époques au maximum pour la fonction `fit`. Certains entraînements spécialisés utilisent leurs propres budgets. Le notebook 01 utilise les chiffres 8×8 de scikit-learn redimensionnés pour les images gaussiennes, un jeu en niveaux de gris autorisé par l’énoncé. Les résultats sont indicatifs et ne constituent pas une comparaison à budget complet.

Pour reproduire le profil réduit, définir `TP_BUDGET=small` et `TRAIN_DC=1` dans l’environnement avant de lancer Jupyter. Pour le TP 3D, définir aussi `TRAIN_SECONDS=20` et `BATCH_3D=4`. Le script `download_chairs.py` récupère un sous-ensemble des maillages ModelNet10 pour ce profil. Les entraînements complets demandent davantage de temps.

## Exécutions particulières

- Le notebook 03 GAN peut entraîner et exporter un DCGAN et un LeNet avec `TRAIN_DC=1` dans l’environnement du noyau. Les poids préentraînés du cours ne sont pas fournis. Les exports compatibles sont lus depuis `weights/`.
- Le notebook 04 enregistre le U-Net utilisé par le notebook 05 dans `checkpoints/`.
- Le notebook 06 nécessite `torch-geometric` et ModelNet10. Les valeurs `VOXEL_RES=32`, `TRAIN_SECONDS=7200` et `BATCH_3D=8` permettent de viser le protocole de deux heures par modèle. La configuration par défaut utilise 16³ et 120 secondes. Les métriques sont calculées sur au plus 32 formes de test pour limiter le coût. Pour une étude complète, augmenter cet effectif et répéter les essais avec plusieurs graines et budgets.
- Le notebook 07 télécharge CLIP via Transformers. La partie Stable Diffusion préentraînée n’a pas été exécutée en raison du volume des poids. Définir `RUN_STABLE=1` dans l’environnement du noyau pour l’exécuter. Vérifier les conditions d’utilisation du modèle sur son hébergeur.

Les pertes GAN et les résultats de génération varient selon le matériel et la durée. Une étude complète demande des budgets plus longs, davantage d’échantillons et plusieurs graines.

## Données et attribution

Énoncés de Mohammed El Hassouni. Les PDF originaux et les jeux de données ne sont pas inclus. Respecter les conditions des jeux MNIST, Fashion-MNIST et ModelNet ainsi que celles des modèles téléchargés.
