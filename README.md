# Projet 3 - Super-resolution a faible cout

Ce depot realise une super-resolution **x2 et x4** pour les images naturelles. Il compare une methode bicubique, un reseau residual simple, un GAN leger et une diffusion légère.

## Objectifs
- creer des paires basse resolution / haute resolution;
- entrainer et comparer plusieurs methodes;
- mesurer PSNR, SSIM, LPIPS, vitesse et memoire;
- identifier les structures inventees par les modeles;
- fournir une petite application Streamlit.

## Structure
```text
notebooks/  01_experience_complete.ipynb
src/        chargement, modeles, entraînement, evaluation et diffuseur
configs/    configurations des experiences
data/       scripts de telechargement et fiches des donnees
demo/       application Streamlit
results/    sorties generees
report/     rapport et soutenance
docs/       modele, licences et ethique
```

## Installation locale
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Donnees
Le script utilise DIV2K depuis Hugging Face lorsque possible.
```bash
python data/download_div2k.py --train-count 300 --val-count 50
```
Le script place les dossiers dans `data/DIV2K/`; l'entraînement et l'évaluation utilisent ce chemin par défaut.

## Entraîner sur Google Colab (recommandé)
1. Ouvrir le [notebook dans Google Colab](https://colab.research.google.com/github/othmaneboushabi/projet-ia-visuelle/blob/main/notebooks/01_experience_complete.ipynb).
2. Activer un GPU T4 dans **Exécution > Modifier le type d'exécution**.
3. Entraîner x2 et x4 sur le GPU puis télécharger `residual_x2.pt` et `residual_x4.pt`.
4. Placer les deux fichiers dans `results/checkpoints/` de ce dépôt.
5. Lancer l'application ci-dessous et choisir x2 ou x4. Aucun entraînement local n'est nécessaire.

## Entraînement local (optionnel)
```bash
python src/train.py --method residual --scale 2 --epochs 30 --batch-size 8
python src/train.py --method gan --scale 2 --epochs 30 --batch-size 8
python src/train.py --method diffusion --scale 2 --epochs 20 --batch-size 4
```

## Evaluation
```bash
python src/evaluate.py --scale 2 --data-dir data/DIV2K --results-dir results
```

## Application
```bash
streamlit run demo/app.py
```

## Colab
Le notebook télécharge les modèles residual x2 et x4 et contient les étapes d'entraînement et d'évaluation. L'application Streamlit locale charge automatiquement le fichier correspondant au facteur choisi.
