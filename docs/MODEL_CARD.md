# Fiche du modèle

## Usage prévu
Agrandissement pédagogique d'images naturelles au facteur x2 ou x4.

## Méthodes
- bicubique;
- réseau convolutionnel residual léger;
- GAN léger;
- diffusion légère avec 20 à 50 étapes.

## Limites
Les sorties peuvent inventer des textures ou des structures. Elles ne doivent pas être utilisées pour des décisions médicales, judiciaires, sécuritaires ou identitaires.

## Mesures
PSNR, SSIM, LPIPS, temps d'inférence, mémoire GPU et catalogue d'échecs.

## Jeu de données
DIV2K restreint à 300 images d'entraînement et 50 images de validation.
