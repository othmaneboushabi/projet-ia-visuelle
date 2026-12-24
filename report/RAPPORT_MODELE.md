# Rapport de projet - Super-resolution a faible coût

## 1. Problematique
Transformer une image basse resolution en image haute resolution tout en limitant les détails inventés.

## 2. Donnees
DIV2K réduit à 300 images d'entraînement et 50 images de validation. Patches 128x128 pour x2 ou 192x192 pour x4. Set5 et Set14 pour le test.

## 3. Méthodes
Rassembler la baseline bicubique, le réseau residual, le GAN léger et la diffusion légère.

## 4. Paramètres
Documenter les versions, la graine, les epochs, le batch size, le facteur d'échelle et le GPU.

## 5. Résultats
Insérer le tableau de `results/metrics_x2.csv`, les courbes d'entraînement et les exemples visuels.

## 6. Cas inventés
Présenter au moins 10 cas avec zoom sur les bords, les lettres, les visages ou les textures.

## 7. Discussion
Comparaisons PSNR/SSIM/LPIPS, vitesse, mémoire et risques.

## 8. Conclusion
Resumer la méthode la plus adaptée selon le compromis choisi.
