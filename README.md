# Nommer un plat à partir de sa photo : fine-tuning de BLIP

À partir de la photo d'un plat, le modèle génère **son nom** (« spiced pumpkin chai scones », « grilled tomato salad with balsamic vinaigrette »). On part d'un modèle de légendes d'images pré-entraîné sur des photos généralistes, [BLIP-base](https://huggingface.co/Salesforce/blip-image-captioning-base) de Salesforce, et on l'adapte au domaine culinaire.

Le projet simule un **cas réel avec peu d'annotations** : l'entraînement se limite volontairement à 4 000 images, alors que le dataset en contient 130 000. L'objectif est de faire mieux à budget de données constant (preprocessing, choix des couches entraînées, régularisation), et non en ajoutant des données.

Tout le travail est dans un seul notebook : [captioning.ipynb](captioning.ipynb).

## Données

[AdaptLLM/food-visual-instructions](https://huggingface.co/datasets/AdaptLLM/food-visual-instructions) (licence CC-BY 4.0), issu de Recipe1M+ : 130 757 photos de plats, chacune associée à une recette complète en anglais (≈ 180 mots).

- **Extraction du nom.** Les recettes suivent une quarantaine de modèles de phrases (« *This dish is called X. To make it…* », « *Dish name: X* »…). Le nom `X` est extrait par une liste d'expressions régulières, qui couvre 100 % des exemples, puis mis en minuscules.
- **Splits.** Mélange avec une graine fixe (42), puis 1 000 images de test, 500 de validation et 4 000 d'entraînement. Le test ne change pas quand on modifie la taille du train.

## Démarche

| Section du notebook | Contenu |
|---|---|
| 1. Extraction et splits | Extraction du nom du plat depuis chaque recette, découpage train / val / test |
| 1 bis. Preprocessing | Nettoyage des noms : suppression des mots qu'aucune photo ne permet de deviner |
| 2. Modèle | Architecture de BLIP (encodeur ViT + décodeur texte avec cross-attention), choix des couches entraînées |
| 3. Dataset | Chargement des images, tokenisation des noms |
| 4. Évaluation zero-shot | Métriques, et score de BLIP *avant* fine-tuning comme point de départ |
| 5. Fine-tuning | Entropie croisée, AdamW, warmup + cosinus, sélection du meilleur epoch, sauvegarde |
| 6. Évaluation | Scores après fine-tuning, comparaison au zero-shot, exemples illustrés image par image |
| 7. Pistes | Améliorations possibles à budget de données constant |

### Preprocessing des noms

Les noms viennent de sites de recettes et contiennent beaucoup de mots **invisibles sur une photo** : « recipe » (4,4 % des noms), « easy », « homemade », « vegan », « gluten-free », « slow cooker », des auteurs au possessif (« grandma's »), des précisions entre parenthèses, des rubriques de blog (« dinner tonight: … ») ou des numéros de version (« ii »). Le modèle devrait pourtant les prédire.

La fonction `clean_title` les retire par des règles explicites. Elle modifie 27,8 % des noms et fait passer leur longueur moyenne de 4,1 à 3,7 mots. Un graphique compare les mots les plus fréquents avant et après nettoyage : « recipe », 3ᵉ mot le plus fréquent avant nettoyage, et « easy » disparaissent du classement. Le nettoyage s'applique aussi à la validation et au test : la tâche évaluée devient « le nom visible du plat ».

### Modèle et entraînement

- **BLIP-base** (224 M paramètres) : un encodeur d'images ViT-B/16 (86 M) et un décodeur texte de type BERT avec cross-attention vers l'image (138 M).
- L'**encodeur d'images est gelé**. Dans le décodeur, on choisit les couches entraînées avec `TRAIN_DECODER` :

  | `TRAIN_DECODER` | Partie entraînée | Paramètres |
  |---|---|---|
  | `"all"` | tout le décodeur | 138 M |
  | `"top"` | les 4 dernières couches et la tête de prédiction | 38 M |
  | `"cross_attn"` | seulement la cross-attention, le pont image → texte | 28 M |

- AdamW (LR 5e-5, weight decay 0,05), warmup linéaire puis décroissance cosinus, précision mixte bf16, 3 epochs, batchs de 16. À chaque epoch, le modèle génère les noms de la validation. Les poids gardés sont ceux de l'epoch au meilleur F1 de validation (`SELECT_METRIC`), et une courbe montre l'évolution de la loss et des scores pour choisir le nombre d'epochs.
- Génération par beam search à 3 faisceaux.

### Métriques

Chaque image n'a qu'une seule référence, et les noms sont courts (4 mots en médiane). On mesure, en pourcentage :

- **BLEU-1 et BLEU-2** : précision des mots isolés et des paires de mots, calculée sur tout le jeu de test ;
- **F1 sur les mots** : recouvrement entre les mots prédits et ceux de la référence, image par image, sans tenir compte de l'ordre ;
- **Exact match** : proportion de noms prédits identiques à la référence.

## Résultats

Sur les 1 000 images de test, noms bruts (sans nettoyage), décodeur entier entraîné, environ 13 minutes au total sur une RTX 4060 Laptop :

| | BLEU-1 | BLEU-2 | F1 mots | Exact match |
|---|---|---|---|---|
| BLIP zero-shot | 5,9 | 1,9 | 8,6 | 0,0 |
| BLIP fine-tuné | **20,9** | **10,6** | **21,2** | **0,5** |

Avant fine-tuning, BLIP décrit la scène (« a white bowl filled with food next to a banana ») au lieu de nommer le plat (« banana souffle »). Après fine-tuning, il produit des noms de plats (« banana bread », « breakfast burritos ») et génère 871 noms différents sur 1 000 images.

**Sur-apprentissage rapide.** La loss de validation est au plus bas à l'epoch 2 (3,070 → 2,997 → 3,085), alors que la loss d'entraînement continue de descendre jusqu'à 1,68. Avec 4 000 images, le décodeur entier (138 M paramètres) apprend vite les noms par cœur. C'est ce qui motive les réglages `TRAIN_DECODER` et le nettoyage des noms.

**Avec le nettoyage des noms**, la loss de validation descend plus bas (2,957 → **2,924** → 3,020), mais elle est calculée sur des références différentes, donc pas directement comparable. Les scores de test de ce run restent à reporter ici.

## Installation

Le projet a été développé avec Python 3.11 sous Windows 11, sur une RTX 4060 Laptop (8 Go). Les versions sont figées dans [requirements.txt](requirements.txt) :

- PyTorch **2.5.1** + CUDA 12.1 ;
- `transformers` **4.57.6** : moins de 5, car transformers 5 exige torch ≥ 2.6.

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate    Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Sans GPU NVIDIA, retirer la ligne `--extra-index-url` de `requirements.txt` pour installer la version CPU de torch. L'entraînement sera alors beaucoup plus lent.

Le modèle est chargé à une révision précise du dépôt Hugging Face (`4c26dfece70e02028433dd192458a54b390b85d2`), qui fournit les poids au format safetensors. Avec torch < 2.6, transformers refuse de charger l'ancien format `pytorch_model.bin`.

## Utilisation

1. Télécharger le dataset depuis Hugging Face. Il faut le dossier `images/` (archives à décompresser) et le fichier `image_caption_pairs.json`.
2. Le placer dans `food-visual-instructions/` à la racine du dépôt (dossier ignoré par git).
3. Ouvrir `captioning.ipynb` et l'exécuter de haut en bas.

Les chemins sont relatifs à la racine du dépôt (`DATA_DIR` et `CHECKPOINTS_DIR` dans la première cellule de code) :

| Dossier | Rôle |
|---|---|
| `food-visual-instructions/` | dataset (≈ 20 Go) |
| `checkpoints/AAAA-MM-JJ_HHhMM/` | une sauvegarde du modèle fine-tuné par entraînement (≈ 1 Go chacune) |

Tous les réglages sont dans la première cellule de code :

| Réglage | Rôle |
|---|---|
| `N_TRAIN` | taille du train (4 000, budget fixe) |
| `CLEAN_TITLES` | nettoyer les noms (section 1 bis) |
| `TRAIN_DECODER`, `N_TOP_LAYERS` | partie du décodeur entraînée |
| `FREEZE_VISION` | geler l'encodeur d'images |
| `EPOCHS`, `LR`, `BATCH_SIZE` | hyperparamètres d'entraînement |
| `LOAD_CHECKPOINT` | `None` (BLIP d'origine), `"latest"` ou le nom d'un sous-dossier de `checkpoints/` |
| `RUN_TRAINING` | `False` pour évaluer une sauvegarde sans réentraîner |

Chaque entraînement crée un nouveau sous-dossier daté, par exemple `checkpoints/2026-11-30_11h14/`, sans écraser les précédents. Il contient les poids (`model.safetensors`), la config, le processor et un fichier `training_info.json` qui garde les hyperparamètres et l'historique des losses. Pour le recharger hors du notebook :

```python
from transformers import BlipForConditionalGeneration, BlipProcessor

model = BlipForConditionalGeneration.from_pretrained("checkpoints/2026-11-30_11h14")
processor = BlipProcessor.from_pretrained("checkpoints/2026-11-30_11h14")
```

## Points d'attention

- **Données volumineuses.** Le dataset (≈ 20 Go) et les checkpoints (≈ 1 Go chacun) ne sont pas versionnés. Si le dépôt est dans un dossier synchronisé (OneDrive, Dropbox…), mieux vaut le cloner ailleurs.
- **Chemins longs sous Windows.** 136 noms d'images dépassent la limite de 260 caractères. `load_image` ajoute le préfixe `\\?\` sous Windows.
- **Smart App Control (Windows 11).** Il peut bloquer des DLL non signées de PyTorch, et `import torch` échoue alors avec `WinError 4551`. C'est arrivé une fois sur ce projet, et un redémarrage de Windows a suffi. Si le blocage persiste, WSL2 (Ubuntu) contourne le problème.
- **Comparaisons entre runs.** Avec `CLEAN_TITLES = True`, les références de test sont nettoyées, donc les scores ne se comparent pas directement à ceux obtenus sur les noms bruts. Pour comparer deux réglages, il faut repartir de BLIP d'origine (`LOAD_CHECKPOINT = False`).

## Pistes d'amélioration

1. Entraîner moins de paramètres (`TRAIN_DECODER = "top"` ou `"cross_attn"`, ou LoRA) pour limiter le sur-apprentissage.
2. Régulariser : label smoothing, learning rate plus bas, augmentation des images.
3. Choisir les meilleurs poids sur le F1 de validation plutôt que sur la loss.
4. Remplacer la liste de mots à retirer par un score de « visualité » mesuré sur les images : prédire la présence de chaque mot à partir de l'image seule, et retirer les mots que l'image ne permet pas de prédire (Hessel et al., NAACL 2018).

## Références

- J. Li, D. Li, C. Xiong, S. Hoi. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*. ICML 2022.
- K. Papineni et al. *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL 2002.
- J. Hessel, D. Mimno, L. Lee. *Quantifying the Visual Concreteness of Words and Topics in Multimodal Datasets*. NAACL 2018.
- Dataset : [AdaptLLM/food-visual-instructions](https://huggingface.co/datasets/AdaptLLM/food-visual-instructions), dérivé de Recipe1M+.
