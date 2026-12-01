# Nommer un plat à partir de sa photo : fine-tuning de BLIP

À partir de la photo d'un plat, le modèle génère **son nom** (« spiced pumpkin chai scones », « grilled tomato salad with balsamic vinaigrette »). On part d'un modèle de légendes d'images pré-entraîné sur des photos généralistes, [BLIP-base](https://huggingface.co/Salesforce/blip-image-captioning-base) de Salesforce, et on l'adapte au domaine culinaire.

Dans un second temps, le projet produit des **phrases spécialisées** qui décrivent l'image *et* nomment le plat (« a plate of chicken tandoori on a table »), d'abord par fine-tuning sur des pseudo-phrases, puis par apprentissage par renforcement.

Le projet simule un **cas réel avec peu d'annotations** : l'entraînement se limite volontairement à 4 000 images, alors que le dataset en contient 130 000. L'objectif est de faire mieux à budget de données constant (preprocessing, choix des couches entraînées, objectif d'entraînement), et non en ajoutant des données.

Tout le travail est dans un seul notebook : [captioning.ipynb](captioning.ipynb).

## Données

[AdaptLLM/food-visual-instructions](https://huggingface.co/datasets/AdaptLLM/food-visual-instructions) (licence CC-BY 4.0), issu de Recipe1M+ : 130 757 photos de plats, chacune associée à une recette complète en anglais (≈ 180 mots).

- **Extraction du nom.** Les recettes suivent une quarantaine de modèles de phrases (« *This dish is called X. To make it…* », « *Dish name: X* »…). Le nom `X` est extrait par une liste d'expressions régulières, qui couvre 100 % des exemples, puis mis en minuscules.
- **Splits.** Les recettes sont mélangées avec une graine fixe (42), puis les noms sont extraits dans cet ordre jusqu'à en avoir 5 500 : 1 000 pour le test, 500 pour la validation et 4 000 pour l'entraînement. Le reste du dataset n'est pas utilisé.

## Démarche

| Section du notebook | Contenu |
|---|---|
| 1. Extraction et splits | Extraction du nom du plat depuis chaque recette, découpage train / val / test |
| 1 bis. Preprocessing | Nettoyage des noms : suppression des mots qu'aucune photo ne permet de deviner |
| 2. Modèle | Architecture de BLIP (encodeur ViT + décodeur texte avec cross-attention), beam search |
| 3. DataLoader | Chargement des images, tokenisation des noms |
| 4. Évaluation zero-shot | Métriques, et score de BLIP *avant* fine-tuning comme point de départ |
| 5. Fine-tuning | Entropie croisée, AdamW, warmup + cosinus, sélection du meilleur epoch, sauvegarde |
| 6. Évaluation | Scores après fine-tuning, comparaison au zero-shot, exemples illustrés image par image |
| 7. Pistes | Améliorations possibles à budget de données constant |
| 8. Phrases, phase 1 | Fine-tuning sur des pseudo-phrases construites sans nouvelle annotation |
| 9. Phrases, phase 2 | Apprentissage par renforcement (SCST, référence RLOO, ancrage KL) |

### Preprocessing des noms

Les noms viennent de sites de recettes et contiennent beaucoup de mots **invisibles sur une photo** : « recipe » (4,4 % des noms), « easy », « homemade », « vegan », « gluten-free », « slow cooker », des auteurs au possessif (« grandma's »), des précisions entre parenthèses, des rubriques de blog (« dinner tonight: … ») ou des numéros de version (« ii »). Le modèle devrait pourtant les prédire.

La fonction `clean_title` les retire par des règles explicites. Elle modifie 27,8 % des noms et fait passer leur longueur moyenne de 4,1 à 3,7 mots. Un graphique compare les mots les plus fréquents avant et après nettoyage : « recipe », 3ᵉ mot le plus fréquent avant nettoyage, et « easy » disparaissent du classement. Le nettoyage s'applique aussi à la validation et au test : la tâche évaluée devient « le nom visible du plat ».

### Modèle et entraînement

- **BLIP-base** (224 M paramètres) : un encodeur d'images ViT-B/16 (86 M) et un décodeur texte de type BERT avec cross-attention vers l'image (138 M).
- L'**encodeur d'images est gelé**. Seules les **3 dernières couches du décodeur** et la tête de prédiction sont entraînées : 29 M paramètres sur 224 M. Entraîner tout le décodeur (138 M) sur-apprenait dès le 3ᵉ epoch.
- AdamW (LR 5e-5, weight decay 0,05), warmup linéaire sur 5 % des pas puis décroissance cosinus, précision mixte bf16, batchs de 32, 3 epochs. À chaque epoch, le modèle génère les noms de la validation, et les poids gardés sont ceux de l'epoch au meilleur F1 de validation.
- Génération par beam search à 3 faisceaux, partout (validation comprise).

### Métriques des noms

Chaque image n'a qu'une seule référence, et les noms sont courts (3 mots en médiane après nettoyage). On mesure, en pourcentage :

- **BLEU-1 et BLEU-2** : précision des mots isolés et des paires de mots, calculée sur tout le jeu de test ;
- **F1 sur les mots** : recouvrement entre les mots prédits et ceux de la référence, image par image, sans tenir compte de l'ordre ;
- **CIDEr-D** : cosinus entre les n-grammes (n = 1 à 4) pondérés par TF-IDF, avec pénalité de longueur. Un mot rare (« jambalaya ») rapporte plus qu'un mot fréquent (« chicken »). Implémentation maison, identique à `pycocoevalcap`.

### Phrases spécialisées (sections 8 et 9)

Le modèle fine-tuné ne produit que des noms, et BLIP d'origine des phrases génériques (« a white bowl filled with food »). Le but est une phrase qui garde le contenant et le lieu, mais nomme le bon plat.

**Phase 1 : pseudo-phrases.** Aucune phrase de ce type n'est annotée. `build_target` les construit à partir de la légende de BLIP d'origine et du vrai nom : il garde la structure de la légende et remplace l'aliment par le nom (« a bowl of food on a wooden table » + « semi beef chili » → « a bowl of semi beef chili on a wooden table »). Quand la légende ne s'y prête pas, on se replie sur « a plate of … ». Les règles ont été écrites en ne regardant que le train. Le modèle fine-tuné sur les noms est ensuite entraîné 1 epoch sur ces pseudo-phrases, avec la même fonction `fine_tune`.

**Phase 2 : apprentissage par renforcement.** Le modèle de phase 1 est optimisé directement sur une récompense calculée sur ses propres phrases (SCST, Rennie et al. 2017). Pour chaque image d'un lot de 8, il tire 4 phrases ; chacune est comparée à la moyenne des 3 autres (référence « leave-one-out », RLOO), et les phrases meilleures que leurs voisines deviennent plus probables. 500 pas (une passe sur le train), LR 1e-5, ≈ 1,2 s par pas ; tous les 100 pas, la validation est générée et les poids gardés sont ceux à la meilleure récompense de validation.

| Terme de la récompense | Rôle |
|---|---|
| rappel du nom | part des mots du vrai nom dans la phrase |
| + 0,5 · nom complet | nom entier, dans l'ordre |
| − 1 · boucle | phrase qui se répète |
| − 0,5 · longueur | moins de 3 ou plus de 8 mots en plus du nom |
| − 0,05 · KL | écart au modèle de phase 1, pour garder des phrases bien formées |

La référence du KL n'est pas un second modèle : seuls les 29 M paramètres entraînables de la phase 1 sont copiés et substitués à la volée (`torch.func.functional_call`), ce qui tient dans les 8 Go du GPU.

**Reward hacking.** Une première version récompensait aussi la fluidité, jugée par BLIP d'origine. Le modèle a convergé vers une phrase-type (« a plate filled with … sitting on top of a table ») et perdu les noms précis : la récompense actuelle ne porte que sur le nom, les boucles et la longueur.

**Métriques des phrases** (`sentence_metrics`) : rappel du nom, nom complet (% de sorties contenant le nom entier, dans l'ordre), phrases (% de sorties d'au moins 3 mots de plus que le nom), répétitions (% de sorties qui bouclent), longueur hors cible, nombre de mots moyen et % de sorties distinctes.

## Résultats

Sur les 1 000 images de test, noms nettoyés, beam search à 3 faisceaux, RTX 4060 Laptop.

### Noms

| | BLEU-1 | BLEU-2 | F1 mots | CIDEr-D |
|---|---|---|---|---|
| BLIP zero-shot | 6,0 | 2,0 | 8,9 | 11,2 |
| BLIP fine-tuné | **22,1** | **11,9** | **23,3** | **64,3** |

Avant fine-tuning, BLIP décrit la scène (« a white bowl filled with food next to a banana ») au lieu de nommer le plat (« banana souffle »). Après fine-tuning, il produit des noms de plats et génère 821 noms différents sur 1 000 images.

**Sur-apprentissage rapide.** Avec 4 000 images, la loss de validation remonte dès le 3ᵉ epoch alors que la loss d'entraînement continue de descendre. C'est ce qui a motivé l'entraînement des seules 3 dernières couches du décodeur, le nettoyage des noms et la sélection des poids sur le F1 de validation.

### Phrases

| | rappel du nom | nom complet | phrases | répétitions | longueur hors cible | mots | sorties distinctes |
|---|---|---|---|---|---|---|---|
| BLIP zero-shot | 15,1 | 0,6 | 85,7 | 9,7 | 31,6 | 10,3 | 90,3 |
| fine-tuné (noms) | 22,9 | **2,5** | 8,3 | 7,0 | 94,1 | 3,6 | 82,1 |
| phase 1 | 23,3 | 2,3 | **85,8** | 4,3 | 35,4 | 9,7 | **96,2** |
| phase 2 (RL) | **24,9** | 2,2 | 85,7 | **1,1** | **17,8** | 8,6 | 94,1 |

La phase 1 obtient des phrases (85,8 % contre 8,3 %) sans perdre le nom du plat. La phase 2 augmente encore le rappel du nom (+ 1,6 point), quasiment supprime les boucles (4,3 → 1,1 %) et ramène la longueur dans la cible, tout en gardant 94 % de sorties distinctes.

| référence | fine-tuné | phase 1 | phase 2 |
|---|---|---|---|
| crown roast of pork with fennel and lemon | roast rack of lamb with rosemary and garlic | a rack of lamb rib on a wooden cutting board | a roast rack of lamb with roasted vegetables on a wooden cutting board |
| cheating cheeseburger macaroni | macaroni and cheese | a white bowl filled with macaroni and cheese | a white bowl filled with macaro cheese |
| skillet lo mein | beef and broccoli | a plate of beef and broccoli on a table | a plate of beef and broccoli with spaghetti |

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

Les trois entraînements se pilotent par des drapeaux, dans la première cellule de code :

| Drapeau | Étape | Durée indicative |
|---|---|---|
| `TRAIN_NAMES` | fine-tuning sur les noms (section 5) | ≈ 10 min |
| `TRAIN_PHASE1` | fine-tuning sur les pseudo-phrases (section 8) | ≈ 3 min |
| `TRAIN_PHASE2` | apprentissage par renforcement (section 9) | ≈ 10 min |

`True` entraîne et sauvegarde ; `False` recharge la sauvegarde la plus récente de l'étape. Les autres valeurs (splits, couches entraînées, LR, epochs, beam) sont écrites en dur là où elles servent.

| Dossier | Rôle |
|---|---|
| `food-visual-instructions/` | dataset (≈ 20 Go) |
| `checkpoints/zero_shot_captions.json` | légendes de BLIP d'origine pour les 5 500 images (calculées en section 4, réutilisées en section 8) |
| `checkpoints/<étape>/AAAA-MM-JJ_HHhMM/` | une sauvegarde par entraînement, avec `<étape>` = `names`, `phase1` ou `phase2` (≈ 1 Go chacune) |

Chaque entraînement crée un nouveau sous-dossier daté, sans écraser les précédents. Il contient les poids (`model.safetensors`), la config, le processor, `training_info.json` (hyperparamètres et historique complet) et les générations de validation et de test (`val_generations.json`, `test_generations.json`). Pour recharger un modèle hors du notebook :

```python
from transformers import BlipForConditionalGeneration, BlipProcessor

model = BlipForConditionalGeneration.from_pretrained("checkpoints/phase2/2026-12-01_21h53")
processor = BlipProcessor.from_pretrained("checkpoints/phase2/2026-12-01_21h53")
```

## Points d'attention

- **Données volumineuses.** Le dataset (≈ 20 Go) et les checkpoints (≈ 1 Go chacun) ne sont pas versionnés. Si le dépôt est dans un dossier synchronisé (OneDrive, Dropbox…), mieux vaut le cloner ailleurs.
- **Chemins longs sous Windows.** 136 noms d'images dépassent la limite de 260 caractères. Le chargement des images ajoute le préfixe `\\?\` sous Windows.
- **Smart App Control (Windows 11).** Il peut bloquer des DLL non signées de PyTorch, et `import torch` échoue alors avec `WinError 4551`. C'est arrivé une fois sur ce projet, et un redémarrage de Windows a suffi. Si le blocage persiste, WSL2 (Ubuntu) contourne le problème.
- **Mémoire GPU.** La phase 2 tient dans 8 Go parce que la référence du KL ne duplique que les paramètres entraînables. Fermer les autres noyaux Jupyter qui occupent le GPU : sinon la mémoire déborde en RAM et chaque pas devient vingt fois plus lent.
- **Enchaînement des étapes.** La phase 1 part du modèle de noms, la phase 2 de la phase 1 : réentraîner une étape sans réentraîner les suivantes laisse celles-ci rechargées depuis l'ancienne base.

## Pistes d'amélioration

1. Régulariser l'entraînement des noms : label smoothing, learning rate plus bas, augmentation des images.
2. Compléter le nettoyage des noms (lieux, marques), ou remplacer la liste de mots à retirer par un score de « visualité » mesuré sur les images (Hessel et al., NAACL 2018).
3. LoRA sur l'attention à la place des 3 dernières couches, ou dégeler l'encodeur d'images avec un LR plus faible.
4. Modèle plus gros (BLIP-large, BLIP-2) si les 8 Go de GPU le permettent.
5. Phase 2 : récompenser la proximité sémantique au nom (« lamb » pour « pork » vaut mieux que « bread ») plutôt que le seul recouvrement de mots.

## Références

- J. Li, D. Li, C. Xiong, S. Hoi. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation*. ICML 2022.
- K. Papineni et al. *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL 2002.
- R. Vedantam, C. L. Zitnick, D. Parikh. *CIDEr: Consensus-based Image Description Evaluation*. CVPR 2015.
- S. J. Rennie et al. *Self-critical Sequence Training for Image Captioning*. CVPR 2017.
- W. Kool, H. van Hoof, M. Welling. *Buy 4 REINFORCE Samples, Get a Baseline for Free!* ICLR Workshop 2019.
- A. Ahmadian et al. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. ACL 2024.
- J. Hessel, D. Mimno, L. Lee. *Quantifying the Visual Concreteness of Words and Topics in Multimodal Datasets*. NAACL 2018.
- Dataset : [AdaptLLM/food-visual-instructions](https://huggingface.co/datasets/AdaptLLM/food-visual-instructions), dérivé de Recipe1M+.
