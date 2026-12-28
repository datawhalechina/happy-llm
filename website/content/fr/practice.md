# Guide pratique du chapitre 6

Ce chapitre montre comment entraîner un grand modèle de langage avec les outils de l’écosystème Transformers. Il fait le lien entre votre propre implémentation et les bibliothèques utilisées en production. Vous y étudierez le préentraînement, l’ajustement supervisé (SFT) et l’ajustement économe en paramètres (PEFT).

## 1. Contenu du chapitre

- [Chapitre 6. Entraîner un grand modèle de langage](./第六章%20大模型训练流程实践.md) présente les outils d’entraînement, la préparation des données, `Trainer`, DeepSpeed, LoRA et QLoRA.
- [6.4 Complément sur l’alignement des préférences](./6.4%5BWIP%5D%20偏好对齐.md) approfondit les méthodes d’alignement une fois le chapitre principal terminé.
- Le dossier [`code/`](./code) contient les scripts de téléchargement des données, de préentraînement et de SFT, ainsi qu’un exemple de configuration de DeepSpeed.

## 2. Ordre de lecture conseillé

1. La section 6.1 sur le préentraînement vous familiarise avec les bases de Transformers, de `Trainer` et de DeepSpeed.
2. La section 6.2 sur le SFT vous permet de comparer la préparation des données et le calcul de la perte lors du préentraînement et de l’ajustement supervisé.
3. La section 6.3 explique les principes de LoRA et de QLoRA ainsi que leur mise en œuvre avec `peft`.
4. Le complément sur l’alignement des préférences vous aidera ensuite à situer le SFT parmi les différentes étapes du post-entraînement.

## 3. Fichiers à utiliser

- [`code/download_model.py`](./code/download_model.py) télécharge le modèle de base.
- [`code/download_dataset.py`](./code/download_dataset.py) télécharge ou prépare les données d’entraînement.
- [`code/pretrain.py`](./code/pretrain.py) assure le préentraînement.
- [`code/finetune.py`](./code/finetune.py) effectue l’ajustement supervisé.
- [`code/pretrain.sh`](./code/pretrain.sh) montre comment lancer le préentraînement avec DeepSpeed.
- [`code/finetune.sh`](./code/finetune.sh) montre comment lancer l’ajustement avec DeepSpeed.
- [`code/ds_config_zero2.json`](./code/ds_config_zero2.json) contient la configuration de DeepSpeed.

## 4. Environnement conseillé

- Installez les dépendances de [`code/requirements.txt`](./code/requirements.txt).
- Utilisez Python 3.10 ou 3.11.
- Plusieurs GPU sont recommandés. Si vous disposez de ressources limitées, commencez par tester la préparation des données et l’entraînement sur un petit échantillon ou avec un seul GPU.

Le [guide de préparation de l’environnement](../学习与环境准备.md) du dépôt détaille l’installation.

## 5. Conseils pratiques

### 5.1 Vérifier les chemins avant de passer à l’échelle

Le chemin `autodl-tmp`, les identifiants des GPU, la taille des lots et les répertoires de sortie sont donnés à titre d’exemple. Adaptez les chemins du modèle, des données et des sorties à votre machine, puis validez le déroulement de l’entraînement sur quelques exemples.

### 5.2 Examiner les données avant de lancer l’entraînement

Le format des données a un effet direct sur les résultats du préentraînement comme du SFT. Lisez d’abord la partie consacrée à la préparation des données et affichez un ou deux exemples pour en vérifier le contenu.

### 5.3 Réserver l’alignement des préférences pour la suite

Le corps du chapitre couvre déjà les principales étapes d’entraînement. Vous pourrez ensuite lire le complément sur l’alignement pour approfondir le RLHF, DPO, KTO et les modèles de récompense. Vous pouvez aborder ces techniques de post-entraînement progressivement.
