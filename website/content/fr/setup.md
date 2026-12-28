# Guide de lecture et préparation de l’environnement

Vous pouvez lire Happy-LLM à votre rythme et compléter votre lecture en exécutant les exemples. Pour limiter les conflits de versions, créez un environnement Python distinct pour chaque chapitre.

Au chapitre 8, PyTRIO effectue à distance l’échantillonnage du modèle, les passes avant et arrière ainsi que la mise à jour des paramètres. Le programme local traite les données, gère les environnements de recherche et d’exécution de code, et coordonne l’entraînement. Vous pouvez donc faire vos premiers essais sur une machine équipée d’un simple CPU. Il vous faudra un compte TRIO, une connexion Internet stable et un crédit suffisant.

## 1. Comment alterner lecture et pratique

- Les chapitres 1 à 4 présentent les principes de base. Lisez d’abord le texte en entier, puis choisissez les exemples que vous souhaitez reproduire.
- Les chapitres 5 à 8 privilégient la pratique. Gardez sous la main le texte, le répertoire du code et le fichier des dépendances du chapitre.
- Si les ressources de votre machine sont limitées, commencez par l’implémentation du chapitre 5, puis passez à la préparation des données et au débogage sur un seul GPU au chapitre 6.
- Au chapitre 8, exécutez d’abord les versions synchrones de GRPO et d’OPD. Passez ensuite à Search-R1 et à ReTool, deux projets d’apprentissage par renforcement pour agents qui s’étendent sur plusieurs fichiers.

## 2. Environnement par chapitre

| Chapitre | Travaux pratiques | Dépendances | Matériel conseillé |
| --- | --- | --- | --- |
| [2. Architecture du Transformer](./chapter2/第二章%20Transformer架构.md) | Programmer un Transformer | [`./chapter2/code/requirements.txt`](./chapter2/code/requirements.txt) | CPU ou un GPU |
| [5. Construire un grand modèle de langage](./chapter5/第五章%20动手搭建大模型.md) | Implémenter LLaMA 2, entraîner un tokenizer, préentraîner le modèle et réaliser le SFT | [`./chapter5/code/requirements.txt`](./chapter5/code/requirements.txt) | Un GPU. Certaines étapes peuvent être testées sur CPU |
| [6. Entraîner un grand modèle de langage](./chapter6/第六章%20大模型训练流程实践.md) | Utiliser Transformers, DeepSpeed et PEFT | [`./chapter6/code/requirements.txt`](./chapter6/code/requirements.txt) | Plusieurs GPU de préférence. Un seul GPU et un petit échantillon suffisent pour commencer le débogage |
| [7. Applications des LLM – RAG](./chapter7/第七章%20大模型应用.md) | Génération augmentée par la recherche d’informations | [`./chapter7/RAG/requirements.txt`](./chapter7/RAG/requirements.txt) | CPU pour les essais. Prévoyez davantage de mémoire pour la recherche vectorielle |
| [7. Applications des LLM – Agents](./chapter7/第七章%20大模型应用.md) | Agents et appels d’outils | [`./chapter7/Agent/requirements.txt`](./chapter7/Agent/requirements.txt) | CPU pour les essais. Configurez l’accès au réseau en fonction des outils |
| [8. Apprentissage par renforcement pour agents](./chapter8/第八章%20大模型强化学习.md) | GRPO, OPD, Search-R1 et ReTool | [`./chapter8/requirements.txt`](./chapter8/requirements.txt) | CPU local, connexion stable et compte TRIO. ReTool exige un environnement d’exécution isolé |

## 3. Installation de base

Pour les chapitres 2 à 7, utilisez de préférence Python 3.10 ou 3.11. Le code du chapitre 8 utilise Python 3.13. Le fichier [`./chapter8/requirements.txt`](./chapter8/requirements.txt) fixe notamment la version de PyTRIO. Créez un environnement virtuel par chapitre. Voici comment procéder pour le chapitre 6.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r ./docs/chapter6/code/requirements.txt
```

Pour essayer un autre chapitre, indiquez le chemin de son fichier `requirements.txt` dans la dernière commande.

## 4. Premiers pas au chapitre 6

Le chapitre 6 traite du préentraînement, de l’ajustement supervisé (SFT) et de l’ajustement économe en paramètres. Accompagnez votre lecture du [guide pratique](./chapter6/readme.md). Les scripts se trouvent dans [`./chapter6/code`](./chapter6/code).

Nous vous conseillons de procéder dans cet ordre.

1. Consultez le [guide du chapitre 6](./chapter6/readme.md) pour identifier les modèles, les données et les scripts à utiliser.
2. Téléchargez le modèle de base avec [`./chapter6/code/download_model.py`](./chapter6/code/download_model.py).
3. Téléchargez ou préparez les données d’entraînement avec [`./chapter6/code/download_dataset.py`](./chapter6/code/download_dataset.py).
4. Testez [`./chapter6/code/pretrain.py`](./chapter6/code/pretrain.py) ou [`./chapter6/code/finetune.py`](./chapter6/code/finetune.py) sur un petit échantillon.
5. Lancez ensuite l’entraînement complet à l’aide de [`./chapter6/code/pretrain.sh`](./chapter6/code/pretrain.sh) et de [`./chapter6/code/finetune.sh`](./chapter6/code/finetune.sh).

Les chemins qui contiennent `autodl-tmp`, les identifiants des GPU et les paramètres de DeepSpeed sont fournis à titre d’exemple. Adaptez-les à votre machine avant de lancer les scripts.

## 5. Premiers pas au chapitre 8

Vous trouverez le [chapitre 8](./chapter8/第八章%20大模型强化学习.md) et le [fichier des dépendances communes](./chapter8/requirements.txt) dans le dépôt. Exécutez toutes les commandes qui suivent depuis la racine du dépôt Happy-LLM.

> **Coût des essais.** PyTRIO facture l’échantillonnage et l’entraînement à distance selon votre consommation. Pour le premier essai, conservez les paramètres proposés dans le README de chaque exemple. Une seule étape, un petit lot et des trajectoires courtes permettent de vérifier l’ensemble du processus avant d’augmenter la taille de l’expérience.

> **Sécurité.** ReTool exécute localement du code Python produit par le modèle. Le fichier `sandbox.py` fourni limite certaines ressources, mais ne garantit pas l’isolation du code. Utilisez un conteneur jetable, une machine virtuelle à privilèges restreints ou un service d’exécution isolé. Retirez de cet environnement les clés d’API, les configurations SSH et les identifiants de services cloud.

### 5.1 Créer un environnement indépendant

Créez un environnement Python 3.13 réservé au chapitre 8.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r docs/chapter8/requirements.txt
```

Si vous ne disposez pas encore de `uv`, installez-le au préalable avec `python -m pip install --upgrade uv`. Sous Windows PowerShell, activez l’environnement avec `.\.venv\Scripts\Activate.ps1`. Après l’installation, vérifiez la version de PyTRIO retenue pour ce chapitre.

```bash
python -c "from importlib.metadata import version; print(version('pytrio'))"
```

### 5.2 Se connecter et vérifier la connexion

Connectez-vous à TRIO et demandez la liste des modèles actuellement pris en charge par le service.

```bash
trio login
python -c "import pytrio as trio; print(trio.ServiceClient().get_supported_models())"
```

Si la liste s’affiche correctement, l’installation de PyTRIO, l’authentification et la connexion réseau fonctionnent. Exécutez `swanlab login` uniquement si vous souhaitez enregistrer vos expériences en ligne. L’option `--swanlab-mode disabled` des exemples permet de désactiver cet enregistrement. En cas de difficulté d’installation ou de connexion, consultez le [guide de démarrage officiel de PyTRIO](https://docs.pytrio.com/docs/quick-start).

### 5.3 Ordre des exercices

| Module | Point de départ | Préparation supplémentaire |
| --- | --- | --- |
| GRPO | [`./chapter8/grpo/README.md`](./chapter8/grpo/README.md) | Exécutez une étape de la version synchrone. Le premier lancement télécharge GSM8K |
| OPD | [`./chapter8/opd/README.md`](./chapter8/opd/README.md) | Utilisez d’abord un seul fragment de DeepMath et vérifiez la disponibilité des modèles élève et enseignant |
| Search-R1 | [`./chapter8/search-r1/README.md`](./chapter8/search-r1/README.md) | Préparez les données puis testez la recherche en plusieurs tours avec le service Wikipédia, qui ne demande aucune clé d’API |
| ReTool | [`./chapter8/retool/README.md`](./chapter8/retool/README.md) | Préparez les données et l’environnement isolé avant de lancer une étape d’entraînement PPO |

Le chapitre détaille les versions synchrones de GRPO et d’OPD. Leurs variantes asynchrones conservent les mêmes algorithmes et les mêmes règles d’alignement des données. Les projets Search-R1 et ReTool séparent les données, le protocole, l’environnement, la génération de trajectoires (*rollout*), l’entraînement et l’évaluation en plusieurs fichiers. Pour explorer d’autres algorithmes et exercices, consultez [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab). L’auteur y ajoute régulièrement de nouveaux scripts et comptes rendus d’expérience.

## 6. Questions fréquentes

### 6.1 Pourquoi n’y a-t-il pas de fichier de dépendances commun à la racine ?

Les implémentations de base, les bibliothèques d’entraînement, le RAG et les agents ont des besoins très différents. En regroupant les dépendances par chapitre, vous évitez des conflits de versions et vous pouvez installer uniquement les outils nécessaires à chaque exercice.

### 6.2 Puis-je étudier le chapitre 6 sans disposer de plusieurs GPU ?

Oui. Lisez d’abord le chapitre pour comprendre le déroulement de l’entraînement. Vous pourrez tester la préparation des données et les scripts avec peu d’exemples, des lots réduits ou un seul GPU. Ces essais permettent de comprendre l’ensemble du processus même si vous ne reproduisez pas l’entraînement complet sur plusieurs GPU.

### 6.3 Faut-il un GPU local pour le chapitre 8 ?

Non. PyTRIO prend en charge à distance l’échantillonnage, le calcul des logarithmes de probabilités (`logprob`), les passes avant et arrière de LoRA et les mises à jour des paramètres. La machine locale prépare les données et interagit avec les environnements. Search-R1 nécessite un accès à Internet pour les recherches, et ReTool exige en plus un environnement isolé pour l’exécution du code.

### 6.4 Par quel chapitre commencer la pratique ?

Pour comprendre les détails de l’implémentation, commencez par le chapitre 5. Si les bibliothèques utilisées dans l’industrie vous intéressent davantage, lisez les chapitres 1 à 4 avant de passer aux chapitres 6 et 7. Pour l’apprentissage par renforcement appliqué aux agents, familiarisez-vous d’abord avec ces deux sujets. Au chapitre 8, abordez ensuite GRPO, OPD, Search-R1 et ReTool dans cet ordre.
