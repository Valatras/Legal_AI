# IA

**[BellAI, interface web](web/README.md)** — Après configuration de la clé et de l’index, exécutez `docker compose up -d --build bellai` et ouvrez [BellAI sur le port 8000](http://127.0.0.1:8000). Les conversations sont conservées dans SQLite par compte.

Copiez `.env.schema` vers `.env` et renseignez votre clé Mistral dans `MISTRAL_API_KEY`. Puis lancez le menu avec `uv run ia` depuis la racine du projet.

Choisissez **Intake Agent**, puis saisissez votre nom d’utilisateur et votre demande. L’agent pose jusqu’à deux questions si des précisions sont utiles. Il affiche ensuite un objet JSON avec les clés `user_request`, `username` et `request_type`. Le type vaut `informatif` ou `actionnable`.

Le modèle par défaut est Mistral Small. Modifiez `INTAKE_MODEL` dans [config.py](src/ia/config.py) pour choisir un autre modèle.

Choisissez **Répondre à une demande** pour lancer l’Intake puis obtenir une réponse. Une demande `informatif` passe par `DIRECT_MODEL` avec le RAG. Pour une demande `actionnable`, les camps `DEFENSE_MODEL` et `OPPOSING_MODEL` prennent chacun la parole deux fois et peuvent consulter `search_law`. Ensuite, `JUDGE_MODEL` synthétise le débat en une réponse à l’utilisateur. Le journal indique la branche et les modèles choisis.

Avant l’affichage, le Review Agent relit la réponse directe ou la synthèse du juge. Il s’appuie sur la demande reformulée et sur le verdict RAG lorsqu’il est disponible. Il améliore la clarté dans la langue de l’utilisateur, conserve les références et distingue les éléments étayés des points à vérifier. Son modèle se règle avec `REVIEW_MODEL` dans `config.py`.

Chaque lancement du menu crée un fichier daté dans `logs/`, dans le dossier courant. Chaque ligne JSON indique l’heure et l’étape. Le journal contient le choix du menu, les messages envoyés aux agents, leurs réponses, les clarifications et la réponse finale. Le dossier est ignoré par Git, car il contient le texte des conversations.

Le programme fonctionne avec un menu simple :
- print hello world (juste pour tester)
- Intake agent
- Répondre à une demande

## Quickstart avec uv :

```bash
uv sync
uv run ia
```

## Lancer avec Docker

Avec Docker et Compose, créez votre fichier `.env` comme indiqué plus haut, puis lancez le menu depuis la racine du projet.

```bash
mkdir -p .legal_ai logs
IA_UID="$(id -u)" IA_GID="$(id -g)" docker compose run --build --rm ia
```

Le corpus `src/fichier_rag` est monté en lecture seule. L’index et les journaux sont conservés dans `.legal_ai/` et `logs/` sur votre machine. Si l’index manque ou que le corpus change, utilisez l’option **4. Indexer les documents du RAG**. La clé Mistral est chargée au lancement depuis `.env`.

## Tests et évaluation

Toutes les commandes se lancent depuis la racine du projet.

### Tests unitaires (sans appel à l’API)

```bash
uv run python -m unittest discover -s tests
```

### Benchmark

Les questions et les réponses attendues sont dans `eval/data/dev/` et `eval/data/test/`. Le split `dev` sert à régler l’assistant, le split `test` ne sert qu’à la mesure finale. Pour reconstruire ces fichiers (télécharge les exemples deepset/prompt-injections) :

```bash
uv run python eval/build_benchmark.py
```

Les commandes suivantes appellent l’API Mistral (`MISTRAL_API_KEY` dans `.env`) et coûtent des tokens. Chaque score est ajouté à `eval/results.csv`, le détail de chaque question va dans `eval/runs/`.

### Tout lancer automatiquement

Lance les étapes dans l’ordre : tests, retrieval, answers, guardrail, memory, other, compare_guardrails. Les étapes facturables sont marquées `€` et le script demande confirmation avant de commencer. Chaque section de la table est écrite dès qu’elle est finie ; en cas d’erreur, le script indique la commande pour reprendre. La sortie complète est gardée dans `eval/runs/run_all_<date>.log`.

```bash
uv run python eval/run_all.py --dry-run                 # affiche les étapes, ne lance rien
uv run python eval/run_all.py --split dev               # toutes les évaluations sur dev
uv run python eval/run_all.py --split test --yes        # sur test, sans question
uv run python eval/run_all.py --split test --from answers   # reprendre à une étape
uv run python eval/run_all.py --steps retrieval memory  # seulement certaines étapes
uv run python eval/run_all.py --rebuild --memory-benchmark --pareto   # + reconstruire le benchmark, benchmark mémoire, front de Pareto
```

### Évaluer l’assistant actuel

```bash
uv run python eval/evaluate.py --split dev                      # toutes les parties
uv run python eval/evaluate.py --split dev --part retrieval      # retrieval, intake, answers, judge ou guardrail
uv run python eval/evaluate.py --split test --label "mon essai"  # nom de la configuration dans results.csv
```

### Table d’ablation

Chaque ligne retire une technique à l’assistant. Résultat dans `eval/ablation_table.md`.

```bash
uv run python eval/ablations.py --split dev
uv run python eval/ablations.py --split test --only answers     # retrieval, answers, guardrail, memory ou other : remplace seulement cette section
uv run python eval/ablations.py --split test --only memory      # aucun appel : relit eval/memory_eval/results.csv
```

### Comparer les deux guardrails

Compare `blocklist_judge` et `judge_all`. Résultat dans `eval/guardrail_table.md`.

```bash
uv run python eval/compare_guardrails.py --split dev
```

### Front de Pareto (qualité / gCO2e)

Compare les ablations et plusieurs modèles Mistral. Sans `--run`, rien n’est appelé : le script affiche le plan et une estimation des gCO2e. Les résultats sont gardés dans `eval/pareto_results.json`, un run interrompu reprend où il s’est arrêté. Résultats dans `eval/pareto.md`, `eval/pareto.csv` et `eval/pareto.png`.

```bash
uv run python eval/pareto.py                           # plan seulement, aucun appel
uv run python eval/pareto.py --reuse-ablations         # reprend les ablations déjà mesurées, sans appel
uv run python eval/pareto.py --run --split dev         # première passe moins chère
uv run python eval/pareto.py --run --split test        # chiffres finaux
uv run python eval/pareto.py --run --group sober       # un seul groupe : ablations, models, single model, sober, mixed
uv run python eval/pareto.py --run --config "all ministral-8b"
uv run python eval/pareto.py --guardrails --run        # ajoute le front du guardrail
uv run python eval/pareto.py --run --force             # remesure tout (après un changement de prompt)
```

à faire pour plus tard :

- Interface web
- Historique
- Rag
- Permettre aux adversarials de reposer des questions à l'user.
- tracker
- guardrails
- Mémoire court terme : Relire les messages de la conversation
- Mémoire long terme : Relire les conversations passées, enregistrer des informations sur l'utilisateur, etc.
- Contexte rot : 
    - Compaction : Compacter les messages de la conversation pour ne garder que l'essentiel. (Haystack)
    - Sliding context window : Garder seulement les derniers messages de la conversation pour limiter les tokens.
      Attention à utiliser la mémoire long terme pour ne pas perdre d'informations importantes.
- Front de pareto, comparer les modèles avec un benchmark ou laisser l'utilisateur choisir le modèle à utiliser ?
-