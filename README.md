# IA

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