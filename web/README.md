# BellAI

Interface locale de l’assistant de droit du travail belge. Le compte fournit le nom utilisé par l’Intake et le Review. Le terminal conserve sa saisie habituelle.

## Démarrer avec Docker depuis la racine

Renseigner `MISTRAL_API_KEY` dans le fichier `.env` du projet, puis lancer les commandes suivantes.

```sh
mkdir -p .legal_ai logs web/data
# Uniquement si l’index du corpus manque, choisir 4 dans le menu.
docker compose run --build --rm ia
docker compose up -d --build bellai
```

Ouvrir [BellAI](http://127.0.0.1:8000), choisir **Créer un compte** et utiliser un pseudonyme et un mot de passe de 10 caractères minimum. Les sessions durent sept jours. La liste de gauche permet de rechercher un titre et de reprendre une conversation. Les actions de renommage et de suppression sont dans l’en-tête. Entrée envoie le message et Maj + Entrée ajoute une ligne.

Sur Linux, si les dossiers montés ne sont pas accessibles en écriture, définir `IA_UID` et `IA_GID` dans `.env` avec les valeurs de `id -u` et `id -g`. Le serveur écoute sur la boucle locale de l’hôte. Pour l’arrêter, utiliser `docker compose stop bellai`. Pour le développement hors Docker, utiliser `uv run uvicorn web.app:app --reload` depuis la racine après avoir arrêté le conteneur.

## Données et limites

- Le service utilise FastAPI, SQLite et une interface HTML/CSS/JS sans CDN. Le répertoire web est monté en lecture seule sauf `web/data/`. Les fichiers SQLite restent sur l’hôte et sont ignorés par Git.
- La base `web/data/bellai.sqlite3` contient les comptes, les empreintes des sessions, les conversations, les messages, les clarifications en attente et l’état du résumé. Le mot de passe est dérivé avec scrypt et un sel individuel. Les textes de conversation sont en clair sur disque. Protéger les sauvegardes et éviter les données personnelles sensibles.
- Le serveur restaure la mémoire de la discussion active à chaque requête. Si la stratégie change, il repart de l’historique brut. Les discussions sont indépendantes. Les anciens journaux CLI ne sont pas importés.
- Les appels Mistral sont facturables et transmettent le contexte nécessaire au fournisseur. Les messages refusés ne sont pas persistés. Le web conserve les mesures agrégées dans `src/ecotrackeur/impact_global.csv` sans créer de journal textuel CLI.
- Prototype local avec inscriptions ouvertes, sans récupération de mot de passe. Conserver un seul processus Uvicorn. Un verrou sérialise les générations pour isoler les mesures du tracker global. Ne pas publier ce service sur Internet tel quel.

## Tests

Depuis la racine, `uv run python -m unittest discover -s tests` vérifie notamment les accès entre comptes, la reprise des clarifications, le résumé et les modifications de titres avec une base temporaire et des modèles simulés.

## Parcours d’une réponse

Cliquer sur une réponse ou sur **Voir le parcours** pour afficher sa route, ses étapes et les appels d’outils par agent. Échap ferme le panneau. Le nombre d’appels indique les exécutions, même quand la recherche ne retourne aucun résultat. La table SQLite `response_traces` est liée à chaque réponse et supprimée avec elle. Elle ne contient ni prompts, ni arguments, ni extraits des outils. Les anciennes réponses restent consultables sans trace.
