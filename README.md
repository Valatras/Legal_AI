# IA

Copiez `.env.schema` vers `.env` et renseignez votre clé Mistral dans `MISTRAL_API_KEY`. Puis lancez le menu avec `uv run ia` depuis la racine du projet.

Choisissez **Intake Agent**, puis saisissez votre nom d’utilisateur et votre demande. L’agent pose jusqu’à deux questions si des précisions sont utiles. Il affiche ensuite un objet JSON avec les clés `user_request`, `username` et `request_difficulty`. La difficulté vaut `easy`, `complicated` ou `hard`.

Le modèle par défaut est Mistral Small. Modifiez `INTAKE_MODEL` dans [config.py](src/ia/config.py) pour choisir un autre modèle.

Choisissez **Agents adversariaux** pour enchaîner l’Intake et deux tours de proposition et de critique. Les deux agents reçoivent le JSON de l’Intake et les avis déjà formulés. La dernière intervention affiche la réponse destinée à l’utilisateur. Les deux agents utilisent le modèle configuré pour l’Intake.

Chaque lancement du menu crée un fichier daté dans `logs/`, dans le dossier courant. Chaque ligne JSON indique l’heure et l’étape. Le journal contient le choix du menu, les messages envoyés aux agents, leurs réponses, les clarifications et la réponse finale. Le dossier est ignoré par Git, car il contient le texte des conversations.
