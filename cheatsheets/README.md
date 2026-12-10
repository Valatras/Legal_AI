# Cheatsheets Python · LLM, pipelines, RAG et mémoire

Les cinq fiches reprennent les quatre notebooks demandés, dans l’ordre des TP. Chaque section indique ses entrées et les dépendances éventuelles aux autres recettes. Les fonctions `example_*` sont à appeler explicitement. Importer une fiche ne lance ni requête Mistral ni téléchargement.

## Index

| Fiche | Sections |
| --- | --- |
| [01 · Fondamentaux LLM](01_llm_fundamentals.py) | **01** Client Mistral, rôles, réponse et usage · **02** Tekken, encodage et décodage · **03** Templates Mistral, ChatML (rendu Jinja2) et Harmony, surcoût des rôles · **04** Tokens spéciaux · **05** Classification, JSON, zero-shot, règle et few-shot · **06** Calcul explicite, comparaison de modèles, température et top-p · **07** Hiérarchie des prompts et contrôle du contrat · **08** Bonus logits, softmax et échantillonnage top-p |
| [02 · Pipelines LangChain](02_llm_pipelines.py) | **01** Modèles et templates à accolades · **02** Sorties structurées, Pydantic et validation · **03** Chaining, gate, routing, brief et vérification · **04** Exécution séquentielle, parallélisation et vote · **05** Monolithe et pipeline · **06** Bonus evaluator-optimizer |
| [03 · RAG](03_rag.py) | **01** PDF, OCR, documents et métadonnées · **02** Découpage fixe et récursif · **03** Embeddings, cache JSON, vector store et recherche dense · **04** BM25 · **05** RRF et recherche hybride · **06** Contexte, réponse fondée sur les sources, citations et schéma · **07** Retriever comme outil d’agent · **08** Injection indirecte et contrôle de provenance |
| [04 · Mémoire et contexte](04_memory_and_context.py) | **01** Historique manuel et intégral · **02** Fenêtre glissante · **03** Trimming par tokens · **04** Résumé incrémental et fenêtre · **05** Compaction avec middleware · **06** Extraction de faits, store et namespaces · **07** Profil complet, recherche sémantique et réinjection · **08** Mise à jour · **09** Empoisonnement et contrôle des écritures |
| [05 · Évaluation et suivi](05_evaluation_and_tracking.py) | **01** Latence, usage, coûts chat et embeddings · **02** EcoLogits · **03** CSV et callback par étape · **04** Accuracy et comparaison · **05** Hit@k, MRR et proxy lexical · **06** Dialogues-sondes, rappel et agrégation des appels |

## Environnement et données

- Le `pyproject.toml` demande Python ≥ 3.14 et déclare une liste de dépendances vide. Aucun `uv.lock` n’était présent.
- **01** requiert `mistralai` et `python-dotenv` pour le chat. Les recettes locales utilisent `mistral-common`, `huggingface_hub`, `transformers`, `jinja2` pour le rendu ChatML et `openai-harmony`. Le bonus ajoute `torch`.
- **02–04** utilisent `langchain`, `langchain-core`, `langchain-mistralai`, `pydantic` v2 et `python-dotenv`. **03** ajoute `langchain-text-splitters`, `pypdf` et `rank-bm25`. **04** ajoute `langgraph`. **05** utilise `langchain-core` et `ecologits`. Le code de suivi est dans la fiche 05, à la place du `tracker.py` généré dans les TP.
- Définir `MISTRAL_API_KEY` dans l’environnement ou dans un fichier `.env` à la racine pour le chat, les embeddings Mistral et l’OCR. `HF_TOKEN` est facultatif pour les téléchargements Hugging Face. Les tarifs en EUR par million de tokens sont des arguments des recettes de suivi.
- Pour **03 §01**, placer le PDF du TP dans `data/sdg_report_2025.pdf`, ou transmettre un autre chemin à `load_pdf`. Les autres recettes peuvent partir de quelques `Document` construits en Python. Le cache d’index et le CSV sont générés sur demande. [Rapport ODD 2025](https://unstats.un.org/sdgs/report/2025/The-Sustainable-Development-Goals-Report-2025.pdf)
- Les tokenizers et le bonus utilisent le vocabulaire Harmony, le fichier Tekken de Ministral et les ressources SmolLM2. Le dialogue de la fiche 05 est inclus dans le code. `InMemoryStore` conserve les faits entre conversations si la même instance est réutilisée. Les données sont perdues au redémarrage du processus.

## Corrections et exercices

- **01** distingue l’extraction JSON tolérante de la validation de la réponse entière. Le contrat exclut les booléens du champ ODD, puisque `bool` hérite de `int`. Les exercices 4 et 5 sont partiellement remplis dans le TP. La mesure du surcoût de template et l’échantillonnage top-p de l’exercice 9 sont des solutions ajoutées. Les variantes des exercices 6 à 8 restent des expériences à mesurer.
- **02** indique la vraie condition d’une `KeyError` de template, à savoir omettre la variable que le TP fournissait par erreur dans son test. Une cible renseignée exige un ODD correspondant. L’optimiseur vérifie aussi la dernière révision. L’initialisation évite d’afficher les variables d’environnement et leurs secrets. Le TP LangChain utilise les templates à accolades. **Jinja2** intervient indirectement dans le rendu ChatML de la fiche 01 §03, sans exercice de template Jinja2 dans le TP pipelines.
- **03** conserve des identités distinctes au classement RRF pour les passages identiques situés sur des pages différentes. La liste de pages est contrôlée par rapport à la sélection. La validation des affirmations demande de relire les extraits. Les exercices 1 et 2 (profondeur, langue et volume de contexte) restent à mesurer. Le filtre de provenance est une solution ajoutée à l’exercice 3, fondée sur des métadonnées contrôlées par l’application.
- **04** conserve les messages en attente de résumé, évite l’écrasement des faits entre sessions et pagine le profil complet. Les exercices 1 et 2 sur la fenêtre et le résumé sont laissés à l’expérimentation. La mise à jour avec confirmation du sujet est une solution ajoutée à l’exercice 3. Le filtre de provenance des écritures illustre l’exercice 4. Les défenses détaillées contre l’empoisonnement sont renvoyées à une séance ultérieure dans le TP.
- **05** applique la convention EUR des notebooks de suivi et rejette un CSV d’en-tête incompatible. Renommer une colonne USD ne convertit pas sa devise. Les estimations EcoLogits peuvent manquer pour un modèle inconnu. La fonction du TP reste disponible mais est dépréciée dans EcoLogits 0.12. Les exercices 2 et 3 de la fiche source demandent de renseigner les tarifs et de refaire les mesures sur des appels comparables.

## Vérification

Syntaxe et imports des cinq fiches vérifiés sous Python 3.14, avec vérification des signatures Mistral, LangChain et LangGraph. Les contrôles hors API couvrent notamment BM25, RRF, accuracy, Hit@k, MRR, rappel mémoire, suivi CSV, gate, routage, découpage et cache avec embeddings factices. Les vocabulaires Harmony, Tekken et ChatML ont été chargés pour vérifier les templates et les tokens spéciaux.

Les appels de chat, l’OCR, les embeddings Mistral et les comportements des agents et protections sur un modèle distant restent à tester. Le PDF complet et le bonus `torch` n’ont pas été exécutés.
