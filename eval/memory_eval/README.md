# Mémoire conversationnelle

Fenêtre de 4 messages précédents et seuil de 300 tokens estimés. Modèles de rappel et de résumé `mistral-small-latest` et `mistral-small-latest`.

| Stratégie | Faits retrouvés | Conflits | Entrées estimées | Gain | Résumés | Sortie résumés | gCO₂e API |
|---|---:|---:|---:|---:|---:|---:|---:|
| full_history | 8/8 | 0 | 8548 | +0.0% | 0 | 0 | 0.0010 |
| sliding_window | 2/8 | 0 | 3790 | +55.7% | 0 | 0 | 0.0005 |
| window_summary | 6/8 | 0 | 12668 | -48.2% | 12 | 2289 | 0.0956 |
| compaction | 7/8 | 0 | 9457 | -10.6% | 5 | 914 | 0.0387 |

## Protocole

Les dialogues synthétiques de [dialogues.json](dialogues.json) sont identiques pour chaque stratégie. Les réponses intermédiaires sont fixées. Seuls les résumés et la réponse finale de rappel utilisent Mistral. Le test isole la mémoire, sans RAG ni routage. Les paramètres réduits déclenchent la compression sur ces dialogues courts.

Le rappel compte les valeurs attendues présentes dans la réponse finale. Les conflits comptent les valeurs périmées ou propres au collègue. La détection lexicale ignore l’ordre et la négation. Voir les réponses et les volumes par tour dans [results.csv](results.csv).

Les entrées estimées cumulent deux lectures de l’historique par tour (Intake et Review) et les entrées API des résumés. Le gain est relatif à full_history. Les prompts fixes, le formatage du Review et les sorties sont exclus. Les gCO₂e EcoLogits concernent seulement les appels API réellement exécutés, résumés et rappel final. Ces quelques cas ne suffisent pas à généraliser les gains.

## Reproduire

Depuis la racine avec MISTRAL_API_KEY dans .env, exécuter `uv run python eval/memory_eval/benchmark.py --keep 4 --threshold 300`. Les appels sont facturables. Le script remplace le CSV et ce rapport après une exécution complète.

## interprétation 

Full History
Il obtient le meilleur rappel sur ces conversations courtes. C'est notre référence expérimentale.

Sliding Window
Il réduit considérablement la consommation de tokens, mais oublie 75 % des faits évalués. C'est problématique pour notre domaine juridique.

Window + Summary
C'est la surprise de cette première expérience. Les appels supplémentaires nécessaires à la génération des résumés coûtent davantage que les économies réalisées.

Compaction
Elle conserve sept faits sur huit et nécessite moins de résumés que la stratégie incrémentale. Elle apparaît comme une candidate intéressante pour les conversations plus longues.