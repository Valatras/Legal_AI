"""Point d’entrée du menu en ligne de commande."""


def main() -> None:
    from pathlib import Path

    from .impact import TRACKER
    from .session_log import open_session_log

    with open_session_log() as log:
        run_menu(log)
    # Impact of every call of the session, next to the JSON log (same name, .impact.csv).
    TRACKER.write_csv(Path(log.name).with_suffix(".impact.csv"))
    # Calls not saved yet in src/ecotrackeur/impact_global.csv (indexing, interrupted question…).
    TRACKER.append_global()


def run_menu(log) -> None:
    from .session_log import record

    print("1. print hello world")
    print("2. Intake Agent")
    print("3. Répondre à une demande")
    print("4. Indexer les documents du RAG")
    print("5. Benchmarking")
    try:
        menu_input = input("Choix > ")
        choice = menu_input.strip()
        record(log, "menu", input=menu_input, choice=choice)
        if choice == "1":
            print("Hello, world!")
            record(log, "hello_world", output="Hello, world!")
        elif choice == "2":
            from .config import INTAKE_MODEL
            from .step1_intake.intake import run

            run(INTAKE_MODEL, log=log)
        elif choice == "3":
            from .step2_routing.routing import run

            run(log=log)
        elif choice == "4":
            from dotenv import load_dotenv

            from .RAG.rag_tool import index_documents

            load_dotenv()
            index_documents()
            record(log, "rag", event="indexed")
        elif choice == "5":
            benchmark_menu(log)
        else:
            print("Choix invalide.")
            record(log, "menu", output="Choix invalide.")
    except (EOFError, KeyboardInterrupt):
        record(log, "session", event="interrupted")
        print("\nSession terminée.")


def benchmark_menu(log) -> None:
    """Lance le benchmark choisi avec les paramètres par défaut du script."""
    import subprocess
    import sys
    from pathlib import Path

    from .session_log import record

    print("\nBenchmarking")
    print("1. Gestion de la mémoire (appels Mistral facturables, rapports remplacés)")
    choice = input("Choix > ").strip()
    record(log, "benchmark", choice=choice)
    if choice != "1":
        print("Choix invalide.")
        return

    script = Path(__file__).resolve().parents[2] / "eval/memory_eval/benchmark.py"
    if not script.is_file():
        print("Benchmark introuvable. Lancez uv run ia depuis le projet source.")
        return

    result = subprocess.run([sys.executable, str(script)])
    record(log, "benchmark", name="memory", returncode=result.returncode)
    if result.returncode == 0:
        print("Benchmark terminé. Résultats dans eval/memory_eval/README.md et results.csv.")
    else:
        print("Échec du benchmark de mémoire.")


if __name__ == "__main__":
    # import sys
    # from pathlib import Path

    # sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # from ia import main as package_main

    # package_
    main()
