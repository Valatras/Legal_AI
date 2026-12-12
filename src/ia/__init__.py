"""Point d’entrée du menu en ligne de commande."""


def main() -> None:
    from pathlib import Path

    from .impact import TRACKER
    from .session_log import open_session_log

    with open_session_log() as log:
        run_menu(log)
    # Impact of every call of the session, next to the JSON log (same name, .impact.csv).
    TRACKER.write_csv(Path(log.name).with_suffix(".impact.csv"))
    # One row per run in a single file, updated at every use: src/ecotrackeur/impact_global.csv
    # (relative to the folder the program is started from, like logs/).
    ecotrackeur = Path("src") / "ecotrackeur"
    ecotrackeur.mkdir(parents=True, exist_ok=True)
    TRACKER.append_global(ecotrackeur / "impact_global.csv")


def run_menu(log) -> None:
    from .session_log import record

    print("1. print hello world")
    print("2. Intake Agent")
    print("3. Répondre à une demande")
    print("4. Indexer les documents du RAG")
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
        else:
            print("Choix invalide.")
            record(log, "menu", output="Choix invalide.")
    except (EOFError, KeyboardInterrupt):
        record(log, "session", event="interrupted")
        print("\nSession terminée.")


if __name__ == "__main__":
    # import sys
    # from pathlib import Path

    # sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # from ia import main as package_main

    # package_
    main()
