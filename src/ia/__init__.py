"""Point d’entrée du menu en ligne de commande."""


def main() -> None:
    if __package__:
        from .session_log import open_session_log
    else:
        from session_log import open_session_log

    with open_session_log() as log:
        run_menu(log)


def run_menu(log) -> None:
    if __package__:
        from .session_log import record
    else:
        from session_log import record

    print("1. print hello world")
    print("2. Intake Agent")
    print("3. Agents adversariaux")
    try:
        menu_input = input("Choix > ")
        choice = menu_input.strip()
        record(log, "menu", input=menu_input, choice=choice)
        if choice == "1":
            print("Hello, world!")
            record(log, "hello_world", output="Hello, world!")
        elif choice == "2":
            if __package__:
                from .config import INTAKE_MODEL
                from .step1_intake.intake import run
            else:
                from config import INTAKE_MODEL
                from intake import run

            run(INTAKE_MODEL, log=log)
        elif choice == "3":
            if __package__:
                from .step3_adversarial.adversarial import run
                from .config import INTAKE_MODEL
            else:
                from adversarial import run
                from config import INTAKE_MODEL

            run(INTAKE_MODEL, log=log)
        else:
            print("Choix invalide.")
            record(log, "menu", output="Choix invalide.")
    except (EOFError, KeyboardInterrupt):
        record(log, "session", event="interrupted")
        print("\nSession terminée.")


if __name__ == "__main__":
    main()
