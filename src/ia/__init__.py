"""Point d’entrée du menu en ligne de commande."""


def main() -> None:
    print("1. print hello world")
    print("2. Intake Agent")
    print("3. Agents adversariaux")
    try:
        choice = input("Choix > ").strip()
        if choice == "1":
            print("Hello, world!")
        elif choice == "2":
            if __package__:
                from .config import INTAKE_MODEL
                from .intake import run
            else:
                from config import INTAKE_MODEL
                from intake import run

            run(INTAKE_MODEL)
        elif choice == "3":
            if __package__:
                from .adversarial import run
                from .config import INTAKE_MODEL
            else:
                from adversarial import run
                from config import INTAKE_MODEL

            run(INTAKE_MODEL)
        else:
            print("Choix invalide.")
    except (EOFError, KeyboardInterrupt):
        print("\nSession terminée.")


if __name__ == "__main__":
    main()
