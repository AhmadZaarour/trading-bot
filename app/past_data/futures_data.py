if __package__:
    from .download import main
else:
    from download import main


if __name__ == "__main__":
    main("futures")
