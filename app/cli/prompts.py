"""Terminal prompts shared by the menus."""


def choose(title, options, back="Back") -> int:
    print(f"\n=== {title} ===")
    for index, label in enumerate(options, 1):
        print(f"  {index}. {label}")
    print(f"  0. {back}")
    valid = {str(i) for i in range(len(options) + 1)}
    while True:
        answer = input("Choose > ").strip()
        if answer in valid:
            return int(answer)
        print(f"Enter a number from 0 to {len(options)}.")


def confirm(message):
    return input(f"{message} [y/N] ").strip().lower() in ("y", "yes")
