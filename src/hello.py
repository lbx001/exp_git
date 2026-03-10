"""A simple Hello World script to demonstrate basic Python structure."""


def greet(name: str = "World") -> str:
    """Return a greeting message.

    Args:
        name: The name to greet. Defaults to "World".

    Returns:
        A greeting string.
    """
    return f"Hello, {name}!"


def main() -> None:
    """Entry point for the script."""
    print(greet())
    print(greet("open source"))


if __name__ == "__main__":
    main()
