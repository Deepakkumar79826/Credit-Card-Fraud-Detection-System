from pathlib import Path


def print_section(title: str) -> None:
    """Print formatted terminal section title."""
    print("\n" + "=" * 60)
    print(title.upper())
    print("=" * 60)


def list_generated_files(folder: Path) -> None:
    """Print generated files inside a folder."""
    if not folder.exists():
        return
    print(f"\nGenerated files in {folder}:")
    for item in sorted(folder.iterdir()):
        if item.is_file() and item.name != ".gitkeep":
            print("-", item.name)
