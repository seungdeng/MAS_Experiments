"""Disabled: the user requires original source gold without relabeling."""
def apply():
    raise RuntimeError("Disabled by user instruction: do not relabel original gold.")

if __name__ == "__main__":
    raise SystemExit("Disabled by user instruction: original source labels must be preserved.")
