#!/usr/bin/env python3
"""Clear outputs from the two revision notebooks without changing their source."""

from pathlib import Path
import ast
import json


NAMES = (
    "01_Arabidopsis_MMseqs80_Components.ipynb",
    "02_Arabidopsis_HomologyCV5_Training.ipynb",
)


def main():
    repo = Path(__file__).resolve().parents[1]
    pending = []
    for name in NAMES:
        path = repo / "notebooks" / name
        notebook = json.loads(path.read_text(encoding="utf-8"))
        before = [(cell["cell_type"], "".join(cell.get("source", [])))
                  for cell in notebook["cells"]]
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell.get("source", [])), filename=f"{name}:cell{index}")
                cell["outputs"] = []
                cell["execution_count"] = None
                cell.get("metadata", {}).pop("execution", None)
        notebook.get("metadata", {}).pop("widgets", None)
        after = [(cell["cell_type"], "".join(cell.get("source", [])))
                 for cell in notebook["cells"]]
        if before != after:
            raise RuntimeError(f"Source changed unexpectedly: {name}")
        pending.append((path, json.dumps(notebook, ensure_ascii=True, indent=1) + "\n"))
    for path, content in pending:
        if path.read_text(encoding="utf-8") != content:
            temporary = path.with_suffix(".ipynb.tmp")
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(path)
            print("Cleared outputs:", path.name)
        else:
            print("Already clean:", path.name)


if __name__ == "__main__":
    main()
