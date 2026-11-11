"""Per-stage orchestration modules.

Each stage imports its Lexsi tool lazily (inside functions) so the module is
importable without that tool installed, and runs as a script inside the tool's
own venv/Colab runtime. Notebooks stay thin and call these.
"""
