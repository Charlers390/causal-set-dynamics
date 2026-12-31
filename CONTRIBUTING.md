# Adding a study

Use a short form of the manuscript title under `studies/`. Use lowercase ASCII words separated by hyphens and keep the name stable when the manuscript changes order or venue.

1. Give the full manuscript title in the study README. Document the command from the repository root, numerical assumptions, expected outputs, limitations and citation.
2. Put source files in `code/` and versioned numerical inputs or comparison results in `reference/`. Include the source commit and applicable license for imported material. Keep manuscripts, generated figures and temporary runs outside version control.
3. For a figure study, add a [manifest](studies/curvature-locking/figures.json) mapping each Python filename to its PDF and JSON filenames. The program writes its PDF to the sibling `figures/` directory and JSON beside the program. For a certificate study, supply [a runner](studies/bdg-variance-clt/code/reproduce.py) accepting `--mode fast` and `--mode full`. The root runner detects either convention.
4. Add the short title to the [index](README.md), declare dependencies and include tests. Keep shared calculations in `scripts/` and cross-study regressions in `tests/`.
5. Run `python tests/verify_layout.py`, `python reproduce.py --list` and the new study's full command. Compare regenerated data with the references and explain any changes. Cite an archive only for material it actually contains.
