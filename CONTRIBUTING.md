# Adding a study

Name each directory under `studies/` with the complete manuscript title. Preserve capitalization, spaces and punctuation. Render mathematical symbols in Unicode and use the same title in the README heading.

1. Give the full manuscript title in the study README. Document the command from the repository root, numerical assumptions, expected outputs, limitations and citation.
2. Put source files in `code/` and versioned numerical inputs or comparison results in `reference/`. Include the source commit and applicable license for imported material. Keep manuscripts, generated figures and temporary runs outside version control.
3. For a figure study, add a [manifest](studies/Curvature-Locking%20Identities%20and%20Noncompact%20SO%E2%81%BA%281%2C2%29%20Boost%20Infrared%E2%80%93Ultraviolet%20Mixing%20in%20Continuum-Averaged%20Four-Dimensional%20Causal%20Set%20Gravity/figures.json) mapping each Python filename to its PDF and JSON filenames. The program writes its PDF to the sibling `figures/` directory and JSON beside the program. For a certificate study, supply [a runner](studies/Unconditional%20Variance%20Bounds%20and%20Quantitative%20Central%20Limit%20Theorems%20for%20the%204D%20Smeared%20Benincasa%E2%80%93Dowker%E2%80%93Glaser%20Action/code/reproduce.py) accepting `--mode fast` and `--mode full`. The root runner detects either convention.
4. Add the complete title to the [index](README.md), declare dependencies and include tests. Keep shared calculations in `scripts/` and cross-study regressions in `tests/`.
5. Run `python tests/verify_layout.py`, `python reproduce.py --list` and the new study's full command. Compare regenerated data with the references and explain any changes. Cite an archive only for material it actually contains.
