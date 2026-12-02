# Reproduction entry point

The complete original instructions are in [README.txt](README.txt). All required corpus arrays and all 70 saved checkpoints are included; no public model download is needed.

From this directory, in a fresh Python environment:

```bash
python -m pip install -r requirements.txt
python reproduce.py --mode all
```

The helper creates a separate `reproduction/` directory, relocates the frozen protocol's data paths, and runs verification, training, analysis, and report generation without replacing the original measurements. For the preparation-only path:

```bash
python reproduce.py --mode prepare --destination ./prepared_copy
```

To inspect the already measured result, open `initialization_study_report.html` or `analysis.json`; no computation is required. The summary describes the descriptive tolerance and the distinction between similar losses and identical functions.

This file is a packaging addition. The 284 recovered archive files retain their original bytes; see `SOURCE_ARCHIVE.json`.
