# Reproduction guide

## Published evidence

Use the commands in the [README](../README.md#reproduce) from the repository root. The plain Python verifier checks the released files and cross-references the 16 groups. The field sourceSha256 identifies the original private result, while SHA256SUMS covers the bytes of the released projections. Original ledgers, provider messages and licensed price panels remain private. Independent verification of those inputs requires access to the original sources.

| Step | Inputs | Output |
| --- | --- | --- |
| scripts/analyse.py | Sanitized groups, request metadata, archived L3 replay vectors | output/analysis |
| scripts/exhibits.py | Rebuilt analysis plus released universe and comparison data | output/exhibits |
| evolution.py | Published trials, admissions, replay series and lineage | 13 CSVs under output/ |
| scripts/plot.py | Published trials and admissions | study/paths.svg |
| verify.py --sqlite | Published CSVs | output/merged_results.sqlite with five tables and two views |

CSV comparison uses relative tolerance 1e-8 and absolute tolerance 1e-10. TeX exhibits are compared as text. The main study uses 5,000 synchronous moving-block draws. The extension uses 10,000 draws for paired comparisons. Each conditions on the observed candidate set. Neither procedure resamples new model runs.

## Compile the English and Chinese papers

The [English edition](../report/AlphaFinder_W1_W2_EN.pdf) and [Chinese edition](../report/AlphaFinder_W1_W2.pdf) cover the same 480 proposals. Each includes nine tables and two figures. The final three tables group all 61 holdout results by model so that both tasks can be compared on the same page.

Use a full TeX Live installation with XeLaTeX, latexmk, ctex and the fonts listed in [style.tex](../report/style.tex). Run the following commands from the repository root.

```sh
python3 scripts/preprint.py --check
cd report
latexmk -xelatex -outdir=build -halt-on-error AlphaFinder_W1_W2.tex
latexmk -xelatex -outdir=build -halt-on-error AlphaFinder_W1_W2_EN.tex
```

The PDFs appear in `report/build/`. PDF metadata may vary between builds. The standalone TeX archive includes the generated inputs, so only the last three commands are needed after unpacking it.

To regenerate the shared inputs for tables 2–9 and both figures from the published CSVs, run `python3 scripts/preprint.py` at the repository root. The two editions typeset the sample counts in table 1 directly. Check them against [universe.json](../data/universe.json). The 45 original archival exhibits are retained separately for reproduction checks.

## Optional market replay

Use a separate POSIX checkout with a licensed matching snapshot. Set ALPHAFINDER_CLEAN_DIR to a directory with us_equity_clean.duckdb and daily_clean_all.parquet. Verify the database views, watermarks, membership intervals, and fingerprints in [manifest.json](../records/manifest.json) before interpreting any comparison. The evaluator is pinned by [source-provenance.json](../protocol/source-provenance.json). The original workstation path in config.py was replaced by a portable default.

~~~sh
uv sync --locked --extra protocol --python 3.14
.venv/bin/python scripts/bedrock_factor_benchmark.py --validate-only --campaign var/benchmarks/check
.venv/bin/python scripts/universe.py
.venv/bin/python scripts/replay.py --cohort all
~~~

The first command after installation makes a local data snapshot and evaluates one historical W2 reference without calling a model. Check allMetricsMatch in reference_replay.json. A synthetic demo can exercise this path and should give different numbers. Use a fresh campaign directory for each snapshot. The last command checks the 61 admissions against archived L3 results and caches matching vectors in output/market-replay. Use a fresh output directory when switching datasets. The standard statistical pipeline always reads the published data/replay vectors.

## Optional new experiments

The benchmark runner lists its arguments with --help. A new campaign needs a local AWS profile and provider access. Billable requests require explicit --allow-paid-calls. A run may incur substantial charges. Model access and pricing can change. The default runner selects six labels and 10 rounds. The study uses --target-rounds 30 and the following explicit --models list.

~~~text
gpt6.3-astra gpt6.2-astra gpt6-astra fable5.2 fable5.1 opus5.5 kimi-k3.1-pro-highspeed haiku5.5
~~~

The two tasks use W1_MOMENTUM and W2_REVERSAL. The runner, continuation helper and shared evaluator support new campaigns. Continuation requires your own compatible private logs and ledger. The released projections omit these inputs. A fresh run cannot reconstruct sampling randomness, historic interruptions or the prior context. The scheduling test preserves the four-group accounting logic only. Keep new campaigns within ignored var/ directories because they can include full provider payloads.
