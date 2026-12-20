# OntoKG-Med

Code for the paper **"OntoKG-Med: An Ontology-Aware Knowledge Graph Framework for Rare Clinical Concept
Representation over MIMIC-IV"** (Panneerselvam and Sasikala E, SRM Institute of Science and Technology).

The code builds a MIMIC-IV knowledge graph (Admission -> Diagnosis) with and without an ICD hierarchy
(Diagnosis -> ICD category -> ICD block -> chapter), and compares embedding methods for link prediction and
orphan-code recovery, stratified by diagnosis-code frequency, under one matched protocol.

> **Data.** This repository contains **no MIMIC-IV data and nothing derived from it.** MIMIC-IV is credentialed
> data under the PhysioNet data use agreement. Get access at <https://physionet.org/content/mimiciv/> and do not
> commit or share any MIMIC file, including edge lists, embeddings or the `results*/` folders (the `.gitignore`
> excludes them).

## What is in this repository

| File | Purpose |
|---|---|
| `build_icd_hierarchy.py` | Builds the 4-level ICD hierarchy for every MIMIC diagnosis code. ICD-10-CM via the `simple-icd-10-cm` package; ICD-9-CM via the CMS General Equivalence Mappings (GEM). Writes the hierarchy CSVs and a coverage report. |
| `ontokg_common.py` | Data loading, frequency buckets, splits, negative sampling (uniform and frequency-matched), FastRP, Jaccard, metrics, orphan recovery. No torch. |
| `ontokg_models.py` | R-GCN (basis decomposition, DistMult), GraphSAGE-style single-relation model, order embeddings and matrix-factorisation control, rare-code reweighting. Needs torch. |
| `run_experiments.py` | Runs all methods under the matched protocol for the chosen seeds and writes `results_long.csv`. |
| `aggregate_results.py` | Turns `results_long.csv` into LaTeX tables and paired bootstrap tests. |
| `load_neo4j.py` | Optional: loads the same graph into a **new, empty** Neo4j database. It refuses to load into a database that already has Diagnosis or Admission nodes. |
| `examples/make_synthetic_data.py` | Creates a small random dataset in the expected formats so the code can be tried without MIMIC-IV. |

## Installation

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`torch` is only needed for the learned models; `neo4j` only for `load_neo4j.py`. Use `py` instead of `python` on
Windows if `python` is not on your PATH.

## Inputs you need to provide

* MIMIC-IV v3.1, `hosp/diagnoses_icd` and `hosp/d_icd_diagnoses` (`.csv` or `.csv.gz`).
* The CMS GEM file `2018_I9gem.txt` (ICD-9-CM to ICD-10-CM), e.g. from
  <https://ftp.cdc.gov/pub/health_statistics/nchs/publications/ICD10CM/2018/>. FY2018 is the last GEM release.

## Reproducing the paper's experiments

```bash
# 1. Hierarchy (ICD-9 mapped through GEM). Prints coverage: placed / unmapped codes, blocks, categories.
python build_icd_hierarchy.py --d-icd d_icd_diagnoses.csv.gz --gem 2018_I9gem.txt --out out_csv

# 2. Experiments: one fixed random sample of 50,000 admissions, one seed per call (about 2-3 hours each on
#    an 8-core CPU, no GPU needed). Results of different seeds accumulate in the same --out folder.
for SEED in 0 1 2; do
  python run_experiments.py --diagnoses-icd diagnoses_icd.csv --hierarchy out_csv/diagnosis_hierarchy.csv \
      --out results_50k --max-admissions 50000 --seeds 1 --seed-start $SEED \
      --steps 300 --order-steps 4000 --threads 8 \
      --methods popularity,fastrp_flat,fastrp_onto,sage_flat,rgcn_flat,rgcn_onto,rgcn_onto_rw,mf,order_onto
done

# 3. Tables and paired tests (LaTeX)
python aggregate_results.py --results results_50k --out tables.tex
```

PowerShell: put each command on one line (no `\`), and loop with `foreach ($s in 0,1,2) { ... --seed-start $s ... }`.

Runtime and memory grow with `--max-admissions`; the full 545k-admission table is not practical on a CPU-only
laptop. Use `--batch` and `--n-neg` to lower the cost per step. Repeating the same seed gives slightly different
numbers (differences up to about 0.003 AUC were observed), because multi-threaded sparse operations are not
bit-reproducible.

## Try it without MIMIC-IV (synthetic data, a few seconds)

```bash
python examples/make_synthetic_data.py --out examples/synthetic
python run_experiments.py --diagnoses-icd examples/synthetic/diagnoses_icd.csv \
    --hierarchy examples/synthetic/diagnosis_hierarchy.csv --out results_demo --seeds 2 \
    --methods popularity,jaccard,fastrp_flat,fastrp_onto --jaccard-max-pairs 2000
python aggregate_results.py --results results_demo --out tables_demo.tex
```

The synthetic data are random, so these numbers mean nothing; the demo only checks that the pipeline runs.
Add `rgcn_flat,rgcn_onto,mf,order_onto --steps 20` to the methods to exercise the torch models.

## Methods (`--methods`)

`popularity` (log training frequency; reference), `jaccard`, `fastrp_flat`, `fastrp_onto`, `sage_flat`,
`rgcn_flat`, `rgcn_onto`, `rgcn_onto_rw` (rare-code reweighted, `--alpha`), `mf` (non-negative matrix
factorisation control), `order_onto` (order embeddings with IS_A containment loss, `--lambda-order`).
`*_flat` use the graph without IS_A edges, `*_onto` the graph with them. All methods share the same splits,
negatives and frequency buckets.

## Evaluation protocol in short

* **Link prediction** on HAS_DIAGNOSIS edges, 70/10/20 split per seed; every code with two or more admissions keeps at
  least one training edge; codes with a single admission stay in the graph but cannot be evaluated.
* **Buckets** by admission count in the analysed sample: common (>= 50), moderate (5-49), rare (< 5).
* **Negatives:** uniform (overall AUC) and *frequency-matched* (same bucket as the positive; used for bucket-level
  AUC, because uniform negatives are on average more popular than a rare positive).
* **Orphan Node Recovery Rate @K:** does at least one of a rare code's top-K most cosine-similar *diagnosis* codes
  co-occur with it in a held-out admission? The `popularity` row is the reference; the popularity-adjusted version
  (ORR-nc) removes common codes from candidates and ground truth.
* Leakage-free training: supervision edges of a step are removed from that step's message-passing graph; evaluation
  uses training edges only.

## Notes and limitations

* Reported results use one fixed 50,000-admission sample and three seeds; see the paper's limitations section.
* ICD-9 codes enter the hierarchy through approximate GEM mappings for part of the codes; `diagnosis_hierarchy.csv`
  records `mapped_via` and `approximate` per code so this can be checked or ablated.
* `load_neo4j.py` creates a separate graph for exploration and does not change the experiments, which read the CSV files.

## License and citation

MIT License (see `LICENSE`). If you use this code, please cite the paper and `CITATION.cff`.
