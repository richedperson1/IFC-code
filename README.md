# IFC Proxy Classifier

Production-oriented pipeline for classifying `IfcElementProxy` / `IfcBuildingElementProxy` elements into likely semantic IFC classes using a staged approach:

1. Deterministic rules
2. Supervised ML classification
3. Embedding-based kNN retrieval
4. LLM fallback for the hardest residual cases

The project is designed for IFC models that contain proxy elements which need to be mapped back to more specific building semantics such as `IfcWall`, `IfcDoor`, `IfcWindow`, `IfcSlab`, `IfcMember`, or `IfcFurnishingElement`.

## What This Project Does

The pipeline reads an IFC file directly, extracts a compact record for each proxy element, derives structured features, and classifies each proxy through multiple confidence-gated stages.

Each output row includes:

- `element_id`
- `name`
- `predicted_class`
- `confidence`
- `reason`
- `tier`

The `tier` field shows which stage produced the final answer: `rule`, `ml`, `knn`, `llm`, or `fallback`.

## Repository Layout

```text
.
|-- data/
|   `-- AdvancedProject.ifc
|-- models/
|   |-- ifc_lgbm.pkl
|   `-- embed_library.pkl
|-- reports/
|   `-- eval.json
|-- embedding_knn.py
|-- features.py
|-- llm_batch.py
|-- ml_classifier.py
|-- orchestrator.py
|-- parser.py
|-- requirements.txt
|-- rules.py
`-- train.py
```

## Pipeline Overview

### Stage 1: IFC parsing

`parser.py` opens the IFC file and extracts only proxy elements:

- `IfcElementProxy` for IFC4-style files
- `IfcBuildingElementProxy` for IFC2X3-style files

For each proxy, it collects:

- IDs and text fields
- property sets
- flattened property-set keys and values
- simple geometry ratios and dimensions
- elevation

### Stage 2: Feature extraction

`features.py` converts parsed records into model-ready features, including:

- keyword flags from text
- property-set presence flags
- property-set value flags
- geometry heuristics
- elevation buckets

### Stage 3: Rules

`rules.py` applies deterministic, high-confidence mappings when explicit semantic signals exist.

### Stage 4: ML classifier

`ml_classifier.py` loads a trained LightGBM model, or XGBoost if LightGBM is unavailable, and predicts unresolved cases.

### Stage 5: Embedding kNN

`embedding_knn.py` embeds unresolved proxy text and compares it to a reference library of labeled examples.

### Stage 6: LLM fallback

`llm_batch.py` sends only a small residual tail to Groq for final classification when enabled.

### Final fallback

If no stage resolves an element confidently, the pipeline returns `IfcBuildingElementProxy`.

## Requirements

- Python 3
- An activated virtual environment is recommended
- Native compatibility for `ifcopenshell`
- Optional model and library artifacts for full multi-stage inference
- Optional Groq API key for LLM fallback

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell activation is restricted, run Python directly from the environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Quick Start

### Run the default pipeline

From the repository root:

```powershell
python orchestrator.py
```

This uses the defaults defined in `orchestrator.py`:

- input IFC: `data/AdvancedProject.ifc`
- ML model: `models/ifc_lgbm.pkl`
- embedding library: `models/embed_library.pkl`
- output file: `output.csv`

If the trained model or embedding library is missing, the pipeline still runs and skips those stages automatically.

### Train or rebuild artifacts

To train using the default data layout:

```powershell
python train.py
```

This uses the defaults defined in `train.py`:

- training data root: `data/`
- ML output: `models/ifc_lgbm.pkl`
- embedding library output: `models/embed_library.pkl`
- evaluation report: `reports/eval.json`

## Using Custom Inputs

The current codebase is script-first for defaults and function-based for custom paths. If you want to run the classifier on a different IFC file or write results to JSON instead of CSV, use the Python API.

### Classify a custom IFC file

```python
from orchestrator import run_pipeline, save_results

results = run_pipeline(
    ifc_path="data/my_model.ifc",
    model_path="models/ifc_lgbm.pkl",
    library_path="models/embed_library.pkl",
    use_llm=False,
    verbose=True,
)

save_results(results, "results/my_model_predictions.json")
```

### Train with custom directories

```python
from train import run_training

run_training(
    ifc_dir="data/",
    model_path="models/ifc_lgbm.pkl",
    library_path="models/embed_library.pkl",
    report_path="reports/eval.json",
)
```

## Environment Variables

LLM fallback requires:

```text
GROQ_API_KEY
```

If `use_llm=True` and the LLM stage is reached without a valid API key, those records will fall back with an error reason captured in the output.

## Outputs

Typical generated artifacts:

- `output.csv` or a custom `.json` / `.csv` result file
- `models/ifc_lgbm.pkl`
- `models/embed_library.pkl`
- `reports/eval.json`

## Evaluation Notes

`train.py` evaluates the pipeline using grouped holdout logic based on normalized family-style names. This is intended to reduce leakage between near-duplicate elements.

Important limitations:

- Metrics can still be optimistic if the dataset is small
- A single-source IFC dataset is especially likely to overstate generalization
- The benchmark is derived from known IFC entity classes and used as proxy supervision

## Operational Notes

- The parser classifies only proxy elements, not every entity in the IFC model
- Geometry-heavy support entities such as faces, points, and loops are not classification targets
- The ML and kNN stages are optional at runtime if artifacts are unavailable
- The LLM stage is intentionally capped to a small percentage of total elements

## Example Result Schema

```json
[
  {
    "element_id": "02b4vxvtD5HBo2EeUI69y3",
    "name": "Example Proxy",
    "predicted_class": "IfcFurnishingElement",
    "confidence": 0.85,
    "reason": "Furniture/furnishing keyword",
    "tier": "rule"
  }
]
```

## Known Constraints

- `orchestrator.py` and `train.py` currently run default paths when executed as scripts
- Custom runtime paths are available through the Python functions rather than CLI flags
- LLM usage depends on Groq availability and credentials
- Some optional dependencies, such as `faiss-cpu`, improve performance but are not strictly required for basic execution

## Recommended Next Hardening Steps

- Add a real CLI to `orchestrator.py` and `train.py`
- Add automated tests for parsing, feature extraction, and output contracts
- Add structured logging configuration for batch runs
- Add artifact versioning for trained models and embedding libraries
- Add a `requirements-lock.txt` or equivalent pinned environment file

## License

Add your project license here if this repository is intended for redistribution or deployment.
