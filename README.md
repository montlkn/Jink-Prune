# Jink Landmark Pruner Project Guide

## Project Overview and Goals

### Elevator Pitch for the Jink App
Jink is an innovative mobile app that turns urban exploration into an interactive experience. Imagine walking down a NYC street, pointing your camera at a building, and instantly getting info on "What is that?"—complete with hidden histories, architectural details, and tailored walking tours. The app combines visual search (camera-based recognition) with exploratory guides to reveal landmarks right in front of you.

### Project Goals
This project focuses on the backend data pruning pipeline for Jink. We start with a large NYC landmarks dataset (~36,000 entries from https://data.cityofnewyork.us/Housing-Development/Individual-Landmark-and-Historic-District-Building/7mgd-s57w) integrated with PLUTO (building heights/areas) and streets data. The goal is to prune this down to 500-1,000 "wow-factor" buildings: visually striking, historically interesting landmarks like skyscrapers, churches, theaters, and surprises—while removing bloat like boring rowhouses.

Key objectives:
- **Prune Bloat**: Filter out uninteresting buildings (e.g., low-height residential) using rules and machine learning (ML).
- **Score for Engagement**: Rank buildings by visual impact, contextual surprise, architectural merit, accessibility, and storytelling potential—tailored for walking tours.
- **Ensure Diversity**: Use clustering to spread selections across neighborhoods/boroughs and eras.
- **Data-Driven**: Blend hardcoded rules (for interpretability) with ML (e.g., XGBoost) trained on proxies like Wikipedia views or human labels.
- **Output**: A cleaned CSV/GeoJSON file ready for the app's database (e.g., for camera queries or route generation).
- **Extensibility**: Modular code for adding features like visual embeddings (for camera matching) or scaling to other cities.

This is a geospatial ML pipeline: we use Python for data processing, GeoPandas for maps/locations, scikit-learn/XGBoost for scoring, and tools like DBSCAN for clustering.

### Target Audience for This Guide
This README is for any coder, from newbies to pros. If you're new (e.g., basic Python knowledge but no ML/geospatial experience), follow the steps sequentially—I'll explain terms and commands. Pros can skim for structure.

## File Structure
Organize your project in a directory called `jink-pruner`. Here's the exact layout—create these folders and files manually or via commands below.

```
jink-pruner/
├── src/                      # Core Python code (the "source" folder)
│   ├── __init__.py           # Makes src a package (empty file)
│   ├── config.py             # Loads YAML configs (e.g., paths, weights)
│   ├── data_loader.py        # Loads/cleaning data (landmarks + PLUTO + streets)
│   ├── feature_engineer.py   # Creates features (e.g., surprise scores)
│   ├── scorer.py             # Rule-based + ML scoring
│   ├── ml_model.py           # Trains/predicts with XGBoost or IsolationForest
│   ├── selector.py           # Selects top buildings with diversity (DBSCAN/MMR)
│   ├── validator.py          # Metrics, tests, visualizations
│   └── main.py               # Entry point: runs the full pipeline
├── configs/                  # Configuration files
│   └── default.yaml          # Default settings (paths, filters, ML params)
├── tests/                    # Unit/integration tests
│   ├── __init__.py           # Empty
│   └── test_data_loader.py   # Example test file (add more)
├── data/                     # Data storage (add to .gitignore for large files)
│   ├── raw/                  # Input files (download manually)
│   │   ├── Individual_Landmark_and_Historic_District_Building_Database_20250918.csv  # Landmarks CSV
│   │   ├── nyc_mappluto_25v2_1_shp/  # PLUTO shapefiles (folder)
│   │   └── Centerline_20250919/      # Streets shapefiles (folder)
│   └── processed/            # Outputs
│       └── walk_optimized_landmarks.csv  # Pruned results
├── requirements.txt          # List of Python packages
├── README.md                 # This file
├── .gitignore                # Files to ignore in Git (e.g., data/raw/*)
└── Dockerfile                # (Optional) For containerizing the app
```

### How to Create This Structure
As a newbie:
1. Open a terminal (Command Prompt on Windows, Terminal on Mac/Linux).
2. Create the root folder: `mkdir jink-pruner` then `cd jink-pruner`.
3. Create subfolders: `mkdir src configs tests data data/raw data/processed`.
4. Create empty files: Use `touch src/__init__.py` (Mac/Linux) or `type nul > src\__init__.py` (Windows).
5. Repeat for other .py files (e.g., `touch src/data_loader.py`).
6. Download data: Go to the NYC Open Data link, download the landmarks CSV, PLUTO shapefiles, and streets (Centerline) shapefiles. Unzip and place in `data/raw/`.

## Required Packages
We use Python libraries for data handling, geospatial ops, ML, and configs. Install via `pip`.

Copy this into `requirements.txt`:

```
pandas==2.2.2          # Data frames/tables
geopandas==0.14.4      # Geospatial data (maps, locations)
shapely==2.0.6         # Geometry ops
scikit-learn==1.5.1    # ML tools (scaling, clustering)
xgboost==2.1.1         # ML model for scoring
scipy==1.14.1          # Stats/math
matplotlib==3.9.2      # Plots for validation
pyyaml==6.0.2          # YAML config loading
pytest==8.3.2          # Testing
logging                # Built-in, no need to install
numpy==1.26.4          # Arrays/math (often comes with pandas)
```

### Installation Steps
1. Ensure Python 3.12+ is installed: Download from python.org. Check: `python --version`.
2. Create a virtual environment (isolates packages): `python -m venv venv`.
3. Activate: Windows: `venv\Scripts\activate`; Mac/Linux: `source venv/bin/activate`.
4. Install packages: `pip install -r requirements.txt`.
   - If errors (e.g., GeoPandas needs GDAL): On Windows, use wheels from christoph-gohlke.github.io; Mac: `brew install gdal`; Linux: `sudo apt install libgdal-dev`.
5. Deactivate when done: `deactivate`.

## Setup Instructions
1. **Version Control (Git)**: Track changes.
   - Install Git: git-scm.com.
   - In project dir: `git init`.
   - Create `.gitignore` with:
     ```
     venv/
     data/raw/*
     __pycache__/
     *.pyc
     ```
   - Commit: `git add .` then `git commit -m "Initial setup"`.

2. **Download Data**:
   - Landmarks: From the NYC link (CSV).
   - PLUTO: nyc.gov/site/planning/data-maps/open-data/dwn-pluto-mappluto.page (shapefiles).
   - Streets: data.cityofnewyork.us/Transportation/Centerline/7gh7-8vtn (shapefiles).
   Place in `data/raw/`.

3. **Configure**:
   - Edit `configs/default.yaml` (create as YAML file):
     ```yaml
     data_paths:
       landmarks: "data/raw/Individual_Landmark_and_Historic_District_Building_Database_20250918.csv"
       pluto: "data/raw/nyc_mappluto_25v2_1_shp/MapPLUTO.shp"
       streets: "data/raw/Centerline_20250919/geo_export_fe3701f9-f195-4fe9-af68-a9c79b1c8cda.shp"
     filters:
       min_floors: 5
       interesting_types: ["church", "theater", "museum", "library", "bank", "hotel", "skyscraper", "tower", "cathedral", "synagogue", "office"]
       significant_styles: ["art deco", "beaux", "gothic", "international", "moderne", "neoclassical", "classical", "renaissance"]
       max_year: 1980
     weights:
       visual_impact: 0.35
       contextual_surprise: 0.25
       architectural_merit: 0.20
       accessibility: 0.15
       storytelling: 0.05
     ml:
       model_type: "xgboost"
       n_estimators: 200
     output:
       n_buildings: 500
       file: "data/processed/walk_optimized_landmarks.csv"
     ```

## Step-by-Step Development Guide
Implement modules one by one. As a newbie, copy code snippets from our previous discussions (e.g., data_loader.py full code).

1. **config.py**: Simple YAML loader.
   ```python
   import yaml

   def load_config(path: str) -> dict:
       with open(path, 'r') as f:
           return yaml.safe_load(f)
   ```

2. **data_loader.py**: Use the full code from earlier. It loads, joins, filters.

3. **feature_engineer.py**: Use the full code. Adds features like surprise.

4. **scorer.py**: Compute rule-based scores, normalize.
   - Example: Weighted sum of features.

5. **ml_model.py**: Train XGBoost.
   - Start with unsupervised (IsolationForest) if no labels.

6. **selector.py**: DBSCAN + MMR for diversity.

7. **validator.py**: Plots, metrics (e.g., score std).

8. **main.py**: Ties it together.
   ```python
   from config import load_config
   from data_loader import main_loader
   # Import others...

   config = load_config('configs/default.yaml')
   gdf = main_loader(config, config['data_paths']['landmarks'], ...)  # Fill paths
   # Engineer, score, select, validate...
   ```

9. **tests/**: Example in test_data_loader.py.
   ```python
   import pytest
   from data_loader import load_landmarks

   def test_load():
       gdf = load_landmarks('path/to/test.csv')  # Mock small CSV
       assert len(gdf) > 0
   ```
   Run: `pytest`.

## How to Run
1. Activate venv.
2. `python src/main.py --config configs/default.yaml`.
3. Output: Check `data/processed/` for CSV.

## Testing and Validation
- Run pytest.
- Manually: Check top buildings include icons like Empire State.
- Metrics: Score spread, diversity (avg distance).

## Common Pitfalls for Newbies
- Indentation: Python is picky—use 4 spaces.
- Errors: Read them! E.g., "ModuleNotFound" means import wrong.
- Geospatial: If shapefiles fail, check paths/crs.
- ML: Start without training—use rules first.

## Next Steps
1. Implement data_loader + feature_engineer.
2. Run partial: Load data, print head.
3. Add labels: Manually label 100 buildings in a CSV for ML.
4. Expand: Integrate with app (e.g., FastAPI for API).

Questions? Search "Python [error]" or ask in forums like Stack Overflow. Good luck—this builds your skills step-by-step!