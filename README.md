# TensorFlow / Deep Learning Tutorial Project

A clean, reusable project structure for learning TensorFlow and deep learning fundamentals. This project covers three main modules:

- **MODULE 0** – TensorFlow / DL fundamentals (tensors, tensor operations, NumPy interop)
- **MODULE 1** – Neural network regression (MAE/MSE, metrics, saving/loading models)
- **MODULE 2** – Neural network classification (binary + multi-class, softmax/sigmoid, evaluation, visualization)

## Getting Started

### Prerequisites

- Python 3.11 or higher
- pip (Python package manager)

### Setup

1. **Create a virtual environment** (choose one):

   **Using venv:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

   **Using conda:**
   ```bash
   conda create -n tf-tutorial python=3.11
   conda activate tf-tutorial
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run notebooks:**
   ```bash
   jupyter lab
   # or
   jupyter notebook
   ```
   Then open the notebooks in the `notebooks/` directory.

4. **Run example scripts** (optional):
   ```bash
   python scripts/run_regression.py
   python scripts/run_classification.py
   ```

## Project Structure

```
tensorflow-dl-tutorial/
├── notebooks/              # Jupyter notebooks for Colab/local use
│   ├── 00_tensor_basics.ipynb
│   ├── 01_regression.ipynb
│   └── 02_classification.ipynb
├── src/                    # Reusable Python modules
│   ├── data/               # Data loading and preprocessing utilities
│   ├── models/             # Model architectures (regression, classification)
│   └── training/           # Training loops, evaluation, plotting utilities
├── configs/                # Optional: hyperparameter configs (YAML/JSON)
├── tests/                  # Optional: basic smoke tests
├── scripts/                # Helper scripts for running models
├── .gitignore              # Python, notebooks, ML artifacts
├── requirements.txt        # Python dependencies
├── LICENSE                 # MIT License
└── README.md               # This file
```

## Pushing to GitHub

1. **Initialize git repository:**
   ```bash
   git init
   ```

2. **Add all files:**
   ```bash
   git add .
   ```

3. **Make initial commit:**
   ```bash
   git commit -m "Initial commit: TensorFlow tutorial project"
   ```

4. **Create a new repository on GitHub** (via web interface or GitHub CLI)

5. **Add remote and push:**
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git branch -M main
   git push -u origin main
   ```

## Usage in Google Colab

1. Upload the entire project to Google Drive or clone from GitHub
2. In Colab, mount Drive and navigate to the project directory
3. Install dependencies:
   ```python
   !pip install -r requirements.txt
   ```
4. Open and run notebooks from the `notebooks/` directory

## License

MIT License - see LICENSE file for details.

