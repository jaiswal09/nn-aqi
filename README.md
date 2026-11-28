# Beijing PM2.5 Neural Network Prediction

This project adapts the `MLPRegressor` neural network regression workflow from `neural_network_example.ipynb` to predict hourly `PM2.5` air quality values for the Beijing dataset.

---

## 1. Files in This Folder (What to Keep)

### Must Keep (Inputs + Code to Re-run)
| File | Purpose |
| --- | --- |
| `beijing_train.csv` | Labeled training dataset (2013–2016, 403,776 rows, includes `PM2.5` target). Required to retrain the model. |
| `beijing_test.csv` | Unlabeled test dataset (Jan–Feb 2017, 16,728 rows, missing `PM2.5`). Required to generate predictions. |
| `beijing_neural_network.py` | Main Python script that preprocesses the data, evaluates a 20% validation split, retrains on all labeled rows, and writes the prediction files. |

### Keep for Submission / Results (Generated Outputs)
| File | Purpose |
| --- | --- |
| `submission.xlsx` | **Final submission file** (16,728 rows, 2 headerless columns: `REF_NO` and predicted `PM2.5`), matching the format of `sample_submission.csv.xlsx`. |
| `beijing_predictions.csv` | Human-readable CSV copy of the same predictions with `REF_NO,PM2.5` column headers. |

### Keep Only If Needed (Notebook / Reference)
| File | Purpose |
| --- | --- |
| `beijing_neural_network.ipynb` | Jupyter / Google Colab notebook version of `beijing_neural_network.py`. Keep if you prefer running cells interactively; otherwise `beijing_neural_network.py` alone is enough. |
| `neural_network_example.ipynb` | Your original reference notebook. Safe to remove or archive once you no longer need it. |
| `sample_submission.csv.xlsx` | Sample submission template showing expected columns and row order. Safe to archive once your submission is uploaded. |

> **Minimum files to keep to run everything again:** `beijing_train.csv`, `beijing_test.csv`, and `beijing_neural_network.py`.
> **Minimum file to keep if you only need the finished predictions:** `submission.xlsx` (or `beijing_predictions.csv`).

---

## 2. Requirements

- Python 3 (tested on Python 3.15.1)
- Required packages:
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `openpyxl` (required by pandas to write `.xlsx` files)

If running on a new machine, install dependencies with:

```bash
pip install numpy pandas scikit-learn openpyxl
```

---

## 3. How to Run

### Option A: Run from Terminal (Recommended)
Open a terminal in `C:\Users\ABCOM\Desktop\NN-P` (where the CSV files live) and run:

```bash
python beijing_neural_network.py
```

What happens when it runs:
1. Loads `beijing_train.csv` and drops the 8,475 rows where `PM2.5` is missing (leaving 395,301 labeled training rows).
2. Builds a preprocessing + `MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=42)` pipeline:
   - Numeric features (`year`, `month`, `day`, `hour`, `PM10`, `SO2`, `NO2`, `CO`, `O3`, `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`): median imputation + `StandardScaler`.
   - Categorical features (`wd`, `station`): most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
   - `REF_NO` is excluded from model features and preserved for output alignment.
3. Evaluates on a 20% hold-out validation split (`test_size=0.2, random_state=42`) and prints MSE, RMSE, and R² Score.
4. Retrains on 100% of the labeled training data, clips negative predictions at `0.0`, and writes `beijing_predictions.csv` and `submission.xlsx`.

> Expect training to take a few minutes because two neural networks are fit on ~316k and ~395k rows.

### Option B: Run as a Notebook (Jupyter / Google Colab)
1. Open `beijing_neural_network.ipynb` in JupyterLab, VS Code, or Google Colab.
2. Make sure `beijing_train.csv` and `beijing_test.csv` are in the same working directory (in Colab, upload both CSVs to `/content/` first).
3. Run all cells from top to bottom.

---

## 4. Expected Output

On the verified run in this workspace, the 20% validation split produced:
- **MSE:** `354.2346`
- **RMSE:** `18.8211`
- **R² Score:** `0.9426`

And the final files (`beijing_predictions.csv` and `submission.xlsx`) contain 16,728 predictions aligned row-for-row with `beijing_test.csv`.
