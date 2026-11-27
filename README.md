# Session 3 — Pickling of a Model

Practice for the Data Engineering course: saving and loading Python data,
custom objects, and a scikit-learn model with `pickle` and `joblib`.

**Author:** Peijie Yang (杨培杰) · **Student ID:** 26723824

Course material:
[`session-3/practice-pickling-of-a-model.md`](https://gitee.com/lundechen/data_engineering_master_2026_fall/blob/master/session-3/practice-pickling-of-a-model.md)

---

## What this repository contains

| File | Purpose |
|---|---|
| `pickling_practice.py` | Runs all four parts of the practice |
| `grade_tracker.py` | Custom `GradeTracker` class used in Part 2 |
| `requirements.txt` | Python dependencies |
| `artifacts/` | Generated `.pkl`, `.joblib`, and `.png` files |
| `run_log.txt` | Output of the final run |

### Generated artifacts

| File | Created by |
|---|---|
| `fruits.pkl` | Pickled Python list |
| `scores.pkl` | Pickled Python dictionary |
| `complex_data.pkl` | Pickled nested dictionary |
| `ml_course_grades.pkl` | Pickled `GradeTracker` object |
| `ml_course_grades_updated.pkl` | Pickled object after adding students |
| `study_hours_model.pkl` | Pickled scikit-learn `LinearRegression` model |
| `study_hours_model.joblib` | Same model saved with `joblib` |
| `study_hours_model.png` | Plot of study hours vs. test scores |

---

## How to run

```bash
pip install -r requirements.txt
python pickling_practice.py
```

The script recreates every file in `artifacts/` and prints the results to the
terminal.

### Results from the included run

- Linear regression: coefficient `1.71`, intercept `52.44`
- MSE `16.79`, R² `0.89`
- Pickle and joblib predictions are identical (`82.4` for 17.5 study hours)
- Pickle round-trip for the list: `True`

---

## What the practice demonstrates

1. **Basic pickling** — lists, dictionaries, and nested data can be written with
   `pickle.dump(..., file)` in binary mode and read back with `pickle.load(file)`.
2. **Custom objects** — a class instance keeps its attributes and methods after
   pickling, provided the class is importable when loading.
3. **ML models** — a trained scikit-learn model can be saved and reused without
   retraining.
4. **joblib** — a drop-in alternative that is often more efficient for NumPy-heavy
   models.

> **Security note:** only unpickle files from trusted sources. Unpickling can
> execute arbitrary Python code.

---

<sub>杨培杰 · 26723824 · Data Engineering · 2026</sub>
