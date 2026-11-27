"""Session 3 practice: pickling data, custom objects, and ML models.

Run from this directory:
    python pickling_practice.py

Generated files are written to ./artifacts/.
"""

from pathlib import Path
import pickle

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from grade_tracker import GradeTracker


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def part1_pickle_basic_data():
    print("=" * 60)
    print("Part 1: pickling regular Python data structures")
    print("=" * 60)

    favorite_fruits = ["apple", "banana", "mango", "strawberry"]
    student_scores = {"Alice": 92, "Bob": 85, "Charlie": 78, "Diana": 95}
    complex_data = {
        "fruits": favorite_fruits,
        "scores": student_scores,
        "metrics": [1.2, 3.4, 5.6, 7.8],
        "active": True,
    }

    for name, obj in (
        ("fruits.pkl", favorite_fruits),
        ("scores.pkl", student_scores),
        ("complex_data.pkl", complex_data),
    ):
        with open(ARTIFACTS / name, "wb") as file:
            pickle.dump(obj, file)

    with open(ARTIFACTS / "fruits.pkl", "rb") as file:
        loaded_fruits = pickle.load(file)
    with open(ARTIFACTS / "scores.pkl", "rb") as file:
        loaded_scores = pickle.load(file)
    with open(ARTIFACTS / "complex_data.pkl", "rb") as file:
        loaded_complex_data = pickle.load(file)

    print("Saved: fruits.pkl, scores.pkl, complex_data.pkl")
    print("Loaded fruits:", loaded_fruits)
    print("Loaded scores:", loaded_scores)
    print("Loaded complex data:", loaded_complex_data)
    print("Round-trip check:", loaded_fruits == favorite_fruits)


def part2_pickle_custom_object():
    print()
    print("=" * 60)
    print("Part 2: pickling a custom object (GradeTracker)")
    print("=" * 60)

    course = GradeTracker("Introduction to Machine Learning")
    for name, grade in (
        ("Alice", 95),
        ("Bob", 87),
        ("Charlie", 91),
        ("Diana", 84),
        ("Eve", 78),
    ):
        course.add_grade(name, grade)

    print(course)
    print(f"Class average: {course.get_average():.1f}")
    print("Top student:", course.get_top_student())

    with open(ARTIFACTS / "ml_course_grades.pkl", "wb") as file:
        pickle.dump(course, file)

    with open(ARTIFACTS / "ml_course_grades.pkl", "rb") as file:
        loaded = pickle.load(file)

    print("\nLoaded object:", loaded)
    print("Last updated:", loaded.last_updated)
    print(f"Current class average: {loaded.get_average():.1f}")

    loaded.add_grade("Frank", 89)
    loaded.add_grade("Grace", 92)
    loaded.add_grade("Hannah", 79)
    print(
        f"Updated class average with {len(loaded.student_grades)} students: "
        f"{loaded.get_average():.1f}"
    )
    print("New top student:", loaded.get_top_student())

    with open(ARTIFACTS / "ml_course_grades_updated.pkl", "wb") as file:
        pickle.dump(loaded, file)
    print("Saved: ml_course_grades.pkl, ml_course_grades_updated.pkl")


def part3_pickle_linear_regression():
    print()
    print("=" * 60)
    print("Part 3: pickling a scikit-learn linear regression model")
    print("=" * 60)

    np.random.seed(42)
    study_hours = np.random.uniform(1, 25, 30).reshape(-1, 1)
    test_scores = 50 + 2 * study_hours + np.random.normal(0, 5, 30).reshape(-1, 1)

    model = LinearRegression()
    model.fit(study_hours, test_scores)
    print("Model trained")
    print(f"Coefficient: {model.coef_[0][0]:.2f} points per study hour")
    print(f"Intercept: {model.intercept_[0]:.2f}")

    predictions = model.predict(study_hours)
    print(f"Mean Squared Error: {mean_squared_error(test_scores, predictions):.2f}")
    print(f"R2 Score: {r2_score(test_scores, predictions):.2f}")

    plt.figure(figsize=(10, 6))
    plt.scatter(study_hours, test_scores, color="blue", label="Actual scores")
    plt.plot(study_hours, predictions, color="red", linewidth=2, label="Predicted scores")
    plt.xlabel("Study Hours per Week")
    plt.ylabel("Test Score")
    plt.title("Study Hours vs. Test Scores")
    plt.legend()
    plt.grid(True)
    plt.savefig(ARTIFACTS / "study_hours_model.png", dpi=150, bbox_inches="tight")
    plt.close()

    with open(ARTIFACTS / "study_hours_model.pkl", "wb") as file:
        pickle.dump(model, file)
    print("Saved: study_hours_model.pkl, study_hours_model.png")

    with open(ARTIFACTS / "study_hours_model.pkl", "rb") as file:
        loaded_model = pickle.load(file)

    new_study_hours = np.array([5, 10, 15, 20]).reshape(-1, 1)
    predicted_scores = loaded_model.predict(new_study_hours)
    print("\nStudy Hours | Predicted Score")
    print("-" * 30)
    for hours, score in zip(new_study_hours.flatten(), predicted_scores.flatten()):
        print(f"{hours:11.1f} | {score:.1f}")

    def predict_score(hours_studied):
        if hours_studied < 0:
            return "Invalid input: study hours cannot be negative"
        hours = np.array([[hours_studied]])
        return loaded_model.predict(hours)[0][0]

    print("\nPrediction function test:")
    for hours in (12.5, 7.8, 22):
        print(f"If a student studies for {hours} hours, predicted score: {predict_score(hours):.1f}")

    return model


def part4_joblib(model):
    print()
    print("=" * 60)
    print("Part 4: using joblib instead of pickle")
    print("=" * 60)

    joblib.dump(model, ARTIFACTS / "study_hours_model.joblib")
    loaded_model_joblib = joblib.load(ARTIFACTS / "study_hours_model.joblib")
    print("Saved and loaded: study_hours_model.joblib")

    test_hours = np.array([[17.5]])
    pickle_prediction = model.predict(test_hours)[0][0]
    joblib_prediction = loaded_model_joblib.predict(test_hours)[0][0]

    print(f"Prediction using the original model: {pickle_prediction:.1f}")
    print(f"Prediction using the joblib-loaded model: {joblib_prediction:.1f}")
    print(f"Same prediction: {pickle_prediction == joblib_prediction}")


def main():
    part1_pickle_basic_data()
    part2_pickle_custom_object()
    model = part3_pickle_linear_regression()
    part4_joblib(model)

    print()
    print("=" * 60)
    print("Done. Files in artifacts/:")
    for path in sorted(ARTIFACTS.iterdir()):
        print(f"  {path.name:35s} {path.stat().st_size:>8d} bytes")


if __name__ == "__main__":
    main()
