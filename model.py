"""Simple image classifier: colour + texture features with a Random Forest."""
import csv
import joblib
import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load(path):
    return Image.open(path).convert("RGB").resize((128, 128))

def features(path):
    img = load(path)
    hsv = np.asarray(img.convert("HSV"), float)
    colour, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(12, 4, 4), range=[(0, 256)] * 3)
    lbp = local_binary_pattern(np.asarray(img.convert("L")), 8, 1, "uniform")
    texture, _ = np.histogram(lbp, bins=10, range=(0, 10))
    return np.concatenate([colour.ravel() / colour.sum(), texture / texture.sum()])

def quality(path):
    """Return image-quality problems. Thresholds are heuristic."""
    g = np.asarray(load(path).convert("L"), float)
    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1])
    issues = []
    if g.mean() < 50: issues.append("dark")
    if g.mean() > 210: issues.append("overexposed")
    if lap.var() < 60: issues.append("blurred")
    return issues

def predict(path):
    m = joblib.load("model.joblib")
    return dict(zip(m.classes_, m.predict_proba([features(path)])[0].tolist()))

if __name__ == "__main__":
    rows = list(csv.DictReader(open("manifest.csv")))
    data = {s: [r for r in rows if r["split"] == s] for s in ("train", "test")}
    X = {s: np.array([features(r["path"]) for r in d]) for s, d in data.items()}
    y = {s: [r["label"] for r in d] for s, d in data.items()}
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42)
    m.fit(X["train"], y["train"])
    pred = m.predict(X["test"])
    print(f"Train {len(y['train'])}, test {len(y['test'])}")
    print(f"Test accuracy: {accuracy_score(y['test'], pred):.3f}")
    print(classification_report(y["test"], pred, digits=3))
    print("Confusion matrix, order", list(m.classes_))
    print(confusion_matrix(y["test"], pred))
    joblib.dump(m, "model.joblib")
