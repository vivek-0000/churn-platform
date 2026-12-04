"""Compare models with stratified CV, pick the best, explain with SHAP: python -m ml.train"""
import json, joblib, numpy as np, shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml.common import CAT, FEATURES, METRICS, MODEL, NUM, load_frame, shap_values

def run():
    df = load_frame()
    X, y = df[FEATURES], df["churned"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    MODELS = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = ["roc_auc", "average_precision", "precision", "recall", "f1"]
    results = {}
    for name, clf in MODELS.items():
        s = cross_validate(Pipeline([("pre", pre), ("clf", clf)]), Xtr, ytr, cv=cv, scoring=scores)
        results[name] = {k: round(float(s[f"test_{k}"].mean()), 4) for k in scores}
        print(name, results[name])

    best = max(results, key=lambda n: results[n]["roc_auc"])
    pipe = Pipeline([("pre", pre), ("clf", MODELS[best])]).fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]
    holdout = {"roc_auc": roc_auc_score(yte, p), "average_precision": average_precision_score(yte, p),
               "precision": precision_score(yte, p > .5), "recall": recall_score(yte, p > .5), "f1": f1_score(yte, p > .5)}

    names = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
    bg = pipe.named_steps["pre"].transform(Xtr.sample(200, random_state=1))
    explainer = shap.Explainer(pipe.named_steps["clf"], bg)
    sv = shap_values(explainer, pipe.named_steps["pre"].transform(Xte.iloc[:300]))
    importance = sorted(zip(names, np.abs(sv).mean(0).round(4).tolist()), key=lambda t: -t[1])[:12]

    joblib.dump({"pipeline": pipe, "background": bg, "names": names}, MODEL)
    json.dump({"best_model": best, "cv": results, "holdout": {k: round(float(v), 4) for k, v in holdout.items()},
               "importance": importance}, open(METRICS, "w"), indent=2)
    print(f"Best: {best}. Saved {MODEL} and {METRICS}")
    return {"rows": len(df), "best_model": best, "roc_auc": round(float(holdout["roc_auc"]), 4)}


if __name__ == "__main__":
    run()
