import time
import pandas as pd
from pycaret.classification import setup, compare_models, predict_model
from automl_common import get_data, save_report, SEED

TIME_BUDGET_MINUTES = 5

def main():
    train, test, human, prep = get_data()
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    setup(
        data=train,
        test_data=test,
        target="category",
        session_id=SEED,
        preprocess=False,   # preprocessing already fitted on Stage 07 train rows only
        index=False,
        n_jobs=-1,
        fold=3,
        fold_strategy="stratifiedkfold",
        verbose=False,
        html=False,
        system_log=False,
    )

    start = time.time()
    top_models = compare_models(
        sort="F1",
        n_select=5,
        fold=3,
        turbo=True,
        errors="ignore",
        budget_time=TIME_BUDGET_MINUTES,
        verbose=False,
        exclude=["gpc", "svm", "rbfsvm", "mlp", "knn"],
    )
    elapsed = time.time() - start
    if not isinstance(top_models, list):
        top_models = [top_models]

    Xte = test.drop(columns="category")
    yte = test["category"].astype(str)
    Xhu = human.drop(columns="category") if human is not None else None
    yhu = human["category"].astype(str) if human is not None else None

    rows = []
    predictions = {}
    for model in top_models:
        name = type(model).__name__
        p = model.predict(Xte)
        predictions[name] = p
        rows.append({"model": name, "macro_f1_test": __import__("sklearn.metrics").metrics.f1_score(
            yte, p, average="macro", zero_division=0
        )})
    board = pd.DataFrame(rows).sort_values("macro_f1_test", ascending=False)
    best_name = board.iloc[0]["model"]
    best_model = next(m for m in top_models if type(m).__name__ == best_name)
    pred_human = best_model.predict(Xhu) if Xhu is not None else None

    save_report("pycaret", yte, predictions[best_name], elapsed, best_name,
                board, yhu, pred_human, best_model, prep)

if __name__ == "__main__":
    main()
