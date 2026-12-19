import time
import pandas as pd
from flaml import AutoML
from automl_common import get_data, split_arrays, save_report, SEED

TIME_BUDGET = 300  # seconds; increase if desired

def main():
    train, test, human, prep = get_data()
    Xtr, ytr, Xte, yte, Xhu, yhu = split_arrays(train, test, human)

    automl = AutoML()
    start = time.time()
    automl.fit(
        X_train=Xtr, y_train=ytr,
        task="classification", metric="macro_f1",
        time_budget=TIME_BUDGET, n_jobs=-1, seed=SEED,
        estimator_list=["lgbm", "rf", "extra_tree"],
        eval_method="holdout", verbose=0,
    )
    elapsed = time.time() - start
    pred_test = automl.predict(Xte)
    pred_human = automl.predict(Xhu) if Xhu is not None else None

    rows = []
    for estimator, loss in getattr(automl, "best_loss_per_estimator", {}).items():
        if loss is not None:
            rows.append({"model": estimator, "validation_macro_f1": 1 - float(loss)})
    board = pd.DataFrame(rows)
    save_report("flaml", yte, pred_test, elapsed, automl.best_estimator, board,
                yhu, pred_human, automl, prep)

if __name__ == "__main__":
    main()
