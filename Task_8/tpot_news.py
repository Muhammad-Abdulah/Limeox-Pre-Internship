import time
import pandas as pd
from tpot import TPOTClassifier
from automl_common import get_data, split_arrays, save_report, SEED

TIME_BUDGET_MINUTES = 5
MAX_TRAIN_ROWS = 30000

def main():
    train, test, human, prep = get_data()
    if len(train) > MAX_TRAIN_ROWS:
        train = train.sample(MAX_TRAIN_ROWS, random_state=SEED)

    Xtr, ytr, Xte, yte, Xhu, yhu = split_arrays(train, test, human)

    # TPOT 0.12.x API; use a bounded search and a small dense feature table.
    estimator = TPOTClassifier(
        generations=None,
        population_size=20,
        max_time_mins=TIME_BUDGET_MINUTES,
        max_eval_time_mins=1,
        scoring="f1_macro",
        cv=3,
        n_jobs=-1,
        random_state=SEED,
        verbosity=2,
        config_dict="TPOT light",
        disable_update_check=True,
    )
    start = time.time()
    estimator.fit(Xtr, ytr)
    elapsed = time.time() - start
    pred_test = estimator.predict(Xte)
    pred_human = estimator.predict(Xhu) if Xhu is not None else None

    save_report("tpot", yte, pred_test, elapsed,
                str(estimator.fitted_pipeline_), None, yhu, pred_human,
                estimator.fitted_pipeline_, prep)
    estimator.export("outputs/08_automl_experiments/tpot/best_pipeline.py")

if __name__ == "__main__":
    main()
