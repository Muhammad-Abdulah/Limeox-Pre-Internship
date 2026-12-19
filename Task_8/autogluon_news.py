import time
from autogluon.tabular import TabularPredictor
from automl_common import get_data, split_arrays, save_report, SEED

TIME_BUDGET = 300  # seconds

def main():
    train, test, human, prep = get_data()
    Xtr, ytr, Xte, yte, Xhu, yhu = split_arrays(train, test, human)

    train_ag = train.copy()
    test_ag = test.copy()
    train_ag["category"] = train_ag["category"].astype(str)
    test_ag["category"] = test_ag["category"].astype(str)

    predictor = TabularPredictor(
        label="category",
        eval_metric="f1_macro",
        path="outputs/08_automl_experiments/autogluon/models",
        verbosity=2,
    )
    start = time.time()
    predictor.fit(
        train_ag,
        time_limit=TIME_BUDGET,
        presets="medium_quality",
        num_cpus=-1,
        excluded_model_types=["KNN", "NN_TORCH", "FASTAI"],
    )
    elapsed = time.time() - start
    pred_test = predictor.predict(Xte)
    pred_human = predictor.predict(Xhu) if Xhu is not None else None
    board = predictor.leaderboard(test_ag, silent=True)
    save_report("autogluon", yte, pred_test, elapsed, predictor.model_best,
                board, yhu, pred_human, None, prep)

if __name__ == "__main__":
    main()
