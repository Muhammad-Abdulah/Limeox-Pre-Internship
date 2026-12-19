import time
import pandas as pd
from automl_common import get_data, split_arrays, save_report, SEED

TIME_BUDGET = 300  # seconds

def main():
    import h2o
    from h2o.automl import H2OAutoML

    train, test, human, prep = get_data()
    Xtr, ytr, Xte, yte, Xhu, yhu = split_arrays(train, test, human)

    train_h = train.copy()
    test_h = test.copy()
    train_h["category"] = train_h["category"].astype(str)
    test_h["category"] = test_h["category"].astype(str)
    train_h["category"] = train_h["category"].astype("category")
    test_h["category"] = test_h["category"].astype("category")

    h2o.init(nthreads=-1, max_mem_size="4G", verbose=False)
    h2o.no_progress()
    try:
        htr = h2o.H2OFrame(train_h)
        hte = h2o.H2OFrame(test_h)
        htr["category"] = htr["category"].asfactor()
        hte["category"] = hte["category"].asfactor()

        features = [c for c in train.columns if c != "category"]
        automl = H2OAutoML(
            max_runtime_secs=TIME_BUDGET,
            seed=SEED,
            exclude_algos=["DeepLearning", "StackedEnsemble"],
            sort_metric="mean_per_class_error",
        )
        start = time.time()
        automl.train(x=features, y="category", training_frame=htr)
        elapsed = time.time() - start

        pred_test = automl.leader.predict(hte)["predict"].as_data_frame()["predict"].astype(str).to_numpy()
        pred_human = None
        if Xhu is not None:
            human_h = human.copy()
            human_h["category"] = human_h["category"].astype(str).astype("category")
            hhu = h2o.H2OFrame(human_h)
            hhu["category"] = hhu["category"].asfactor()
            pred_human = automl.leader.predict(hhu)["predict"].as_data_frame()["predict"].astype(str).to_numpy()

        board = automl.leaderboard.as_data_frame()
        save_report("h2o", yte.to_numpy(), pred_test, elapsed, automl.leader.model_id,
                    board, yhu.to_numpy() if yhu is not None else None, pred_human,
                    None, prep)
    finally:
        h2o.cluster().shutdown(prompt=False)

if __name__ == "__main__":
    main()
