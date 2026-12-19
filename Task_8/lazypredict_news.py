import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 2))

import time
import pandas as pd
from lazypredict.Supervised import LazyClassifier
from automl_common import get_data, split_arrays, save_report, SEED

def main():
    train, test, human, prep = get_data()
    Xtr, ytr, Xte, yte, Xhu, yhu = split_arrays(train, test, human)

    # LazyPredict is a screening pass, so use a deterministic bounded sample.
    max_train, max_test = 4000, 3000
    if len(Xtr) > max_train:
        sampled = train.sample(max_train, random_state=SEED)
        Xtr, ytr = sampled.drop(columns="category"), sampled["category"].astype(str)
    if len(Xte) > max_test:
        sampled_test = test.sample(max_test, random_state=SEED)
        Xte, yte = sampled_test.drop(columns="category"), sampled_test["category"].astype(str)

    model = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None, random_state=SEED)
    start = time.time()
    leaderboard, fitted_models = model.fit(Xtr, Xte, ytr, yte)
    elapsed = time.time() - start

    leaderboard = leaderboard.reset_index().rename(columns={"index": "model"})
    from pathlib import Path
    lazy_out = Path("outputs/08_automl_experiments/lazypredict")
    lazy_out.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(lazy_out / "leaderboard.csv", index=False)
    best_name = str(leaderboard.iloc[0]["model"])
    best_model = fitted_models.get(best_name)

    # LazyPredict is for ranking; evaluate its top model on human rows when available.
    pred_test = best_model.predict(Xte) if best_model is not None else model.predict(Xte)
    pred_human = best_model.predict(Xhu) if best_model is not None and Xhu is not None else None
    save_report("lazypredict", yte, pred_test, elapsed, best_name, leaderboard,
                yhu, pred_human, best_model, prep)

if __name__ == "__main__":
    main()
