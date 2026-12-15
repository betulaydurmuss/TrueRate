import numpy as np
import pandas as pd

SEED = 42


def assign_split(df, label_col="label", val_frac=0.1, test_frac=0.1, seed=SEED):
    """Stratified train/val/test assignment, returned as a Series aligned with df."""
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index, dtype="object")
    for _, idx in df.groupby(label_col).groups.items():
        idx = np.array(idx)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_frac))
        n_val = int(round(len(idx) * val_frac))
        split.loc[idx[:n_test]] = "test"
        split.loc[idx[n_test:n_test + n_val]] = "val"
    return split
