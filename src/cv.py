import numpy as np

def time_block_splits(n_samples, n_splits=5, gap=0):
    """Expanding-window splits on time-ordered data (no shuffling).
    Fit scalers/PCA/imputers on the train part ONLY, inside each split."""
    fold = n_samples // (n_splits + 1)
    for k in range(1, n_splits + 1):
        train_end = fold * k
        test_start = train_end + gap
        test_end = min(test_start + fold, n_samples)
        yield np.arange(0, train_end), np.arange(test_start, test_end)


def group_fold_splits(folds):
    """Leave-one-day-group-out splits from the EDA `fold` column (whole days, never split).
    Yields (fold_id, train_idx, test_idx). Fit scalers/models on train_idx ONLY."""
    folds = np.asarray(folds)
    for f in sorted(np.unique(folds)):
        yield f, np.where(folds != f)[0], np.where(folds == f)[0]
