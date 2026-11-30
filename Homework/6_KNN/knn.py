from collections import Counter
import random
from typing import Any
from ucimlrepo import fetch_ucirepo, dotdict
import numpy as np

def split_data(classes: np.ndarray, part: float = 0.8) -> list[int]:
    uq_classes = set(classes)
    class_ids = ([i for i in range(len(classes)) if classes[i] == c] for c in uq_classes)

    random.seed(42)
    result = sum((random.sample(ids, int(len(ids) * part)) for ids in class_ids), [])
    random.shuffle(result)

    return result

def knn(data: np.ndarray, classes: np.ndarray, k: int, instance: np.ndarray) -> Any:
    is_one = instance.ndim == 1
    instance = np.atleast_2d(instance)

    distances: np.ndarray = np.linalg.norm(data[:, np.newaxis, :] - instance[np.newaxis, :, :], axis=2)
    best_ids: np.ndarray = distances.argsort(axis=0)[:k]
    result = np.array([Counter(classes[col]).most_common(1)[0][0] for col in best_ids.T])

    return result[0] if is_one else result

def eval_accuracy(train_data: np.ndarray, train_classes: np.ndarray, test_data: np.ndarray, test_classes: np.ndarray, k: int) -> float:
    result = knn(train_data, train_classes, k, test_data)
    return np.mean(test_classes == result)

if __name__ == "__main__":
    iris: dotdict = fetch_ucirepo(id=53) 

    X: np.ndarray = iris.data.features.to_numpy()
    y = iris.data.targets.to_numpy().ravel()

    train_ids = split_data(y)
    test_ids = list(set(range(len(X))) - set(train_ids))

    X_train_raw, X_test = X[train_ids], X[test_ids]
    y_train, y_test = y[train_ids], y[test_ids]

    # Min-Max scaling - so that big features don't dominate small ones
    max_cols = X_train_raw.max(axis=0)[np.newaxis, :]
    min_cols = X_train_raw.min(axis=0)[np.newaxis, :]

    X_train = (X_train_raw - min_cols) / (max_cols - min_cols)
    X_test = (X_test - min_cols) / (max_cols - min_cols)

    k = int(input())
    accuracy = eval_accuracy(X_train, y_train, X_train, y_train, k)

    print("1. Train Set Accuracy:")
    print(f"\tAccuracy: {accuracy * 100:.2f}%\n")

    Train_size = len(X_train)
    Val_size = Train_size // 10
    fold_accuracy = []
    print("2. 10-Fold Cross-Validation Results:\n")

    for i in range(10):
        val_ids = range(i * Val_size, (i + 1) * Val_size if i < 9 else Train_size)
        fold_ids = list(set(range(Train_size)) - set(val_ids))

        X_fold, X_val = X_train_raw[fold_ids], X_train_raw[val_ids]
        y_fold, y_val = y_train[fold_ids], y_train[val_ids]

        # Min-Max scaling - so that big features don't dominate small ones
        max_cols = X_fold.max(axis=0)[np.newaxis, :]
        min_cols = X_fold.min(axis=0)[np.newaxis, :]

        X_fold = (X_fold - min_cols) / (max_cols - min_cols)
        X_val = (X_val - min_cols) / (max_cols - min_cols)

        fold_accuracy.append(eval_accuracy(X_fold, y_fold, X_val, y_val, k))
        print(f"\tAccuracy Fold {i+1}: {fold_accuracy[-1] * 100:.2f}%")

    print(f"\n\tAverage Accuracy: {np.mean(fold_accuracy) * 100:.2f}%")
    print(f"\tStandard Deviation: {np.std(fold_accuracy, ddof=1) * 100:.2f}%\n")

    accuracy = eval_accuracy(X_train, y_train, X_test, y_test, k)
    print("3. Test Set Accuracy:")
    print(f"\tAccuracy: {accuracy * 100:.2f}%")