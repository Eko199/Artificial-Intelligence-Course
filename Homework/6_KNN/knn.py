from collections import Counter
import random
from typing import Any
from ucimlrepo import fetch_ucirepo, dotdict
import numpy as np

def split_data(n: int, part: float = 0.8) -> list[int]:
    random.seed(42)
    count = int(n * part)
    return random.sample(range(n), count)

def knn(data: np.ndarray, classes: np.ndarray, k: int, instance: np.ndarray) -> Any:
    is_one = instance.ndim == 1
    instance = np.atleast_2d(instance)

    distances: np.ndarray = np.linalg.norm(data[:, np.newaxis, :] - instance[np.newaxis, :, :], axis=2)
    best_ids: np.ndarray = distances.argsort(axis=0)[:k]
    result = np.array([Counter(classes[col]).most_common(1)[0][0] for col in best_ids.T])

    return result[0] if is_one else result

if __name__ == "__main__":
    iris: dotdict = fetch_ucirepo(id=53) 

    X = iris.data.features.to_numpy()
    y = iris.data.targets.to_numpy().ravel()
    size = len(X)

    train_ids = split_data(size)
    test_ids = list(set(range(size)) - set(train_ids))

    X_train, X_test = X[train_ids], X[test_ids]
    y_train, y_test = y[train_ids], y[test_ids]

    k = int(input())

    result = y_test == knn(X_train, y_train, k, X_test)
    accuracy = np.mean(result)

    print("3. Test Set Accuracy:")
    print(f"\tAccuracy: {accuracy * 100:.2f}%")