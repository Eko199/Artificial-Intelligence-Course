from ucimlrepo import fetch_ucirepo
import numpy as np

def split_dataset(data: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_data = []
    test_data = []
    np.random.shuffle(data)

    for c in classes:
        rows = data[data[:, 1] == c]
        n = round(rows.shape[0] * 0.8)

        train_data.append(rows[:n])
        test_data.append(rows[n:])

    return np.vstack(train_data), np.vstack(test_data)

def fold10(data: np.ndarray, classes: np.ndarray) -> list[np.ndarray]:
    folds = [np.array_split(data[data[:, 1] == c], 10) for c in classes]
    return [np.vstack([fold[i] for fold in folds]) for i in range(10)]

def answer_to_idx(answer):
    if answer == 'n':
        return 0
    if answer == 'y':
        return 1
    return 2

def train_NBC(data: np.ndarray, cls_to_idx: dict) -> tuple[np.ndarray, np.ndarray]:
    classes_cnt = np.zeros(len(cls_to_idx))
    likelihood = np.ones((len(cls_to_idx), len(data[0, 0]), 3))
    
    for row, c in data:
        classes_cnt[cls_to_idx[c]] += 1

        for i, x in enumerate(row):
            likelihood[cls_to_idx[c], i, answer_to_idx(x)] += 1

    prior = np.log(classes_cnt)
    likelihood = np.log(likelihood) - np.log(classes_cnt + 3)[:, np.newaxis, np.newaxis]

    return prior, likelihood

def apply_NBC(prior: np.ndarray, likelihood: np.ndarray, data: np.ndarray):
    data_likelihood = np.empty((data.shape[0], likelihood.shape[0], likelihood.shape[1]))
    data = np.vectorize(answer_to_idx)(data)

    for ans in range(likelihood.shape[1]):
        data_likelihood[:, :, ans] = likelihood[:, ans, data[:, ans]].T

    return np.argmax(prior + data_likelihood.sum(axis=2), axis=1)

def eval_accuracy(data: np.ndarray, prior: np.ndarray, likelihood: np.ndarray) -> float:
    data_feats = np.vstack(data[:, 0])
    result = apply_NBC(prior, likelihood, data_feats)
    return np.mean(classes[result] == data[:, 1])

if __name__ == "__main__":
    congressional_voting_records = fetch_ucirepo(id=105) 
    
    X = congressional_voting_records.data.features.to_numpy()
    y = congressional_voting_records.data.targets.to_numpy().ravel()

    classes = np.unique(y)
    cls_to_idx = { c:i for i, c in enumerate(classes) }

    data = np.array([(row, c) for row, c in zip(X, y)], dtype=object)
    train_data, test_data = split_dataset(data, classes)

    prior, likelihood = train_NBC(train_data, cls_to_idx)

    accuracy = eval_accuracy(train_data, prior, likelihood)
    print("1. Train Set Accuracy:")
    print(f"\tAccuracy: {accuracy * 100:.2f}%\n")

    data_folds = fold10(train_data, classes)
    fold_accuracy = []
    print("2. 10-Fold Cross-Validation Results:\n")

    for i, fold in enumerate(data_folds):
        fold_prior, fold_likelihood = train_NBC(fold, cls_to_idx)
        test_fold = np.vstack(data_folds[:i] + data_folds[i+1:])

        fold_accuracy.append(eval_accuracy(test_fold, fold_prior, fold_likelihood))
        print(f"\tAccuracy Fold {i+1}: {fold_accuracy[-1] * 100:.2f}%")

    accuracy = eval_accuracy(test_data, prior, likelihood)
    print("2. Test Set Accuracy:")
    print(f"\tAccuracy: {accuracy * 100:.2f}%\n")
