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

def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    congressional_voting_records = fetch_ucirepo(id=105) 
        
    X = congressional_voting_records.data.features.to_numpy()
    y = congressional_voting_records.data.targets.to_numpy().ravel()
    
    classes = np.unique(y)
    data = np.array([(row, c) for row, c in zip(X, y)], dtype=object)
    values = np.unique(X[X == X])

    return data, classes, values

def train_NBC(
    data: np.ndarray, 
    classes: np.ndarray, 
    values: np.ndarray,
    smoothing: float=1, 
    other_method: bool=False
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    cls_to_idx = { c:i for i, c in enumerate(classes) }
    ans_to_idx = { v:i for i, v in enumerate(values) }

    classes_cnt = np.zeros(len(classes))
    options = 2 if other_method else 3

    likelihood = np.full((len(classes), len(data[0, 0]), options), smoothing) # classes x votes x answers

    if other_method:
        rows = np.vstack(data[:,0])
        answer_counts = np.sum(rows[:, :, np.newaxis] == values, axis=0) # votes x answer
        common_votes = values[answer_counts.argmax(axis=1)]
    
    for row, c in data:
        class_i = cls_to_idx[c]
        classes_cnt[class_i] += 1

        for i, ans in enumerate(row):
            ans_i = ans_to_idx.get(common_votes[i] if other_method and ans != ans else ans, len(values))
            likelihood[class_i, i, ans_i] += 1

    prior = np.log(classes_cnt)
    likelihood = np.log(likelihood) - np.log(classes_cnt + options * smoothing)[:, np.newaxis, np.newaxis]

    return prior, likelihood, common_votes if other_method else None

def apply_NBC(
    prior: np.ndarray, 
    values: np.ndarray, 
    likelihood: np.ndarray, 
    data: np.ndarray, 
    common_votes: np.ndarray | None=None
) -> np.ndarray:
    ans_to_idx = { v:i for i, v in enumerate(values) }
    data_likelihood = np.empty((data.shape[0], likelihood.shape[0], likelihood.shape[1]))
    new_data = data.copy()
    
    if common_votes is not None:
        mask = new_data != new_data
        new_data[mask] = common_votes[np.where(mask)[1]]

    new_data = np.vectorize(lambda v: ans_to_idx.get(v, len(values)))(new_data)

    for ans in range(likelihood.shape[1]):
        data_likelihood[:, :, ans] = likelihood[:, ans, new_data[:, ans]].T

    return np.argmax(prior + data_likelihood.sum(axis=2), axis=1)

def eval_accuracy(
    data: np.ndarray, 
    classes: np.ndarray, 
    values: np.ndarray, 
    prior: np.ndarray, 
    likelihood: np.ndarray, 
    common_votes: np.ndarray | None=None
) -> float:
    data_feats = np.vstack(data[:, 0])
    result = apply_NBC(prior, values, likelihood, data_feats, common_votes)
    return np.mean(classes[result] == data[:, 1])

def run_experiment(
    train_data: np.ndarray, 
    test_data: np.ndarray, 
    classes: np.ndarray, 
    values: np.ndarray, 
    smoothing: float=1, 
    other_method: bool=False
) -> None:
    prior, likelihood, common_votes = train_NBC(train_data, classes, values, smoothing, other_method)

    accuracy = eval_accuracy(train_data, classes, values, prior, likelihood, common_votes)
    print("1. Train Set Accuracy:")
    print(f"\tAccuracy: {accuracy * 100:.2f}%\n")

    data_folds = fold10(train_data, classes)
    fold_accuracy = []
    print("10-Fold Cross-Validation Results:\n")

    for i, test_fold in enumerate(data_folds):
        train_fold = np.vstack(data_folds[:i] + data_folds[i+1:])
        fold_prior, fold_likelihood, fold_common_votes = train_NBC(train_fold, classes, values, smoothing, other_method)

        fold_accuracy.append(eval_accuracy(test_fold, classes, values, fold_prior, fold_likelihood, fold_common_votes))
        print(f"\tAccuracy Fold {i+1}: {fold_accuracy[-1] * 100:.2f}%")

    print(f"\n\tAverage Accuracy: {np.mean(fold_accuracy) * 100:.2f}%")
    print(f"\tStandard Deviation: {np.std(fold_accuracy, ddof=1) * 100:.2f}%\n")

    accuracy = eval_accuracy(test_data, classes, values, prior, likelihood, common_votes)
    print("2. Test Set Accuracy:")
    print(f"\tAccuracy: {accuracy * 100:.2f}%\n")

def main():
    user_input: bool = input() == "1"
    data, classes, values = load_data()
    train_data, test_data = split_dataset(data, classes)

    for i in range(5):
        print(f"---------------- Experiment: lambda = {i} ----------------")
        run_experiment(train_data, test_data, classes, values, i, user_input)

if __name__ == "__main__":
    main()
