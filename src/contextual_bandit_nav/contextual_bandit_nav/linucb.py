import os
import pickle
import numpy as np


class LinUCBModel:
    """Online Linear Upper Confidence Bound model with pickle persistence."""

    def __init__(self, n_arms, n_features, alpha=1.3):
        self.n_arms = n_arms
        self.n_features = n_features
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.A = [np.identity(self.n_features) for _ in range(self.n_arms)]
        self.b = [np.zeros((self.n_features, 1)) for _ in range(self.n_arms)]

    def choose_action(self, x):
        scores = []
        for a in range(self.n_arms):
            a_inv = np.linalg.inv(self.A[a])
            theta = a_inv @ self.b[a]
            ucb = float((theta.T @ x) + self.alpha * np.sqrt(x.T @ a_inv @ x))
            scores.append(ucb)
        return int(np.argmax(scores))

    def update(self, action, x, reward):
        self.A[action] += x @ x.T
        self.b[action] += reward * x

    def save(self, model_path):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, 'wb') as f:
            pickle.dump({'A': self.A, 'b': self.b}, f)

    def load_if_compatible(self, model_path):
        if not os.path.exists(model_path):
            return False

        with open(model_path, 'rb') as f:
            saved = pickle.load(f)

        A = saved.get('A')
        b = saved.get('b')
        if (
            isinstance(A, list)
            and isinstance(b, list)
            and len(A) == self.n_arms
            and len(b) == self.n_arms
            and all(mat.shape == (self.n_features, self.n_features) for mat in A)
            and all(vec.shape == (self.n_features, 1) for vec in b)
        ):
            self.A = A
            self.b = b
            return True

        return False