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

    def choose_recovery_action(self, x, front, left, right, alpha_override=None):
        alpha = self.alpha if alpha_override is None else alpha_override
        scores = []
        for a in range(self.n_arms):
            a_inv = np.linalg.inv(self.A[a])
            theta = a_inv @ self.b[a]
            ucb = float((theta.T @ x) + alpha * np.sqrt(x.T @ a_inv @ x))

            # Geometry-aware tie-breakers for post-obstacle recovery
            if a == 2:      # Turn Left
                ucb += 0.6 if left > right + 0.05 else -0.2
            elif a == 3:    # Turn Right
                ucb += 0.6 if right > left + 0.05 else -0.2
            elif a == 1:    # Slow Forward
                ucb += 0.4 if 0.40 <= front < 0.90 else -0.4
            elif a == 4:    # Reverse + Pivot
                ucb += 0.8 if (front < 0.30 and min(left, right) < 0.30) else -1.0
            elif a == 0:    # Fast Forward
                ucb -= 1.2 if front < 0.85 else 0.0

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