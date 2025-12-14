import warnings
from sklearn.neighbors import KNeighborsClassifier

def train(X_train, y_train, **kwargs):
    """Train and return a KNN classifier. Accepts optional kwargs (e.g., n_neighbors)."""
    n_neighbors = int(kwargs.get('n_neighbors', 3))
    clf = KNeighborsClassifier(n_neighbors=n_neighbors)
    clf.fit(X_train, y_train)
    return clf
