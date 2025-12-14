from sklearn.svm import SVC

def train(X_train, y_train, **kwargs):
    """Train and return an SVM classifier. Accepts kwargs like C, kernel."""
    C = float(kwargs.get('C', 1.0))
    kernel = kwargs.get('kernel', 'rbf')
    clf = SVC(C=C, kernel=kernel, probability=True, random_state=42)
    clf.fit(X_train, y_train)
    return clf
