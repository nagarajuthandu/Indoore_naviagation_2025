from sklearn.ensemble import RandomForestClassifier

def train(X_train, y_train, **kwargs):
    """Train and return a RandomForest classifier. Accepts kwargs like n_estimators, max_depth."""
    n_estimators = int(kwargs.get('n_estimators', 100))
    max_depth = kwargs.get('max_depth')
    if max_depth is not None:
        max_depth = int(max_depth)
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    clf.fit(X_train, y_train)
    return clf
