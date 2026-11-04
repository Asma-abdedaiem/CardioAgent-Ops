from sklearn.tree import DecisionTreeClassifier

def get_model():
    return DecisionTreeClassifier(max_depth=10, random_state=42)