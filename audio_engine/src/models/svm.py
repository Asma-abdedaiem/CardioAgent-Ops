from sklearn.svm import SVC

def get_model():
    return SVC(kernel="rbf", C=1.0, random_state=42)