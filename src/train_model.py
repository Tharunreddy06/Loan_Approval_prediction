from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score
import joblib

def train_models(df):

    X = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
    y = df['Loan_Status']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "Gradient Boosting": GradientBoostingClassifier()
    }

    trained_models = {}
    best_model = None
    best_score = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model

        y_pred = model.predict(X_test)
        score = f1_score(y_test, y_pred)

        if score > best_score:
            best_score = score
            best_model = model

    joblib.dump(best_model, 'models/best_model.pkl')

    return trained_models, X_test, y_test, best_model