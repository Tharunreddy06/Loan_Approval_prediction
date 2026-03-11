from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import pandas as pd

def evaluate_models(models, X_test, y_test):

    results = []

    for name, model in models.items():

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"\n{name}")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 Score: {f1:.4f}")

        results.append(f"{name} | Accuracy: {acc:.4f} | F1: {f1:.4f}")

        # confusion matrix only for best practical display
        cm = confusion_matrix(y_test, y_pred)
        pd.DataFrame(cm).to_csv('outputs/confusion_matrix.csv', index=False)

    # Save results
    with open('outputs/results.txt', 'w') as f:
        for line in results:
            f.write(line + '\n')