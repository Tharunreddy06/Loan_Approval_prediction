from src.data_preprocessing import preprocess_data
from src.feature_engineering import feature_engineering
from src.train_model import train_models
from src.evaluate_model import evaluate_models
from src.predict import predict_test , user_prediction
from src.feature_importance import show_feature_importance

train_df = preprocess_data('data/raw/train_data.csv', is_train=True)
train_df = feature_engineering(train_df, is_train=True)

models, X_test, y_test, best_model = train_models(train_df)

evaluate_models(models, X_test, y_test)

feature_names = train_df.drop(['Loan_ID', 'Loan_Status'], axis=1).columns
show_feature_importance(best_model, feature_names)

test_df = preprocess_data('data/raw/test_data.csv', is_train=False)
test_df = feature_engineering(test_df, is_train=False)

predict_test(test_df)
user_prediction()