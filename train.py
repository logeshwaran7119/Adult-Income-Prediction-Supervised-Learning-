import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import joblib

# 1️⃣ Load the dataset
df = pd.read_csv(r"C:\Users\ELCOT\PycharmProjects\Adult income\data\adult.csv")
print("✅ Dataset loaded successfully.")
print("Initial shape:", df.shape)

# 2️⃣ Replace '?' with NaN and remove missing values
df = df.replace('?', pd.NA)
df = df.dropna()
print("After removing missing values:", df.shape)

# 3️⃣ Remove duplicates
df = df.drop_duplicates()
print("After removing duplicates:", df.shape)

# 4️⃣ Drop unnecessary columns
df.drop(['education.num', 'fnlwgt', 'race', 'native.country'], axis=1, inplace=True)
print("After dropping unwanted columns:", df.shape)

# 5️⃣ Encode target variable
df['income'] = df['income'].map({'>50K': 1, '<=50K': 0})

# 6️⃣ Label Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

# 7️⃣ Split features and target
features = df.drop('income', axis=1)
target = df['income']

# 8️⃣ Scale numerical features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# 9️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    features_scaled, target, test_size=0.2, random_state=42
)

# 🔟 Train XGBoost model
xgb_model = XGBClassifier(
    n_estimators=100,       # Number of trees
    learning_rate=0.1,      # Step size
    max_depth=6,            # Tree depth
    subsample=1.0,          # % of data per tree
    colsample_bytree=0.8,   # % of features per tree
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

xgb_model.fit(X_train, y_train)
print("✅ Model training completed!")

# 1️⃣1️⃣ Model prediction & accuracy
y_pred = xgb_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Model Accuracy: {accuracy:.4f}")

# 1️⃣2️⃣ Save model and scaler for deployment
joblib.dump(xgb_model, "xgb_income_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("✅ Model and Scaler saved successfully!")
