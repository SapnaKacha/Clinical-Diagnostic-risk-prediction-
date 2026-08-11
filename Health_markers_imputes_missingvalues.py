import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import shap
import joblib

from Health_markers_drop_missingvalues import X_test, X_train 

df = pd.read_csv('health_markers_dataset.csv') #dataframe with health markers dataset

print("Dataframe shape:", df.shape)
print("Dataframe columns:", df.columns)
print("Dataframe info:")
print(df.info())   

print("\nMissing values in each column:")
print(df.isnull().sum())

#separate features (x) and target variable (y)
X = df.drop(columns=['Condition'])  
y = df['Condition']  #target variable 


# encode categorical variables using LabelEncoder into numerical values
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# stratified train-test split (must split before imputing missing values to avoid data leakage) to maintain the distribution of the target variable in both sets 
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.20,
                                                     random_state=42, stratify=y_encoded)

# imputes missing values using median  strategy 
# fir imputers only on X-train and then transform both X-train and X-test to avoid data leakage
imputer = SimpleImputer(strategy='median')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)


# standerdize the numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)    
X_test_df = pd.DataFrame(X_test_scaled, columns=X.columns)   

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_df, y_train)

# Evaluation of the model on the test set
y_pred = model.predict(X_test_df)

print("n--- Model Evaluation ---")
print("Overall Model Accuracy:", f"{accuracy_score(y_test, y_pred) * 100:.2f} %\n") 
print("Detailed Classification report :")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_)) 

# Confusion Matrix Plot 
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
             xticklabels=label_encoder.classes_, 
             yticklabels=label_encoder.classes_)
plt.title('Diagnostic Classification Confusion Matrix')
plt.xlabel('Predicted Condition')
plt.ylabel('Actual Condition')
plt.tight_layout()
plt.show()

# Clinical feature importance using SHAP values
print("\n--- Clinical Feature Importance using SHAP values ---")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_df)

plt.figure(figsize=(20, 6)) # for multiclass classification, we can visualize the SHAP values for each class separately
shap.summary_plot(shap_values, X_test_df, class_names=label_encoder.classes_, show = False, plot_type='bar')
plt.title('Impact of Diagnostic Biomarkers on Disease Risk Prediction', fontsize=12)
plt.xlabel('Mean  |SHAP value| (Average impact on model output)')
plt.tight_layout()
plt.show()

# Save pipeline artifacts
joblib.dump(model, 'rf_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(imputer, 'imputer.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')
print("\nModel artifacts saved successfully!")