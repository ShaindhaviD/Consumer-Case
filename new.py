import pandas as pd
import numpy as np
import re
import joblib
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv(r"D:\ML PROJECT CASE\cleaned_consumer_cases.csv")

# Preprocessing
def clean_text(text):
    text = re.sub(r'[^\w\s]', '', str(text).lower().strip())
    return text

df["Parties"] = df["Parties"].apply(clean_text)
df["Case in Brief"] = df["Case in Brief"].apply(clean_text)

# Combine features
df["combined_text"] = df["Parties"] + " " + df["Case in Brief"]

# Encode labels
le = LabelEncoder()
df["encoded_label"] = le.fit_transform(df["Outcome"])

# Vectorize text
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["combined_text"]).toarray()
y = df["encoded_label"]

# Handle imbalance using SMOTE
print("\U0001F4CA Before balancing:", Counter(y))
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
print("✅ After balancing:", Counter(y_resampled))

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# ---- RANDOM FOREST ----
print("\n🔍 Tuning Random Forest...")
rf_params = {
    "n_estimators": [100, 150, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}
rf = RandomForestClassifier(random_state=42)
rf_grid = GridSearchCV(rf, rf_params, cv=3, n_jobs=-1, verbose=1)
rf_grid.fit(X_train, y_train)
print("✅ Best RF Params:", rf_grid.best_params_)
rf_best = rf_grid.best_estimator_

# ---- LOGISTIC REGRESSION ----
print("\n🔍 Tuning Logistic Regression...")
lr_params = {
    "C": [0.01, 0.1, 1, 10],
    "penalty": ['l2'],
    "solver": ['saga']
}
lr = LogisticRegression(max_iter=1000)
lr_grid = GridSearchCV(lr, lr_params, cv=3, n_jobs=-1, verbose=1)
lr_grid.fit(X_train, y_train)
print("✅ Best LR Params:", lr_grid.best_params_)
lr_best = lr_grid.best_estimator_

# ---- NAIVE BAYES ----
print("\n🔍 Tuning Naive Bayes...")
nb_params = {
    "alpha": [0.1, 0.5, 1.0]
}
nb = MultinomialNB()
nb_grid = GridSearchCV(nb, nb_params, cv=3, n_jobs=-1, verbose=1)
nb_grid.fit(X_train, y_train)
print("✅ Best NB Params:", nb_grid.best_params_)
nb_best = nb_grid.best_estimator_

# ---- EVALUATE ----
def evaluate(model, name):
    y_pred = model.predict(X_test)
    print(f"\n🎯 {name} Classification Report:\n")
    print(classification_report(y_test, y_pred))
    print(f"✅ {name} Accuracy: {accuracy_score(y_test, y_pred):.4f}")

evaluate(rf_best, "Random Forest")
evaluate(lr_best, "Logistic Regression")
evaluate(nb_best, "Naive Bayes")

# --- Store Predictions & Accuracies ---
y_pred_rf = rf_best.predict(X_test)
y_pred_lr = lr_best.predict(X_test)
y_pred_nb = nb_best.predict(X_test)

accuracy_rf = accuracy_score(y_test, y_pred_rf)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
accuracy_nb = accuracy_score(y_test, y_pred_nb)

f1_rf = f1_score(y_test, y_pred_rf, average='macro')
f1_lr = f1_score(y_test, y_pred_lr, average='macro')
f1_nb = f1_score(y_test, y_pred_nb, average='macro')

# ---- SAVE BEST MODEL ----
joblib.dump(rf_best, "best_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(le, "label_encoder.pkl")
print("\n📦 Best Model, vectorizer & encoder saved!")

# ---- PREDICTION + TOP 3 SIMILAR CASES ----
print("\n📝 Enter your new case details for prediction:")
new_parties = input("Enter Parties: ")
new_case = input("Enter Case Brief: ")

new_combined = clean_text(new_parties) + " " + clean_text(new_case)
new_vect = vectorizer.transform([new_combined]).toarray()

model = joblib.load("best_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

pred = model.predict(new_vect)
pred_label = label_encoder.inverse_transform(pred)

print("\n🧠 Predicted Outcome:")
print("👉", pred_label[0])

# ---- Top 3 Similar Cases ----
print("\n🔍 Finding Top 3 Most Similar Past Cases...")
all_text_vectors = vectorizer.transform(df["combined_text"])
similarities = cosine_similarity(new_vect, all_text_vectors).flatten()
top_indices = similarities.argsort()[-3:][::-1]

print("\n📂 Top 3 Similar Cases:\n")
for idx, case_idx in enumerate(top_indices, start=1):
    print(f"{idx}. Case Summary: {df.iloc[case_idx]['Case in Brief']}")
    print(f"   Parties Involved: {df.iloc[case_idx]['Parties']}")
    print(f"   Previous Outcome: {df.iloc[case_idx]['Outcome']}")
    print(f"   Similarity Score: {similarities[case_idx]:.2f}\n")

# ---- Confusion Matrix for Naive Bayes ----
cm_nb = confusion_matrix(y_test, y_pred_nb)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_nb, display_labels=label_encoder.classes_)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - Naive Bayes")
plt.show()

# ---- Model Comparison Plot ----
models = ['Random Forest', 'Logistic Regression', 'Naive Bayes']
accuracies = [accuracy_rf, accuracy_lr, accuracy_nb]
f1_scores = [f1_rf, f1_lr, f1_nb]

x = range(len(models))
plt.figure(figsize=(10, 5))
plt.bar(x, accuracies, width=0.4, label='Accuracy', align='center', color='skyblue')
plt.bar([i + 0.4 for i in x], f1_scores, width=0.4, label='F1-score', align='center', color='lightcoral')
plt.xticks([i + 0.2 for i in x], models)
plt.ylabel("Score")
plt.title("Model Comparison - Accuracy vs F1-score")
plt.legend()
plt.tight_layout()
plt.show()
