import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score

warnings.filterwarnings('ignore', category=RuntimeWarning)

df = pd.read_csv("heart.csv")
cols_with_zero_errors = ['Cholesterol', 'RestingBP']
for col in cols_with_zero_errors:
    df[col] = df[col].replace(0, np.nan)

X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=40, stratify=y)

numeric_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
categorical_features = ['Sex', 'ChestPainType', 'FastingBS', 'RestingECG', 'ExerciseAngina', 'ST_Slope']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, solver='liblinear', C=0.01, class_weight='balanced'),
    "SVM (RBF)": SVC(kernel='rbf', probability=True, class_weight='balanced', C=0.5),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.03, scale_pos_weight=3, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight={0: 1, 1: 4}, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

print(f"{'Model Name':<20} | {'Acc (0.5)':<10} | {'Rec (0.5)':<10} | {'Acc (0.35)':<10} | {'Rec (0.35)':<10}")
print("-" * 75)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

best_recall = 0
final_model_name = ""

for i, (name, model) in enumerate(models.items()):
    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    pipe.fit(X_train, y_train)

    y_probs = pipe.predict_proba(X_test)[:, 1]

    y_pred_50 = (y_probs >= 0.50).astype(int)
    acc_50 = accuracy_score(y_test, y_pred_50)
    rec_50 = recall_score(y_test, y_pred_50)

    y_pred_35 = (y_probs >= 0.35).astype(int)
    acc_35 = accuracy_score(y_test, y_pred_35)
    rec_35 = recall_score(y_test, y_pred_35)

    print(f"{name:<20} | {acc_50:<10.1%} | {rec_50:<10.1%} | {acc_35:<10.1%} | {rec_35:<10.1%}")

    cm = confusion_matrix(y_test, y_pred_35)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='OrRd', cbar=False)
    axes[i].set_title(f"{name}\nRecall (Threshold 0.35): {rec_35:.1%}")
fig.delaxes(axes[5]) # Boş kalan 6. kutuyu siliyoruz
fig.tight_layout()
fig.savefig("Confusion_Matrices.png", bbox_inches='tight')

plt.figure(figsize=(10, 8))

numeric_df = df[numeric_features + ['HeartDisease']]
correlation = numeric_df.corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Sayısal Değişkenlerin Birbiriyle ve Hedefle İlişkisi")
plt.savefig("Sayısal Değişkenlerin Birbiriyle ve Hedefle İlişkisi.png")
plt.show()

performance_data = []
for name, model in models.items():
    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    pipe.fit(X_train, y_train)
    y_probs = pipe.predict_proba(X_test)[:, 1]

    performance_data.append([name, 'Accuracy', accuracy_score(y_test, (y_probs >= 0.5)), '0.50'])
    performance_data.append([name, 'Recall', recall_score(y_test, (y_probs >= 0.5)), '0.50'])
    performance_data.append([name, 'Accuracy', accuracy_score(y_test, (y_probs >= 0.35)), '0.35'])
    performance_data.append([name, 'Recall', recall_score(y_test, (y_probs >= 0.35)), '0.35'])

perf_df = pd.DataFrame(performance_data, columns=['Model', 'Metric', 'Score', 'Threshold'])

plt.figure(figsize=(14, 7))
sns.barplot(data=perf_df, x='Model', y='Score', hue='Metric', palette='muted')
plt.axhline(0.90, color='red', linestyle='--', label='Kritik Sınır %90')
plt.title("Modellerin Performans Kıyaslaması (Eşik: %50)")
plt.ylim(0.6, 1.0)
plt.legend(loc='lower right')
plt.savefig("Modellerin Performans Kıyaslaması (Eşik: %50).png")
plt.show()

rf_model = Pipeline(steps=[('preprocessor', preprocessor),
                           ('classifier', RandomForestClassifier(n_estimators=200, class_weight={0: 1, 1: 4}))])
rf_model.fit(X_train, y_train)

ohe_features = rf_model.named_steps['preprocessor'].named_transformers_['cat'].named_steps[
    'onehot'].get_feature_names_out(categorical_features)
all_feature_names = numeric_features + list(ohe_features)
importances = rf_model.named_steps['classifier'].feature_importances_

feature_imp_df = pd.DataFrame({'Feature': all_feature_names, 'Importance': importances}).sort_values(by='Importance',
                                                                                                     ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(data=feature_imp_df.head(10), x='Importance', y='Feature', hue='Feature', palette='magma', legend=False)
plt.title("Kalp Hastalığını Belirleyen En Önemli 10 Faktör")
plt.savefig("Kalp Hastalığını Belirleyen En Önemli 10 Faktör.png")
plt.show()

plt.figure(figsize=(10, 6))
sns.violinplot(data=df, x='HeartDisease', y='MaxHR', hue='HeartDisease', palette='Set2', legend=False)
plt.title("Hastalarda ve Sağlıklılarda Maksimum Kalp Hızı Dağılımı")
plt.xticks([0, 1], ['Sağlıklı', 'Hasta'])


plt.savefig("Hastalarda ve Sağlıklılarda Maksimum Kalp Hızı Dağılımı.png")
plt.show()