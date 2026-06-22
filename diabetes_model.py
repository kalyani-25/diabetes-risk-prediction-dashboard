"""
Project 3: Diabetes Risk Prediction -- Random Forest
Dataset: CDC BRFSS (simulated for demo)
Install: pip install scikit-learn pandas numpy matplotlib seaborn
Run: python diabetes_model.py
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
n = 8000

df = pd.DataFrame({
    'age':               np.random.randint(18, 80, n),
    'bmi':               np.round(np.random.normal(28, 6, n).clip(15, 55), 1),
    'blood_pressure':    np.random.randint(60, 130, n),
    'physical_activity': np.random.choice([0, 1], n, p=[0.45, 0.55]),
    'smoking':           np.random.choice([0, 1], n, p=[0.70, 0.30]),
    'hypertension':      np.random.choice([0, 1], n, p=[0.65, 0.35]),
    'diet_quality':      np.random.randint(1, 10, n),
    'family_history':    np.random.choice([0, 1], n, p=[0.75, 0.25]),
    'income_level':      np.random.randint(1, 8, n),
    'education':         np.random.randint(1, 6, n),
})

logit = (-5 + 0.04*df['age'] + 0.08*df['bmi'] + 0.02*df['blood_pressure']
         - 0.5*df['physical_activity'] + 0.3*df['smoking']
         + 0.7*df['hypertension'] - 0.1*df['diet_quality'] + 0.6*df['family_history'])
prob = 1 / (1 + np.exp(-logit))
df['diabetes'] = np.random.binomial(1, prob.clip(0.02, 0.95))

X = df.drop('diabetes', axis=1)
y = df['diabetes']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(
    n_estimators=200, max_depth=8, min_samples_split=20,
    class_weight='balanced', random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
y_pred = rf.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, y_pred)
cv  = cross_val_score(rf, X, y, cv=5, scoring='roc_auc')
print(f"AUC: {auc:.4f}  |  5-fold CV AUC: {cv.mean():.4f} +/- {cv.std():.4f}")
print(classification_report(y_test, (y_pred > 0.5).astype(int)))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Diabetes Prediction -- Random Forest Analysis', fontsize=14, fontweight='bold')

cm = confusion_matrix(y_test, (y_pred > 0.5).astype(int))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title(f'Confusion Matrix (AUC={auc:.2f})')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
axes[1].barh(fi.index, fi.values, color='#378ADD')
axes[1].set_title('Feature Importance')
axes[1].set_xlabel('Importance Score')

ages = [40, 50, 60, 70]
bmis = np.linspace(18, 45, 50)
line_colors = ['#1D9E75', '#EF9F27', '#E24B4A', '#7F77DD']
for age, color in zip(ages, line_colors):
    sample = pd.DataFrame({
        'age': [age]*50, 'bmi': bmis, 'blood_pressure': [80]*50,
        'physical_activity': [1]*50, 'smoking': [0]*50, 'hypertension': [0]*50,
        'diet_quality': [5]*50, 'family_history': [0]*50,
        'income_level': [4]*50, 'education': [3]*50,
    })
    risk = rf.predict_proba(sample)[:, 1]
    axes[2].plot(bmis, risk * 100, label=f'Age {age}', color=color)
axes[2].set_title('Predicted Risk by BMI & Age')
axes[2].set_xlabel('BMI')
axes[2].set_ylabel('Diabetes Risk %')
axes[2].legend()
axes[2].grid(alpha=0.3)
axes[2].axvline(30, color='gray', linestyle='--', alpha=0.5, label='BMI 30 threshold')

plt.tight_layout()
plt.savefig('diabetes_model.png', dpi=150, bbox_inches='tight')
print("Saved diabetes_model.png")
