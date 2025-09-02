import pandas as pd
import os
from joblib import load
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, matthews_corrcoef
)
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, learning_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from collections import Counter
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import shap
import xgboost as xgb
import lightgbm as lgb  
from propy import CTD  
from sklearn.metrics import matthews_corrcoef
import joblib
import os
import os
import pandas as pd
from joblib import load  
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

amino_acids = list('ACDEFGHIKLMNPQRSTVWY')

def calculate_aac(sequence):
    total_length = len(sequence)
    counts = Counter(sequence)
    return {aa: counts[aa] / total_length for aa in amino_acids}

def calculate_properties(sequence):
    analyzed_seq = ProteinAnalysis(sequence)
    return {
        'Molecular_Weight': analyzed_seq.molecular_weight(),
        'Aromaticity': analyzed_seq.aromaticity(),
        'Instability_Index': analyzed_seq.instability_index(),
        'Isoelectric_Point': analyzed_seq.isoelectric_point(),
        'Hydrophobicity': analyzed_seq.gravy()
    }

def calculate_dipeptide_composition(sequence):
    total_length = len(sequence)
    dipeptides = [sequence[i:i+2] for i in range(total_length - 1)]
    dipeptide_counts = Counter(dipeptides)
    all_dipeptides = [a1 + a2 for a1 in amino_acids for a2 in amino_acids]
    return {dp: dipeptide_counts.get(dp, 0) / (total_length - 1) for dp in all_dipeptides}

def calculate_ctd(sequence):
    return CTD.CalculateCTD(sequence.upper())


df_generated = pd.read_csv('C:/Users/ab/Desktop/for classification of the generted sequnces finla codes and data for making models-732025/generated_sequences_physchem_length_conditioned.csv')


aac_df = pd.DataFrame(df_generated['sequence'].apply(calculate_aac).tolist())
properties_df = pd.DataFrame(df_generated['sequence'].apply(calculate_properties).tolist())
dipeptide_df = pd.DataFrame(df_generated['sequence'].apply(calculate_dipeptide_composition).tolist())
ctd_df = pd.DataFrame(df_generated['sequence'].apply(calculate_ctd).tolist())

df_with_features = pd.concat([df_generated, aac_df, properties_df, dipeptide_df, ctd_df], axis=1)

training_features = pd.read_csv('combined_features_with_ctd.csv')
feature_columns = training_features.columns.drop(['sequence', 'label'], errors='ignore')

df_with_features = df_with_features[feature_columns]

model = load('C:/Users/ab/Desktop/for classification of the generted sequnces finla codes and data for making models-732025/models/RandomForest_best_model.pkl')  # or KNN_best_model.pkl

probabilities = model.predict_proba(df_with_features)[:, 1]

df_with_features['AMP_probability'] = probabilities
df_with_features['AMP_class'] = df_with_features['AMP_probability'].apply(lambda x: 'AMP' if x > 0.5 else 'non-AMP')


print("\nPredicted AMP vs Non-AMP counts:")
print(df_with_features['AMP_class'].value_counts())

df_with_features.to_csv('C:/Users/ab/Desktop/classified_sequences_with_probabilities_condit.csv', index=False)

plt.figure(figsize=(8, 5))
sns.histplot(df_with_features['AMP_probability'], bins=30, kde=True, color='skyblue')
plt.title('Distribution of Predicted AMP Probabilities')
plt.xlabel('AMP Probability')
plt.ylabel('Frequency')
plt.axvline(0.5, color='red', linestyle='--', label='AMP Threshold (0.5)')
plt.legend()
plt.tight_layout()
plt.savefig('C:/Users/ab/Desktop/amp_probability_distribution.png')
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x='AMP_class', data=df_with_features, palette='pastel')
plt.title('Predicted AMP vs Non-AMP Count')
plt.xlabel('Predicted Class')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('C:/Users/ab/Desktop/amp_class_count_plot.png')
plt.show()