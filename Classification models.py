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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, matthews_corrcoef, precision_score, recall_score, f1_score, roc_auc_score
from collections import Counter
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import shap
import xgboost as xgb
import lightgbm as lgb 
from propy import CTD 
import joblib
import os


amino_acids = list('ACDEFGHIKLMNPQRSTVWY')

def calculate_aac(sequence):
    total_length = len(sequence)
    counts = Counter(sequence)
    aac = {aa: counts[aa] / total_length for aa in amino_acids}
    return aac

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
   
    if total_length < 2:
        return {dp: 0.0 for a1 in amino_acids for a2 in amino_acids for dp in [a1 + a2]}

    dipeptides = [sequence[i:i+2] for i in range(total_length - 1)]
    dipeptide_counts = Counter(dipeptides)
    
    all_dipeptides = [a1 + a2 for a1 in amino_acids for a2 in amino_acids]
    dipeptide_composition = {dp: dipeptide_counts.get(dp, 0) / (total_length - 1) for dp in all_dipeptides}
    
    return dipeptide_composition


def calculate_ctd(sequence):
    sequence = sequence.upper()
    ctd_descriptors = CTD.CalculateCTD(sequence)
    return ctd_descriptors


df = pd.read_csv('newdatasetAMP_10to50_forcalssification.csv')

aac_features = df['sequence'].apply(calculate_aac)
properties_features = df['sequence'].apply(calculate_properties)
dipeptide_features = df['sequence'].apply(calculate_dipeptide_composition)
ctd_features = df['sequence'].apply(calculate_ctd)


aac_df = pd.DataFrame(aac_features.tolist())
properties_df = pd.DataFrame(properties_features.tolist())
dipeptide_df = pd.DataFrame(dipeptide_features.tolist())
ctd_df = pd.DataFrame(ctd_features.tolist())


df_with_features = pd.concat([df, aac_df, properties_df, dipeptide_df, ctd_df], axis=1)

output_dir = 'C:/Users/ab/Desktop/for classification of the generted sequnces finla codes and data for making models-732025'
os.makedirs(output_dir, exist_ok=True)

aac_df.to_csv(os.path.join(output_dir, 'aac_features.csv'), index=False)
properties_df.to_csv(os.path.join(output_dir, 'properties_features.csv'), index=False)
dipeptide_df.to_csv(os.path.join(output_dir, 'dipeptide_features.csv'), index=False)
ctd_df.to_csv(os.path.join(output_dir, 'CTD_aac_features.csv'), index=False)
df_with_features.to_csv(os.path.join(output_dir, 'combined_features_with_ctd.csv'), index=False)

print("Features have been successfully saved to CSV files.")

X = df_with_features.drop(columns=['sequence', 'label'])
y = df_with_features['label'].apply(lambda x: 1 if x == 'AMP' else 0) 

classifiers = {
    'RandomForest': RandomForestClassifier(random_state=42),
    'KNeighbors': KNeighborsClassifier(),
    'GradientBoosting': GradientBoostingClassifier(random_state=42),
    'XGBoost': xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    'AdaBoost': AdaBoostClassifier(random_state=42),
    'LightGBM': lgb.LGBMClassifier(random_state=42)
}

param_grids = {
    'RandomForest': {
        'clf__n_estimators': [50, 100, 200],
        'clf__max_depth': [None, 5, 10, 20],
        'clf__min_samples_split': [2, 5, 10],
        'clf__min_samples_leaf': [1, 2, 5]
    },
    'KNeighbors': {
        'clf__n_neighbors': [3, 5, 7, 9],
        'clf__weights': ['uniform', 'distance'],
        'clf__metric': ['minkowski', 'manhattan']
    },
    'GradientBoosting': {
        'clf__n_estimators': [50, 100],
        'clf__learning_rate': [0.01, 0.05, 0.1],
        'clf__max_depth': [3, 5, 7, 10]
    },
    'XGBoost': {
        'clf__n_estimators': [30, 50],
        'clf__learning_rate': [0.01, 0.1],
        'clf__max_depth': [3, 5, 7]
    },
    'AdaBoost': {
        'clf__n_estimators':[50, 100, 150],
        'clf__learning_rate': [0.01, 0.05, 0.1]
    },
    'LightGBM': {
        'clf__n_estimators': [50, 100],
        'clf__learning_rate': [0.05, 0.1],
        'clf__num_leaves': [20, 30],
        'clf__max_depth': [5, 7],
        'clf__min_child_samples': [10, 20],
        'clf__lambda_l1': [0.0, 0.1, 1.0],
        'clf__lambda_l2': [0.0, 0.1, 1.0]
    },
}


pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier()) 
])


def evaluate_model(y_true, y_pred, y_prob):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0) 
    recall = recall_score(y_true, y_pred, zero_division=0)  
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc_score = roc_auc_score(y_true, y_prob)
    
    conf_matrix = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = conf_matrix.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0 
    mcc = matthews_corrcoef(y_true, y_pred)
    
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall (Sensitivity)': recall,
        'Specificity': specificity,
        'F1-Score': f1,
        'AUC': auc_score,
        'MCC' : mcc
    }


results_summary = []
all_roc_data = {} 
all_conf_matrices = {} 


skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)


for clf_name, clf in classifiers.items():
    print(f"Evaluating classifier: {clf_name}")

    pipeline.set_params(clf=clf)
    
    metrics_for_folds = {'Accuracy': [], 'Precision': [], 'Recall (Sensitivity)': [], 'Specificity': [], 'F1-Score': [], 'AUC': [], 'MCC': []}
    clf_roc_data = []
    clf_conf_matrices_raw = [] 
    
    best_model_for_clf = None
    best_metric_value_for_clf = -np.inf 

    for fold_idx, (train_index, test_index) in enumerate(skf.split(X, y)):
        X_train_fold, X_test_fold = X.iloc[train_index], X.iloc[test_index]
        y_train_fold, y_test_fold = y.iloc[train_index], y.iloc[test_index]
        
        grid_search = GridSearchCV(estimator=pipeline, param_grid=param_grids[clf_name], cv=skf, scoring='accuracy', n_jobs=1, verbose=0)
        grid_search.fit(X_train_fold, y_train_fold)
        
        current_best_model = grid_search.best_estimator_
        y_pred_fold = current_best_model.predict(X_test_fold)
        y_prob_fold = current_best_model.predict_proba(X_test_fold)[:, 1]
        
        metrics = evaluate_model(y_test_fold, y_pred_fold, y_prob_fold)
        for metric_name, value in metrics.items():
            metrics_for_folds[metric_name].append(value)
        
        fpr, tpr, _ = roc_curve(y_test_fold, y_prob_fold)
        roc_auc_fold = auc(fpr, tpr)
        clf_roc_data.append({'fpr': fpr, 'tpr': tpr, 'auc': roc_auc_fold})
        
        
        conf_matrix_fold = confusion_matrix(y_test_fold, y_pred_fold)
        clf_conf_matrices_raw.append(conf_matrix_fold)

        
        current_metric_value = np.mean(metrics_for_folds['Accuracy']) 
        if current_metric_value > best_metric_value_for_clf:
            best_metric_value_for_clf = current_metric_value
            best_model_for_clf = current_best_model
            
    all_roc_data[clf_name] = clf_roc_data
    all_conf_matrices[clf_name] = clf_conf_matrices_raw 

   
    save_directory = os.path.join(output_dir, "models")
    os.makedirs(save_directory, exist_ok=True)
    model_filename = os.path.join(save_directory, f"{clf_name}_best_model.pkl")
    joblib.dump(best_model_for_clf, model_filename)
    print(f"Best model for {clf_name} saved as {model_filename}")

   
    if isinstance(best_model_for_clf.named_steps['clf'], (RandomForestClassifier, GradientBoostingClassifier, xgb.XGBClassifier, lgb.LGBMClassifier)):
        try:
            explainer = shap.TreeExplainer(best_model_for_clf.named_steps['clf'])
            shap_values = explainer.shap_values(X_test_fold)

            if isinstance(shap_values, list) and len(shap_values) > 1:
                shap_values_to_plot = shap_values[1] 
            else:
                shap_values_to_plot = shap_values

            plt.figure(figsize=(10, 6))
            shap.summary_plot(
                shap_values_to_plot,
                X_test_fold,
                feature_names=X.columns,
                show=False 
            )
            plt.suptitle(f"SHAP Summary Plot for {clf_name}", fontsize=16)
            plt.subplots_adjust(top=0.9)
            shap_plot_filename = os.path.join(save_directory, f"shap_summary_{clf_name}.jpg")
            plt.savefig(shap_plot_filename, format='jpg', bbox_inches='tight')
            print(f"SHAP summary plot for {clf_name} saved as {shap_plot_filename}")
            plt.close() 
        except Exception as e:
            print(f"Error during SHAP analysis for {clf_name}: {e}")
    else:
        print(f"SHAP analysis is not directly supported for {clf_name} with TreeExplainer.")

    
    print(f"\n--- Mean Metrics for {clf_name} ---")
    clf_metrics_summary = {'Model': clf_name}
    for metric_name, values in metrics_for_folds.items():
        mean_val = np.mean(values)
        std_val = np.std(values)
        print(f"{metric_name}: {mean_val:.4f} ± {std_val:.4f}")
        clf_metrics_summary[f'{metric_name}_Mean'] = mean_val
        clf_metrics_summary[f'{metric_name}_Std'] = std_val
    results_summary.append(clf_metrics_summary)

results_summary_df = pd.DataFrame(results_summary)
results_summary_csv = os.path.join(output_dir, "best_model_metrics.csv")
results_summary_df.to_csv(results_summary_csv, index=False)
print(f"\nEvaluation metrics for all classifiers saved to {results_summary_csv}")

fig, axes = plt.subplots(1, 2, figsize=(18, 8)) 

axes[0].plot([0, 1], [0, 1], 'k--', lw=2, label='Chance')
axes[0].set_xlim([0.0, 1.0])
axes[0].set_ylim([0.0, 1.05])
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('Mean ROC Curves Across Folds')
axes[0].grid(linestyle='--', alpha=0.7)

mean_fpr = np.linspace(0, 1, 100) 

for clf_name, roc_datas in all_roc_data.items():
    tprs = []
    aucs = []
    for data in roc_datas:
        tprs.append(np.interp(mean_fpr, data['fpr'], data['tpr']))
        aucs.append(data['auc'])
    
    mean_tpr = np.mean(tprs, axis=0)
    std_tpr = np.std(tprs, axis=0)
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)
    
    
    axes[0].plot(mean_fpr, mean_tpr, 
                 label=f'{clf_name} (AUC = {mean_auc:.2f} ± {std_auc:.2f})', 
                 lw=2, alpha=.8)
    
    tprs_upper = np.minimum(mean_tpr + std_tpr, 1) 
    tprs_lower = np.maximum(mean_tpr - std_tpr, 0) 
    
    axes[0].fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=.2, 
                         label='_nolegend_' if clf_name != list(all_roc_data.keys())[0] else '± 1 std. dev. (TNR)') 
                                                                                        

axes[0].legend(loc='lower right', fontsize='small')



heatmap_data_for_plot = []
row_labels_for_plot = []

for clf_name, conf_matrices_list in all_conf_matrices.items():
    
    summed_conf_matrix = np.sum(conf_matrices_list, axis=0)
    total_samples_sum = np.sum(summed_conf_matrix) 
    normalized_conf_matrix = summed_conf_matrix / total_samples_sum if total_samples_sum > 0 else np.zeros((2,2))
    tn, fp, fn, tp = normalized_conf_matrix.ravel() 
    heatmap_data_for_plot.append([tn, fp, fn, tp])
    row_labels_for_plot.append(clf_name)

heatmap_df_final = pd.DataFrame(heatmap_data_for_plot, index=row_labels_for_plot, columns=['TN', 'FP', 'FN', 'TP'])

sns.heatmap(heatmap_df_final, annot=True, fmt=".2f", cmap="Blues", cbar=True, ax=axes[1])
axes[1].set_title('Mean Normalized Confusion Matrices')
axes[1].set_xlabel('Predicted (0=Non-AMP, 1=AMP)')
axes[1].set_ylabel('Classifier')
axes[1].set_yticks(np.arange(len(row_labels_for_plot)) + 0.5)
axes[1].set_yticklabels(row_labels_for_plot, rotation=0, va='center')
axes[1].tick_params(axis='y', length=0) 
axes[1].tick_params(axis='x', rotation=45)


plt.tight_layout() 
plt.show()

print("\nCombined ROC curve and mean normalized confusion matrix heatmap generated.")