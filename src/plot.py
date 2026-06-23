import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import pickle



def plot_performance_by_prefix(results_df, metric='Macro_f1'):
    """
    Creates a line chart showing the performance of a metric 
    for each encoding as the prefix length increases.
    """
    plt.figure(figsize=(12, 6))
    
    # Style
    sns.set_style("whitegrid")
    
    # columns:: 'prefix', 'encoding' and the selected metric
    sns.linemarker = ["o", "s", "D", "v", "X"]
    plot = sns.lineplot(
        data=results_df, 
        x='prefix', 
        y=metric, 
        hue='encoding', 
        marker='o', 
        linewidth=2.5
    )
    
    plt.title(f'{metric} performance by Prefix Length and Encoding', fontsize=15)
    plt.xlabel('Prefix Length', fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.legend(title='Encoding Strategy', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Only natural numbers
    plt.xticks(sorted(results_df['prefix'].unique()))
    
    plt.tight_layout()
    plt.show()


def plot_test_set_performance(test_results_df, metric='Macro_F1', min_support=1):
    """
    Creates a line chart comparing the multi-encoding model ('Best_Overall') 
    and the Ensembles against the single-encoder baselines on the Test Set.
    
    Args:
        test_results_df (pd.DataFrame): Output from evaluate_test_set()
        metric (str): Metric to compute ('Macro_F1', 'Accuracy', 'Precision', 'Recall')
        min_support (int, optional): Minimum number of traces required to plot a prefix length. Defaults to 1.
    """
    
    prefix_counts = test_results_df['Prefix_Length'].value_counts()
    valid_prefixes = prefix_counts[prefix_counts >= min_support].index
    df_filtered = test_results_df[test_results_df['Prefix_Length'].isin(valid_prefixes)].copy()
    
    max_pl_plotted = df_filtered['Prefix_Length'].max()
    
    if min_support > 1:
        print(f"Filter applied: kept prefixes with at least {min_support} traces.")
    else:
        print("No filter applied: plotting all available prefixes (min_support=1).")
        
    print(f"Plot will show prefixes from 2 to {max_pl_plotted}.\n")

    pred_cols = [col for col in df_filtered.columns if col.startswith('Pred_')]
    models = [col.replace('Pred_', '') for col in pred_cols]
    
    records = []
    for pl, group in df_filtered.groupby('Prefix_Length'):
        y_true = group['True_Label'].astype(str)
        
        for model in models:
            y_pred = group[f'Pred_{model}'].astype(str)
            
            # --- LOGICA DELLE METRICHE AGGIORNATA ---
            m_lower = metric.lower()
            if m_lower == 'accuracy':
                score = accuracy_score(y_true, y_pred)
            elif m_lower == 'macro_f1':
                score = f1_score(y_true, y_pred, average='macro', zero_division=0)
            elif m_lower == 'precision':
                score = precision_score(y_true, y_pred, average='macro', zero_division=0)
            elif m_lower == 'recall':
                score = recall_score(y_true, y_pred, average='macro', zero_division=0)
            else:
                raise ValueError(f"Metric '{metric}' not supported. Use 'Accuracy', 'Macro_F1', 'Precision', or 'Recall'.")
                
            records.append({'Prefix Length': pl, 'Model': model, 'Score': score})
            
    df_plot = pd.DataFrame(records)
    
    plt.figure(figsize=(14, 7))
    sns.set_style("whitegrid")
    
    special_models = ['Best', 'Ensemble_Hard', 'Ensemble_Soft']
    df_base = df_plot[~df_plot['Model'].isin(special_models)]
    df_best = df_plot[df_plot['Model'] == 'Best']
    df_ens_hard = df_plot[df_plot['Model'] == 'Ensemble_Hard']
    df_ens_soft = df_plot[df_plot['Model'] == 'Ensemble_Soft']
    
    sns.lineplot(data=df_base, x='Prefix Length', y='Score', hue='Model', marker='o', linewidth=1.5, alpha=0.4)
    
    if not df_best.empty:
        plt.plot(df_best['Prefix Length'], df_best['Score'], label='Best', color='black', linewidth=2.5, linestyle='--', marker='D', markersize=6, zorder=10)
    if not df_ens_hard.empty:
        plt.plot(df_ens_hard['Prefix Length'], df_ens_hard['Score'], label='Ensemble (Hard Vote)', color='blue', linewidth=2.5, linestyle=':', marker='s', markersize=6, zorder=10)
    
    df_ens_soft = df_ens_soft.dropna(subset=['Score']) 
    if not df_ens_soft.empty:
        plt.plot(df_ens_soft['Prefix Length'], df_ens_soft['Score'], label='Ensemble (Soft Vote)', color='red', linewidth=2.5, linestyle='-.', marker='^', markersize=6, zorder=10)
    
    plt.title(f'Test Set Comparison: Top Strategies vs Baselines ({metric})', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Prefix Length (Number of Events)', fontsize=13, labelpad=10)
    plt.ylabel(metric, fontsize=13, labelpad=10)
    
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles, labels, title='Models', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=11)
    
    plt.xticks(sorted(df_plot['Prefix Length'].unique()))
    plt.tight_layout()
    plt.show()



def print_global_ranking(csv_path='saved_data/test_results/detailed_predictions.csv', metric='Macro_F1', min_support=1, fallback_soft_to_hard=False):
    """
    Calculates and prints the global ranking for all evaluated models.
    
    Args:
        csv_path (str): The path to the detailed predictions CSV file.
        metric (str): The metric to evaluate ('Macro_F1', 'Accuracy', 'Precision', 'Recall').
        min_support (int, optional): Minimum traces required. Defaults to 1.
    """
    
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    prefix_counts = df['Prefix_Length'].value_counts()
    valid_prefixes = prefix_counts[prefix_counts >= min_support].index
    df_filtered = df[df['Prefix_Length'].isin(valid_prefixes)].copy()
    
    max_pl = df_filtered['Prefix_Length'].max()

    # FALLBACK logic
    if fallback_soft_to_hard:
        # Safety check: 'Pred_Ensemble_Hard' exists
        if 'Pred_Ensemble_Hard' in df_filtered.columns:
            # Case 1: SOft column does not exists
            if 'Pred_Ensemble_Soft' not in df_filtered.columns:
                df_filtered['Pred_Ensemble_Soft'] = df_filtered['Pred_Ensemble_Hard']
            # Case 2: Soft column exists but wil null values
            else:
                df_filtered['Pred_Ensemble_Soft'] = df_filtered['Pred_Ensemble_Soft'].fillna(df_filtered['Pred_Ensemble_Hard'])
    
    if min_support > 1:
        print(f"Filtering applied: minimum support of {min_support} traces.")
    else:
        print("No filter applied: using all available prefixes (min_support=1).")
        
    print(f"Data included from Prefix 2 up to Prefix {max_pl}.")
    print(f"Total rows used for ranking: {len(df_filtered)} (out of {len(df)})\n")

    pred_cols = [col for col in df_filtered.columns if col.startswith('Pred_')]
    models = [col.replace('Pred_', '') for col in pred_cols]

    y_true_global = df_filtered['True_Label'].astype(str)

    print("="*60)
    if min_support > 1:
        print(f"🏆 GLOBAL {metric.upper()} RANKING (SUPPORT >= {min_support}) 🏆".center(60))
    else:
        print(f"🏆 GLOBAL {metric.upper()} RANKING (ALL DATA) 🏆".center(60))
    print("="*60)

    results = []
    for model in models:
        y_pred_global = df_filtered[f'Pred_{model}'].astype(str)
        
        # --- LOGICA DELLE METRICHE AGGIORNATA ---
        m_lower = metric.lower()
        if m_lower == 'accuracy':
            global_score = accuracy_score(y_true_global, y_pred_global)
        elif m_lower == 'macro_f1':
            global_score = f1_score(y_true_global, y_pred_global, average='macro', zero_division=0)
        elif m_lower == 'precision':
            global_score = precision_score(y_true_global, y_pred_global, average='macro', zero_division=0)
        elif m_lower == 'recall':
            global_score = recall_score(y_true_global, y_pred_global, average='macro', zero_division=0)
        else:
            raise ValueError(f"Metric '{metric}' not supported. Use 'Accuracy', 'Macro_F1', 'Precision', or 'Recall'.")
            
        col_name = f'Global_{metric}'
        results.append({'Model': model, col_name: global_score})

    df_ranking = pd.DataFrame(results).sort_values(by=f'Global_{metric}', ascending=False)
    df_ranking[f'Global_{metric}'] = df_ranking[f'Global_{metric}'].apply(lambda x: f"{x:.4f}")
    df_ranking.index = range(1, len(df_ranking) + 1)
    
    print(df_ranking)
    print("="*60 + "\n")



def plot_test_set_performance2(test_results_df, metric='Macro_F1', min_support=1, max_prefix_length=None):
    """
    Creates a line chart comparing the multi-encoding model ('Best_Overall') 
    and the Ensembles against the single-encoder baselines on the Test Set.
    
    Args:
        test_results_df (pd.DataFrame): Output from evaluate_test_set()
        metric (str): Metric to compute ('Macro_F1', 'Accuracy', 'Precision', 'Recall')
        min_support (int, optional): Minimum number of traces required to plot a prefix length. Defaults to 1.
        max_prefix_length (int, optional): Maximum prefix length to include in the plot. Defaults to None (plots all).
    """
    
    # Filter based on minimum support
    prefix_counts = test_results_df['Prefix_Length'].value_counts()
    valid_prefixes = prefix_counts[prefix_counts >= min_support].index
    df_filtered = test_results_df[test_results_df['Prefix_Length'].isin(valid_prefixes)].copy()
    
    # New filter: based on prefix length
    if max_prefix_length is not None:
        df_filtered = df_filtered[df_filtered['Prefix_Length'] <= max_prefix_length]
        
    # Security check
    if df_filtered.empty:
        print("[WARNING]: no plottable data with selected filters (min_support={} and max_prefix_length={}).".format(min_support, max_prefix_length))
        return

    max_pl_plotted = df_filtered['Prefix_Length'].max()
    min_pl_plotted = df_filtered['Prefix_Length'].min()
    
    if min_support > 1:
        print(f"Filter applied: kept prefixes with at least {min_support} traces.")
    else:
        print("No filter applied for min_support: keeping all available traces.")
        
    if max_prefix_length is not None:
        print(f"Filter applied: max prefix length set to {max_prefix_length}.")
        
    print(f"Plot will show prefixes from {min_pl_plotted} to {max_pl_plotted}.\n")

    pred_cols = [col for col in df_filtered.columns if col.startswith('Pred_')]
    models = [col.replace('Pred_', '') for col in pred_cols]
    
    records = []
    for pl, group in df_filtered.groupby('Prefix_Length'):
        y_true = group['True_Label'].astype(str)
        
        for model in models:
            y_pred = group[f'Pred_{model}'].astype(str)
            
            m_lower = metric.lower()
            if m_lower == 'accuracy':
                score = accuracy_score(y_true, y_pred)
            elif m_lower == 'macro_f1':
                score = f1_score(y_true, y_pred, average='macro', zero_division=0)
            elif m_lower == 'precision':
                score = precision_score(y_true, y_pred, average='macro', zero_division=0)
            elif m_lower == 'recall':
                score = recall_score(y_true, y_pred, average='macro', zero_division=0)
            else:
                raise ValueError(f"Metric '{metric}' not supported. Use 'Accuracy', 'Macro_F1', 'Precision', or 'Recall'.")
                
            records.append({'Prefix Length': pl, 'Model': model, 'Score': score})
            
    df_plot = pd.DataFrame(records)

    # Remove ensembles 
    df_plot = df_plot[~df_plot['Model'].isin(['Ensemble_Hard', 'Ensemble_Soft'])]
    
    plt.figure(figsize=(14, 7))
    sns.set_style("whitegrid")
    
    special_models = ['Best']
    df_base = df_plot[~df_plot['Model'].isin(special_models)]
    df_best = df_plot[df_plot['Model'] == 'Best']
    
    # Baseline models
    sns.lineplot(data=df_base, x='Prefix Length', y='Score', hue='Model', marker='o', linewidth=1.5, alpha=0.4)
    
    # Plotting dei modelli speciali
    if not df_best.empty:
        plt.plot(df_best['Prefix Length'], df_best['Score'], label='$\it{Best}$', color='black', linewidth=2.5, linestyle='--', marker='D', markersize=6, zorder=10)
    
    # Format
    plt.title(f'Test Set Comparison: Multi-Encoding vs Baselines ({metric})', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Prefix Length (Number of Events)', fontsize=13, labelpad=10)
    plt.ylabel(metric, fontsize=13, labelpad=10)
    
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles, labels, title='Models', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=11)
    
    plt.xticks(sorted(df_plot['Prefix Length'].unique()))
    plt.tight_layout()
    plt.show()



def print_global_ranking2(csv_path='saved_data/test_results/detailed_predictions.csv', metric='Macro_F1', min_support=1, fallback_soft_to_hard=False, max_prefix_length=None):
    """
    Calculates and prints the global ranking for all evaluated models.
    
    Args:
        csv_path (str): The path to the detailed predictions CSV file.
        metric (str): The metric to evaluate ('Macro_F1', 'Accuracy', 'Precision', 'Recall').
        min_support (int, optional): Minimum traces required. Defaults to 1.
        fallback_soft_to_hard (bool, optional): If True, fills missing soft ensemble predictions with hard ensemble ones.
        max_prefix_length (int, optional): Maximum prefix length to include in the ranking. Defaults to None (includes all).
    """
    
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Base filter for minimum support
    prefix_counts = df['Prefix_Length'].value_counts()
    valid_prefixes = prefix_counts[prefix_counts >= min_support].index
    df_filtered = df[df['Prefix_Length'].isin(valid_prefixes)].copy()
    
    # --- NEW FILTER: Maximum prefix length ---
    if max_prefix_length is not None:
        df_filtered = df_filtered[df_filtered['Prefix_Length'] <= max_prefix_length]
        
    # Safety check in case filters empty the dataframe
    if df_filtered.empty:
        print("Warning: no data available to rank with the current filters (min_support={} and max_prefix_length={}).".format(min_support, max_prefix_length))
        return

    # Determine dynamic min and max for logging
    max_pl = df_filtered['Prefix_Length'].max()
    min_pl = df_filtered['Prefix_Length'].min()

    # FALLBACK logic
    if fallback_soft_to_hard:
        # Safety check: 'Pred_Ensemble_Hard' exists
        if 'Pred_Ensemble_Hard' in df_filtered.columns:
            # Case 1: Soft column does not exist
            if 'Pred_Ensemble_Soft' not in df_filtered.columns:
                df_filtered['Pred_Ensemble_Soft'] = df_filtered['Pred_Ensemble_Hard']
            # Case 2: Soft column exists but with null values
            else:
                df_filtered['Pred_Ensemble_Soft'] = df_filtered['Pred_Ensemble_Soft'].fillna(df_filtered['Pred_Ensemble_Hard'])
    
    # Logging the applied filters
    if min_support > 1:
        print(f"Filtering applied: minimum support of {min_support} traces.")
    else:
        print("No filter applied: using all available prefixes (min_support=1).")
        
    if max_prefix_length is not None:
        print(f"Filter applied: max prefix length set to {max_prefix_length}.")
        
    print(f"Data included from Prefix {min_pl} up to Prefix {max_pl}.")
    print(f"Total rows used for ranking: {len(df_filtered)} (out of {len(df)})\n")

    pred_cols = [col for col in df_filtered.columns if col.startswith('Pred_')]
    models = [col.replace('Pred_', '') for col in pred_cols]

    y_true_global = df_filtered['True_Label'].astype(str)

    print("="*60)
    # Dynamic title based on active filters
    if max_prefix_length is not None or min_support > 1:
        print(f"🏆 GLOBAL {metric.upper()} RANKING (FILTERED DATA) 🏆".center(60))
    else:
        print(f"🏆 GLOBAL {metric.upper()} RANKING (ALL DATA) 🏆".center(60))
    print("="*60)

    results = []
    for model in models:
        y_pred_global = df_filtered[f'Pred_{model}'].astype(str)
        
        # --- METRICS LOGIC ---
        m_lower = metric.lower()
        if m_lower == 'accuracy':
            global_score = accuracy_score(y_true_global, y_pred_global)
        elif m_lower == 'macro_f1':
            global_score = f1_score(y_true_global, y_pred_global, average='macro', zero_division=0)
        elif m_lower == 'macro_f1_w':
            global_score = f1_score(y_true_global, y_pred_global, average='weighted', zero_division=0)     
        elif m_lower == 'precision':
            global_score = precision_score(y_true_global, y_pred_global, average='macro', zero_division=0)
        elif m_lower == 'recall':
            global_score = recall_score(y_true_global, y_pred_global, average='macro', zero_division=0)
        else:
            raise ValueError(f"Metric '{metric}' not supported. Use 'Accuracy', 'Macro_F1', 'Precision', or 'Recall'.")
            
        col_name = f'Global_{metric}'
        results.append({'Model': model, col_name: global_score})

    # Sort descending and format to 4 decimal places
    df_ranking = pd.DataFrame(results).sort_values(by=f'Global_{metric}', ascending=False)
    df_ranking[f'Global_{metric}'] = df_ranking[f'Global_{metric}'].apply(lambda x: f"{x:.4f}")
    df_ranking.index = range(1, len(df_ranking) + 1)
    
    print(df_ranking)
    print("="*60 + "\n")


def plot_validation_set_performance(routing_dict, metric='Macro_f1', max_prefix_length=None):
    """
    Creates a line chart comparing the performance of all baseline encodings 
    on the Validation Set across different prefix lengths, using the routing dictionary.
    
    Args:
        routing_dict (dict or str): The routing dictionary object, or the path to the .pkl file.
        metric (str): Metric to plot (e.g., 'Macro_f1', 'Accuracy', 'AUC').
        max_prefix_length (int, optional): Maximum prefix length to include in the plot.
    """
    # If a file path is passed instead of a dictionary, load it automatically
    if isinstance(routing_dict, str):
        print(f"Loading routing_dict from {routing_dict}...")
        with open(routing_dict, "rb") as f:
            routing_dict = pickle.load(f)

    records = []
    available_prefixes = sorted(list(routing_dict.keys()))
    
    for pl in available_prefixes:
        # Apply filter on maximum prefix length
        if max_prefix_length is not None and pl > max_prefix_length:
            continue
            
        bucket_config = routing_dict[pl]
        
        # 1. Extract metrics for Baseline models
        for enc_key, enc_data in bucket_config['by_encoding'].items():
            metrics_dict = enc_data['metrics']
            
            # Flexible search for the metric name (case-insensitive and hyphen/underscore agnostic)
            score = next((v for k, v in metrics_dict.items() if k.lower().replace('-', '_') == metric.lower().replace('-', '_')), None)
            
            if score is not None:
                records.append({
                    'Prefix Length': pl,
                    'Model': enc_key.upper(),
                    'Score': score
                })
        
        # 2. Extract metric for the winning model (Best Overall)
        best_metrics = bucket_config['best_overall']['metrics']
        best_enc_name = bucket_config['best_overall'].get('encoding', '').upper()
        best_score = next((v for k, v in best_metrics.items() if k.lower().replace('-', '_') == metric.lower().replace('-', '_')), None)
        
        if best_score is not None:
            records.append({
                'Prefix Length': pl,
                'Model': 'BEST_OVERALL',
                'Score': best_score,
                'Winning_Encoding': best_enc_name
            })

    df_plot = pd.DataFrame(records)
    
    if df_plot.empty:
        print(f"Warning: No data found for metric '{metric}'. Please check the name.")
        return

    min_pl = df_plot['Prefix Length'].min()
    max_pl = df_plot['Prefix Length'].max()
    print(f"Plotting Selection performance for prefixes from {min_pl} to {max_pl}.")

    # Plot setup
    plt.figure(figsize=(14, 7))
    sns.set_style("whitegrid")
    
    df_base = df_plot[df_plot['Model'] != 'BEST_OVERALL']
    df_best = df_plot[df_plot['Model'] == 'BEST_OVERALL']
    
    # Plotting Baseline models
    sns.lineplot(data=df_base, x='Prefix Length', y='Score', hue='Model', marker='o', linewidth=1.5, alpha=0.5)
    
    # Plotting the Winning Model
    if not df_best.empty:
        plt.plot(df_best['Prefix Length'], df_best['Score'], 
                 label='Selected Model', 
                 color='grey', linewidth=2.5, linestyle='--', marker='D', markersize=6, zorder=10)

        for _, row in df_best.iterrows():
            plt.annotate(
                row['Winning_Encoding'],                      
                xy=(row['Prefix Length'], row['Score']),      
                xytext=(0, 10),                              
                textcoords="offset points",                  
                ha='center',                                   
                va='bottom',                                   
                fontsize=9,
                fontweight='bold',
                color='black',
            )
        
        
    # Formatting
    plt.title(f'Selection Set Comparison: Model Selection per Bucket ({metric})', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Prefix Length (Number of Events)', fontsize=13, labelpad=10)
    plt.ylabel(metric, fontsize=13, labelpad=10)
    
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles, labels, title='Candidate Encodings', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=11)
    
    plt.xticks(sorted(df_plot['Prefix Length'].unique()))
    plt.tight_layout()
    plt.show()