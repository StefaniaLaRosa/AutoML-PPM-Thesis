# With validation to select the models for bucketing

import warnings
#warnings.filterwarnings('always')
import pandas as pd
import numpy as np
import math
from pycaret.classification import *
from IPython.display import display
from sklearn.metrics import (
    accuracy_score, 
    roc_auc_score, 
    f1_score, 
    classification_report,
    precision_score,      
    recall_score,         
    cohen_kappa_score,   
    matthews_corrcoef     
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils.class_weight import compute_sample_weight
from enc4ppm.frequency_encoder import FrequencyEncoder
from enc4ppm.simple_index_encoder import SimpleIndexEncoder
from enc4ppm.complex_index_encoder import ComplexIndexEncoder
from binary_encoder import BinaryEncoder
from enc4ppm.constants import LabelingType, PrefixStrategy

import pickle
import os
from flaml import AutoML
import sys
import re
import glob


''' Set default values for global parameters'''
FILENAME = 'bank_data.csv'
CASE_ID_KEY = 'Case ID'
ACTIVITY_KEY = 'Activity'
TIMESTAMP_KEY = 'Complete Timestamp'
OUTCOME_KEY = 'label'
ATTRIBUTES = ['AMOUNT_REQ']
IGNORE_FEATURES = [CASE_ID_KEY, TIMESTAMP_KEY, 'original_index']
NUMERIC_FEATURES = ['AMOUNT_REQ_latest']
TRAIN_SPLIT = 0.70
VALIDATION_SPLIT = 0.15  
TEST_SPLIT = 0.15

MAX_PREFIX_LENGTH = 0

MIN_PREFIX_LENGTH = 2
TIME_BUDGET_PER_MODEL = 30
METRIC_TO_OPTIMIZE = 'macro_f1'

END_TOKEN = '[CASE_END]'
PAD_TOKEN = '[PAD]'
N_QUANTILES = 5

CSV_SEPARATOR = ','
VALIDATION_METHOD = 'time_series_cross'
N_EXP = ''
TARGET_ACTIVITIES = []

# Default encoder configurations
ENCODER_CONFIGS = {
    'shared': {
        'labeling_type': LabelingType.OUTCOME,
        'attributes': ATTRIBUTES,
        'prefix_strategy': PrefixStrategy.ONLY_SPECIFIED,
        'case_id_key': CASE_ID_KEY,
        'activity_key': ACTIVITY_KEY,
        'timestamp_key': TIMESTAMP_KEY,
        'outcome_key': OUTCOME_KEY
    },
    'bin':  {'include_latest_payload': True},
    'freq': {'include_latest_payload': True},
    'sidx': {'include_latest_payload': True},
    'cidx': {'include_timestamps': True, 'add_time_features': True}
}



def print_yellow(text):
    YELLOW =  "\033[33m"    # ANSI code for yellow
    RESET = "\033[0m"       # Reset to default color
    if sys.stdout.isatty():
        print(f"{YELLOW}{text}{RESET}", flush=True)
    else:
        print(text, flush=True)

def print_red(text):
    RED =  "\033[31m"       # ANSI code for red
    RESET = "\033[0m"       # Reset to default color
    if sys.stdout.isatty():
        print(f"{RED}{text}{RESET}", flush=True)
    else:
        print(text, flush=True)

def print_green(text):
    GREEN =  "\033[32m"       # ANSI code for green
    RESET = "\033[0m"       # Reset to default color
    if sys.stdout.isatty():
        print(f"{GREEN}{text}{RESET}", flush=True)
    else:
        print(text, flush=True)



def set_global_parameters(filename, case_id_key, activity_key, timestamp_key, outcome_key, 
                          attributes, ignore_features, numeric_features, 
                          train_split, validation_split, test_split,
                          min_prefix_length = MIN_PREFIX_LENGTH, 
                          time_budget_per_model = TIME_BUDGET_PER_MODEL, metric_to_optimize=METRIC_TO_OPTIMIZE, encoder_configs=None, 
                          n_quantiles=N_QUANTILES, csv_separator=CSV_SEPARATOR, validation_method=VALIDATION_METHOD, n_exp=N_EXP,
                          target_activities=TARGET_ACTIVITIES):
    total_split = train_split + validation_split + test_split
    if not math.isclose(total_split, 1.0, rel_tol=1e-5):
        print_yellow(f"\n[WARNING] Sum of train ({train_split}), val ({validation_split}) and test ({test_split}) is {total_split:.4f}, not 1.0! Check the configuration.\n")
    
    global FILENAME, CASE_ID_KEY, ACTIVITY_KEY, TIMESTAMP_KEY, OUTCOME_KEY
    global ATTRIBUTES, IGNORE_FEATURES, NUMERIC_FEATURES
    global TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT
    global MIN_PREFIX_LENGTH, TIME_BUDGET_PER_MODEL, METRIC_TO_OPTIMIZE
    global ENCODER_CONFIGS, N_QUANTILES, CSV_SEPARATOR, VALIDATION_METHOD, N_EXP, TARGET_ACTIVITIES
    
    FILENAME = filename
    CASE_ID_KEY = case_id_key
    ACTIVITY_KEY = activity_key
    TIMESTAMP_KEY = timestamp_key
    OUTCOME_KEY = outcome_key
    ATTRIBUTES = attributes
    IGNORE_FEATURES = ignore_features
    NUMERIC_FEATURES = numeric_features
    TRAIN_SPLIT = train_split
    VALIDATION_SPLIT = validation_split
    TEST_SPLIT = test_split
    MIN_PREFIX_LENGTH=min_prefix_length
    TIME_BUDGET_PER_MODEL = time_budget_per_model
    METRIC_TO_OPTIMIZE = metric_to_optimize
    if encoder_configs is not None:
        ENCODER_CONFIGS = encoder_configs
    N_QUANTILES = n_quantiles
    CSV_SEPARATOR = csv_separator
    VALIDATION_METHOD = validation_method
    N_EXP = n_exp
    TARGET_ACTIVITIES = target_activities


    print("Global parameters assigned successfully", flush=True)



def add_end_token_to_dataset(df, end_token='[CASE_END]'):
    '''
    Adds a dummy end activity at the end of each track.
    Copies the last line of each case, replaces the activity with the end token
    and adds one second to the timestamp to maintaing chronological order.
    '''
    global END_TOKEN
    if end_token:
        END_TOKEN = end_token
    
    print(f"Adding token '{END_TOKEN}' at the end of every trace...")
    # Assure that the dataset is sorted
    df = df.sort_values(by=[CASE_ID_KEY, TIMESTAMP_KEY])
    # Extract only the last line of every trace
    last_events = df.drop_duplicates(subset=[CASE_ID_KEY], keep='last').copy()
    # Modify activity -> end_token
    last_events[ACTIVITY_KEY] = end_token
    # Add 1 second to the timestamp
    last_events[TIMESTAMP_KEY] = last_events[TIMESTAMP_KEY] + pd.Timedelta(seconds=1)
    # Merge 
    df_extended = pd.concat([df, last_events], ignore_index=True)
    # Re-sort
    df_extended = df_extended.sort_values(by=[CASE_ID_KEY, TIMESTAMP_KEY]).reset_index(drop=True)
    print(f"Added {len(last_events)} end activities. New dataset dimension: {df_extended.shape}")
    return df_extended



def prepare_dataset(verbose=True):
    '''
    Loads, sorts, and splits the event log dataset into training and test sets.
    
    The function reads the raw CSV file, orders the traces chronologically by case start time, 
    and performs a strict temporal split to prevent data leakage. It extracts the IDs for each 
    set based on configurable validation and test ratios, ensuring that all events belonging 
    to the same trace remain in the same chunk. Finally, it computes the maximum prefix length 
    observed in the training set.

    Returns:
        dict: A dictionary containing the split dataframes with keys 'train' and 'test'.
    '''
    global MAX_PREFIX_LENGTH
    # Dataset loading
    df = pd.read_csv(FILENAME, sep=CSV_SEPARATOR)
    df[TIMESTAMP_KEY] = pd.to_datetime(df[TIMESTAMP_KEY]).reset_index(drop=True)
    # Sort
    df = df.sort_values(by=[CASE_ID_KEY, TIMESTAMP_KEY])

    # HANDLE TARGET LEAKAGE
    if TARGET_ACTIVITIES:
        original_len = len(df)
        original_cases = df[CASE_ID_KEY].nunique()
        df = df.sort_values(by=[CASE_ID_KEY, TIMESTAMP_KEY]).reset_index(drop=True)
        # Find the last occurence of a target activity for each case
        target_mask = df['Activity'].isin(TARGET_ACTIVITIES)    
        # Extract indexes and keep only the last for each Case ID
        target_df = df[target_mask]
        if target_df.empty:
            print_yellow("\n[WARNING] No target activity found! Check names in 'target_activities'.")
            df['cutoff_idx'] = pd.NA
        else:
            last_target_idx = target_df.groupby(CASE_ID_KEY).apply(lambda x: x.index[-1])
            # Map this index on the original dataframe
            df['cutoff_idx'] = df[CASE_ID_KEY].map(last_target_idx)
            # Filter: keep only rows whose index is striclty minor of cutoff_idx TODO
            # (if cutoff is NaN - trcae without target activities)
            df = df[(df.index < df['cutoff_idx']) | (df['cutoff_idx'].isna())]
            # Clean up and index reset
            df = df.drop(columns=['cutoff_idx']).reset_index(drop=True)
            print(f"\n[TRUNCATION] Original rows: {original_len}", flush=True)
            print(f"[TRUNCATION] Rows after truncation: {len(df)}", flush=True)
            print(f"[TRUNCATION] Target and future events removed: {original_len - len(df)}", flush=True)
            print(f"[TRUNCATION] Cases processed: {original_cases}", flush=True)

    # Add end token activity ONLY for next activity prediction
    if ENCODER_CONFIGS['shared']['labeling_type'] == LabelingType.NEXT_ACTIVITY:
        df = add_end_token_to_dataset(df)
        print("Task is NEXT-ACTIVITY Prediction: adding END_TOKEN at the end of every trace.")
    else:
        print("Task is Outcome Prediction: skipping END_TOKEN addition to prevent target leakage.")

    if verbose:
        print("\ndf", flush=True)
        display(df)
        print("\n", flush=True)

    # 1. Find the first timestamp of every trace to know when it has begun
    case_start_times = df.groupby(CASE_ID_KEY)[TIMESTAMP_KEY].min()
    # 2. Sort traces in chronological order
    case_start_times = case_start_times.sort_values()

    # 3. Dynamic computation of indexes (starting from the end)
    total_traces = len(case_start_times)
    # Compute exact length of Validation and Test sets
    test_size = int(total_traces * TEST_SPLIT)
    val_size = int(total_traces * VALIDATION_SPLIT)
    # Compute where they start, starting from the end
    idx_test_start = total_traces - test_size
    idx_val_start = idx_test_start - val_size

    # 4. Take the ids of every set
    train_case_ids = case_start_times.iloc[:idx_val_start].index
    val_case_ids = case_start_times.iloc[idx_val_start:idx_test_start].index
    test_case_ids = case_start_times.iloc[idx_test_start:].index

    # 5. Split the dataset
    df_train = df[df[CASE_ID_KEY].isin(train_case_ids)].copy()
    df_val = df[df[CASE_ID_KEY].isin(val_case_ids)].copy()
    df_test = df[df[CASE_ID_KEY].isin(test_case_ids)].copy()

    # 6. Compute trace lengths in the training set
    trace_lengths_train = df_train.groupby(CASE_ID_KEY).size()
    MAX_PREFIX_LENGTH = trace_lengths_train.max()
    min_trace_length = trace_lengths_train.min()
    avg_trace_length = trace_lengths_train.mean()

    # 7. Compute Label Distribution (Imbalance) in the training set
    train_outcomes = df_train.groupby(CASE_ID_KEY)[OUTCOME_KEY].last()
    label_counts = train_outcomes.value_counts()
    label_percs = train_outcomes.value_counts(normalize=True) * 100

    # Print resume
    if verbose:
        print(f"Total traces in the dataset: {total_traces}", flush=True)
        print(f"Train:      {df_train[CASE_ID_KEY].nunique()} traces", flush=True)
        print(f"Validation: {df_val[CASE_ID_KEY].nunique()} traces ({VALIDATION_SPLIT*100}%)")
        print(f"Test:       {df_test[CASE_ID_KEY].nunique()} traces ({TEST_SPLIT*100}%)", flush=True)
        print(f"---")
        print(f"Max trace length (train set):     {MAX_PREFIX_LENGTH}", flush=True)
        print(f"Min trace length (train set):     {min_trace_length}", flush=True)
        print(f"Average trace length (train set): {avg_trace_length:.2f}", flush=True)
        print(f"---")
        print(f"Label Distribution in Train Set:")
        for label, count in label_counts.items():
            print(f"  -> Class '{label}': {count} traces ({label_percs[label]:.1f}%)", flush=True)
    
    dfs = {
        "train": df_train,
        "val": df_val,
        "test": df_test
    }
    return dfs



def pad_raw_dataframe(df, target_length, pad_token=PAD_TOKEN):
    '''
    Pads traces shorter than the specified target length using a dedicated [PAD] token.
    Traces that already meet or exceed the target length are left intact.

    Args:
        - df (pd.DataFrame): The raw event log dataframe before encoding. It must contain 
                           the columns defined by CASE_ID_KEY, TIMESTAMP_KEY, and ACTIVITY_KEY.
        - target_length (int): The minimum required length for the current prefix bucket. 
                             Any trace shorter than this will be padded.

    Returns:
        pd.DataFrame: A new dataframe where all traces have at least 'target_length' events.
    '''
    global PAD_TOKEN
    PAD_TOKEN = pad_token
    
    print(f"   -> Padding short traces to length {target_length}...", flush=True)
    padded_df_list = []
    
    # Group the dataframe by Case ID while maintaining the chronological order
    grouped = df.sort_values(by=[CASE_ID_KEY, TIMESTAMP_KEY]).groupby(CASE_ID_KEY)
    
    for case_id, group in grouped:
        current_len = len(group)
        
        if current_len >= target_length:
            # The trace is already long enough, keep it as is
            padded_df_list.append(group)
        else:
            # The trace is too short: apply padding
            rows_to_add = target_length - current_len
            sub_trace = group.copy()
            
            # Extract the very last event to use as a baseline for the artificial ones
            last_row = sub_trace.iloc[[-1]].copy()
            last_time = last_row[TIMESTAMP_KEY].iloc[0]

            padded_rows = []
            for i in range(rows_to_add):
                new_row = last_row.copy()
                
                # Assign a neutral padding token to prevent data leakage
                new_row[ACTIVITY_KEY] = PAD_TOKEN
                
                # Increment the timestamp by 1 second for each padded event to maintain a logical timeline
                new_row[TIMESTAMP_KEY] = last_time + pd.Timedelta(seconds=i+1)
                padded_rows.append(new_row)

            # Concatenate the original sub-trace with the newly generated padded rows
            padded_df_list.append(pd.concat([sub_trace] + padded_rows, ignore_index=True))
            
    # Merge all processed traces back into a single comprehensive dataframe
    return pd.concat(padded_df_list, ignore_index=True)



def generate_fusion_dataframe(df, prefix_length=None, encoder_configs=None, freeze=False, encoders_dict=None, min_occurrences=10, cut_timestamp=True):
    '''
    Applies multiple Process Mining encoders (Binary, Frequency, Simple Index, Complex Index)
    to the input dataframe and merges them, into a single, unified feature space.
    This function evoids duplicating shared columns (e.g., Case ID, Target, payload attributes)
    and prefixes specific features generated by each encoder (e.g., 'bin_', 'freq_', 'sidx_', 'cidx_').
    It also handles NaN filling, rare class filtering and timestamp formatting.

    Args:
        - df (pd.DataFrame): The input dataframe to be encoded.
        - encoder_configs: 
        - prefix_length (int, optional): The fixed trace length to consider. If None, it dinamically
                                        falls back to the global MAX_PREFIX_LENGTH. Defaults to None.
        - freeze: (bool, optional): If False, initializes and fits the encoders on the data (Train phase).
                                    If True, applies pre-fitted encoders (Validation/Test phase). Defaults to False.
        - encoders_dict (dict, optional): Dictionary containing pre-fitted encoder instances.
                                            Required if freeze=True. Defaults to None. 
        - min_occurrences (int, optional): Minimum frequency for a target class to be kept. Defaults to 10.
                                            For multi-class classification.
        - cut_timestamp (bool, optional): If true, extracts 'Month' and 'DayOfWeek' fetaures from the raw timestamp columns 
                                            genetared by the Complex Index Encoder, and drops the original datetime columns.
                                            Defaults to True.

    Returns:
        - tuple:
            - full_df (pd.DataFrame): The final merged dataset with all encoded features.
            - feature_dict (dict): A mapping dictionary categorizing columns by their origin
                                    (e.g., 'shared', 'bin', 'freq')
            - encoders_dict (dict): The dictionary of initialized and fitted encoder instances.
    '''
    # Consistency check
    if encoders_dict is None and freeze:
        print_yellow(
            "\n[WARNING] Parameter inconsistency: 'freeze' is True but 'encoders_dict' is None. "
            "No pre-trained encoders available to freeze. 'freeze' will be forced to 'False' "
            " and encoders will be initialized and fitted in these data."
        )
        freeze = False
    elif encoders_dict is not None and not freeze:
        print_yellow(
            "\n[WARNING] Parameter inconsistency: 'encoders_dict' is provided but 'freeze' is False. "
            "You are passing pre-trained encoders but you are not freezing them: encoders will be "
            "re-fitted (overwritten) on current data. Assure this is the desired behaviour."
        )
    
    # Dynamic prefix length handling - pl will be the prefix length used in the code
    if prefix_length is None:
        pl = MAX_PREFIX_LENGTH
    else:
        pl = prefix_length
    
    # Default encoder configurations if None
    if encoder_configs is None:
        encoder_configs = ENCODER_CONFIGS
    
    print(f"Generating FUSION DATAFRAME (Length: {pl}, Strategy: {encoder_configs['shared']['prefix_strategy']}, Freeze: {freeze})", flush=True)
    
    # Initialize encoders via dictionary
    if encoders_dict is None:
        base_args = {
            **encoder_configs.get('shared', {}),
            'prefix_length': pl,
        }
        encoders_dict = {
            'bin': BinaryEncoder(**{**base_args, **encoder_configs.get('bin', {})}),
            'freq': FrequencyEncoder(**{**base_args, **encoder_configs.get('freq', {})}),
            'sidx': SimpleIndexEncoder(**{**base_args, **encoder_configs.get('sidx', {})}),
            'cidx': ComplexIndexEncoder(**{**base_args, **encoder_configs.get('cidx', {})})
        }

    # Base extraction: encode with the Binary Encoder first to identify shared features
    df_base = encoders_dict['bin'].encode(df, freeze=freeze)

    # Identify shared columns
    shared_cols = [CASE_ID_KEY, OUTCOME_KEY] + NUMERIC_FEATURES

    # Create the festure dict that will map each space to its cols
    feature_dict = {
        'shared': shared_cols,
        'bin': [], 'freq': [], 'sidx':[], 'cidx': [] 
    }
    # ### TODO CANCEL
    # print("\n--- DEBUG df_base columns ---")
    # print(df_base.columns.tolist())
    # print("-----------------------------")
    # ###
    # Initialize the final dataframe with only the shared cols
    full_df = df_base[shared_cols].copy()

    # HELPER FUNCTION: process each individual encoder
    def process_encoder(enc_key, encoded_df):
        # Find features specific to this encoder (everything except the shared cols)
        specific_cols = [col for col in encoded_df.columns if col not in shared_cols]
        # Rename them by adding the encoder prefix
        rename_map = {col: f"{enc_key}_{col}" for col in specific_cols}
        specific_df = encoded_df[specific_cols].rename(columns=rename_map)
        # Save the new column names in the dict
        feature_dict[enc_key] = list(rename_map.values())

        return specific_df
    
    # Apply encoders, extract specific columns and concatenate horizontally
    # BINARY (already computed above)
    full_df = pd.concat([full_df, process_encoder('bin', df_base)], axis=1)
    # FREQUENCY
    df_freq = encoders_dict['freq'].encode(df, freeze=freeze)
    full_df = pd.concat([full_df, process_encoder('freq', df_freq)], axis=1)
    # SIMPLE INDEX
    df_sidx = encoders_dict['sidx'].encode(df, freeze=freeze)
    full_df = pd.concat([full_df, process_encoder('sidx', df_sidx)], axis=1)
    # COMPLEX INDEX
    df_cidx = encoders_dict['cidx'].encode(df, freeze=freeze)
    full_df = pd.concat([full_df, process_encoder('cidx', df_cidx)], axis=1)

    # Remove the redundant columns in the merged dataset 
    # a. 'cidx_AMOUNT'
    full_df.drop(columns=['cidx_AMOUNT_REQ'], inplace=True, errors='ignore')
    if 'cidx_AMOUNT_REQ' in feature_dict['cidx']:
        feature_dict['cidx'].remove('cidx_AMOUNT_REQ')
    # b. activity columns equal to Simple Index ('cidx_Activity_*')
    cidx_activity_cols = [col for col in feature_dict['cidx'] if 'event_' in col]
    if cidx_activity_cols:
        # Remove from dataframe
        full_df.drop(columns=cidx_activity_cols, inplace=True, errors='ignore')
        # Remove from features dictionary
        for col in cidx_activity_cols:
            if col in feature_dict['cidx']:
                feature_dict['cidx'].remove(col)
        #print(f"Removed {len(cidx_activity_cols)} columns of redundant activities from Complex Index.", flush=True)

    # GLOBAL CLEANING AND FORMATTING
    # i. Rare class filtering  managed for Multi-Class classification
    if encoder_configs['shared']['labeling_type'] == LabelingType.NEXT_ACTIVITY:
        class_counts = full_df[OUTCOME_KEY].value_counts()
        valid_classes = class_counts[class_counts >= min_occurrences].index
        full_df = full_df[full_df[OUTCOME_KEY].isin(valid_classes)].reset_index(drop=True)
    
    # ii. Cut Timestamp managed for Complex Index
    cidx_conf = encoder_configs.get('cidx', {})
    if cut_timestamp and not cidx_conf.get('include_timestamps', False):
        print_yellow(
            "\n[WARNING] 'cut_timestamp is set to True, but 'include_timestamps' is False. "
            "No timestamp features will be processed or added."
        )
    
    cidx_timestamp_cols = [col for col in feature_dict['cidx'] if 'Timestamp_' in col]
    if encoder_configs['cidx']['include_timestamps'] and cut_timestamp and cidx_timestamp_cols:
        for col in cidx_timestamp_cols:
            temp_dt = pd.to_datetime(full_df[col], errors='coerce')
            idx = col.split('_')[-1] # Extract the final index number
            
            month_col = f'cidx_Month_{idx}'
            day_col = f'cidx_DayOfWeek_{idx}'
            
            full_df[month_col] = temp_dt.dt.month.fillna('NONE').astype(str)
            full_df[day_col] = temp_dt.dt.dayofweek.fillna('NONE').astype(str)
            
            # Update the dictionary: remove old timestamps, add the new extracted features
            feature_dict['cidx'].remove(col)
            feature_dict['cidx'].extend([month_col, day_col])

        # Drop the original raw timestamp columns
        full_df.drop(columns=cidx_timestamp_cols, inplace=True, errors='ignore')
        cidx_timestamp_cols = []
    
    # iii. Safe NaN handling
    all_features = [col for col in full_df.columns if col != OUTCOME_KEY]
    numeric_cols = full_df[all_features].select_dtypes(include=['number']).columns.tolist()

    # Convert any remaining timestamp cols to datetime object
    for col in cidx_timestamp_cols: # cidx_timestamp_cols = [] only if cut_timestamp=True
        if col in full_df.columns:
            full_df[col] = pd.to_datetime(full_df[col], errors='coerce')
        
    # Identify purely categorical cols
    categorical_cols = [col for col in full_df[all_features].columns if col not in numeric_cols and col not in cidx_timestamp_cols]

    # Fill categorical NaNs with 'NONE' and numeric NaNs with -1
    if categorical_cols:
        full_df[categorical_cols] = full_df[categorical_cols].fillna('NONE').astype('str')
    if numeric_cols:
        full_df[numeric_cols] = full_df[numeric_cols].fillna(-1)
    
    print(f"Fusion Dataset created: {full_df.shape[0]} rows x {full_df.shape[1]} columns.", flush=True)

    return full_df, feature_dict, encoders_dict



def generate_all_fusion_dataframes(dfs, list_of_prefixes, encoder_configs=None):
    '''
    Generates, saves, and returns encoded fusion dataframes across a range of prefix lengths.
    
    This function implements a "Chunked Up-To" strategy. For each bucket N, it extracts
    prefixes of intermediate lengths (from the previous bucket length up to N), pads them 
    to length N, and encodes them. Crucially, it only extracts prefixes from ongoing traces 
    (traces longer than the current prefix length) to prevent target leakage on finished cases.

    Args:
        - dfs (dict): A dictionary containing the pre-split raw dataframes.
        - list_of_prefixes (list): The list of bucket sizes.
        - encoder_configs (dict, optional): Custom configurations for the encoders.

    Returns:
        - dict: A nested dictionary mapping each prefix length to its corresponding 
                'f_train', 'feature_dict', and 'encoders_dict'.
    '''
    fusion_dfs = {}
    print(f"Start generation of Fusion Dataframes for buckets: {list_of_prefixes}", flush=True)

    # Initialize previous bucket boundary
    prev_bucket = 1 if MIN_PREFIX_LENGTH == 2 else MIN_PREFIX_LENGTH - 1
    
    # Pre-calculate trace lengths for both sets
    trace_lengths_train = dfs['train'].groupby(CASE_ID_KEY).size()
    trace_lengths_val = dfs['val'].groupby(CASE_ID_KEY).size()

    for current_bucket in list_of_prefixes:
        print(f"\n--- Processing Bucket: {current_bucket} ---", flush=True)

        # Dynamic computation of the step
        gap = current_bucket - prev_bucket
        dynamic_step = max(1, gap // N_QUANTILES)
        # Determine which prefix length belong to this bucket
        if current_bucket <= prev_bucket + 1:   # If the buckets are consecutive
            handled_prefixes = [current_bucket]
        else:
            raw_prefixes = np.linspace(prev_bucket + 1, current_bucket, num=N_QUANTILES, endpoint=True)
            # Cast into int and remove duplicates (if present - if very little gap)
            handled_prefixes = sorted(list(set(int(x) for x in raw_prefixes)))
     
        print(f"   Bucket {current_bucket} will process intermediate prefixes: {handled_prefixes}")

        bucket_dataframes_train = []
        bucket_dataframes_val = []

        for pl in handled_prefixes:
            # --- Train Set ---
            # 2. Filter ONLY ongoing traces
            # If a trace is exactly length 'pl', its outcome is already realized.
            ongoing_case_ids = trace_lengths_train[trace_lengths_train >= pl].index # (>= beacuse target leakage already handled)
            df_ongoing_train = dfs['train'][dfs['train'][CASE_ID_KEY].isin(ongoing_case_ids)].copy()

            if not df_ongoing_train.empty:
                df_prefix_train = df_ongoing_train.sort_values(by=[CASE_ID_KEY, TIMESTAMP_KEY]).groupby(CASE_ID_KEY).head(pl).copy()
                df_prefix_train[CASE_ID_KEY] = df_prefix_train[CASE_ID_KEY].astype(str) + f"_pl_{pl}"
                if pl < current_bucket:
                    df_prefix_train = pad_raw_dataframe(df_prefix_train, target_length=current_bucket)
                bucket_dataframes_train.append(df_prefix_train)
            
            # --- Validation Set
            ongoing_case_ids_val = trace_lengths_val[trace_lengths_val >= pl].index
            df_ongoing_val = dfs['val'][dfs['val'][CASE_ID_KEY].isin(ongoing_case_ids_val)].copy()

            if not df_ongoing_val.empty:
                df_prefix_val = df_ongoing_val.sort_values(by=[CASE_ID_KEY, TIMESTAMP_KEY]).groupby(CASE_ID_KEY).head(pl).copy()
                df_prefix_val[CASE_ID_KEY] = df_prefix_val[CASE_ID_KEY].astype(str) + f"_pl_{pl}"
                if pl < current_bucket:
                    df_prefix_val = pad_raw_dataframe(df_prefix_val, target_length=current_bucket)
                bucket_dataframes_val.append(df_prefix_val)

        if not bucket_dataframes_train:
            print_yellow(f"   [WARNING] No ongoing traces found for bucket {current_bucket} in Train Set. Skipping.")
            prev_bucket = current_bucket
            continue

        # 6. Merge all padded prefixes for this bucket into one raw dataframe
        df_bucket_raw_train = pd.concat(bucket_dataframes_train, ignore_index=True)
        # Compute timestamp of last event for every trace
        max_times = df_bucket_raw_train.groupby(CASE_ID_KEY)[TIMESTAMP_KEY].transform('max')
        df_bucket_raw_train['prefix_end_time'] = max_times
        # Order by final prefix timestamp first, then for Case ID, and finally for event timestamp
        df_bucket_raw_train = df_bucket_raw_train.sort_values(
            by=['prefix_end_time', CASE_ID_KEY, TIMESTAMP_KEY]
        ).drop(columns=['prefix_end_time'])
        print(f"   Total valid prefixes accumulated for encoding: {df_bucket_raw_train[CASE_ID_KEY].nunique()}")

        # 7. Generate Train fusion dataframe using the ONLY_SPECIFIED strategy
        f_train, feat_dict, enc_dict = generate_fusion_dataframe(
            df=df_bucket_raw_train, 
            prefix_length=current_bucket, 
            encoder_configs=encoder_configs,
            freeze=False
        )

        # Apply the same encoder (freeze=True) on VAL
        f_val = pd.DataFrame()
        if bucket_dataframes_val:
            df_bucket_raw_val = pd.concat(bucket_dataframes_val, ignore_index=True)
            max_times_val = df_bucket_raw_val.groupby(CASE_ID_KEY)[TIMESTAMP_KEY].transform('max')
            df_bucket_raw_val['prefix_end_time'] = max_times_val
            df_bucket_raw_val = df_bucket_raw_val.sort_values(
                by=['prefix_end_time', CASE_ID_KEY, TIMESTAMP_KEY]
            ).drop(columns=['prefix_end_time'])
            print(f"   Total valid prefixes for Validation: {df_bucket_raw_val[CASE_ID_KEY].nunique()}")
            f_val, _, _ = generate_fusion_dataframe(
                df=df_bucket_raw_val, 
                prefix_length=current_bucket, 
                encoder_configs=encoder_configs,
                freeze=True,
                encoders_dict=enc_dict
            )
        else:
            print_yellow(f"   [WARNING] No ongoing traces for Validation in bucket {current_bucket}.")
        
        # Save in dictionary
        fusion_dfs[current_bucket] = {
            'f_train': f_train,
            'f_val': f_val,
            'feature_dict': feat_dict,
            'encoders_dict': enc_dict
        }

        # Update boundary for the next bucket
        prev_bucket = current_bucket

    # Save dictionary
    os.makedirs(f"saved_data{N_EXP}", exist_ok=True)
    with open(f"saved_data{N_EXP}/fusion_dfs.pkl", "wb") as f:
        pickle.dump(fusion_dfs, f)

    print("\n✅ All dataframes generated and saved in 'fusion_dfs.pkl'", flush=True)

    return fusion_dfs


def run_automl_bucketing(dfs, start_length=MIN_PREFIX_LENGTH, encoder_configs=None):
    '''
    Dynamically determines the bucket sizes based on the trace length distribution.
    
    Instead of a fixed number of evenly spaced buckets, this function uses percentiles 
    (e.g., quartiles, quintiles) to ensure each bucket is trained on a statistically 
    robust and balanced amount of data, mitigating overfitting.

    Args:
        - dfs (dict): A dictionary containing the pre-split raw dataframes.
        - start_length (int, optional): The minimum allowed prefix length. Defaults to MIN_PREFIX_LENGTH.
        - encoder_configs (dict, optional): Custom configurations for the encoders.

    Returns:
        - dict: A nested dictionary mapping each prefix length to its corresponding encoded dataframes.
    '''
    # Compute length of traces in the Training Set
    trace_lengths = dfs['train'].groupby(CASE_ID_KEY).size()

    # Compute the desired percentiles
    # E.g., for N_QUANTILES=4 -> [25.0, 50.0, 75.0]
    percentiles = [(100 / N_QUANTILES) * i for i in range(1, N_QUANTILES)]
    
    print(f"Training Set distribution -> Computing {N_QUANTILES}-quantiles at percentiles: {percentiles}%", flush=True)
    
    # Calculate the actual prefix lengths at those percentiles
    raw_prefixes = np.percentile(trace_lengths, percentiles)
    
    # Clean up the prefixes: convert to int, remove duplicates, filter out lengths < start_length
    list_of_prefixes = sorted(list(set(int(x) for x in raw_prefixes if int(x) >= start_length)))
    
    # Fallback security check if distribution is too skewed or short
    if not list_of_prefixes:
        print_yellow(f"\n[WARNING] Quantiles generated lengths smaller than start_length ({start_length}). Forcing fallback.")
        list_of_prefixes = [start_length]

    print(f"Generation for exact prefixes (buckets): {list_of_prefixes}", flush=True)

    # 4. Delegate to the chunked generation function
    fusion_dfs = generate_all_fusion_dataframes(
        dfs=dfs,
        list_of_prefixes=list_of_prefixes,
        encoder_configs=encoder_configs
    )

    return fusion_dfs



def evaluate_and_select_best_models(fusion_dfs, dfs, time_budget_per_model=TIME_BUDGET_PER_MODEL, metric_to_optimize=METRIC_TO_OPTIMIZE):
    '''
    Trains AutoML models for every prefix and encoding,
    evaluating them on Validation Set to decree the best model - that will be selected and saved.
    This function should be called after run_automl_bucketing.

    Args:
        - fusion_dfs: A nested dictionary mapping each prefix length to its corresponding encoded dataframes 
                    and encoder configurations.
        - time_budget_per_model (int, optional): maximum time allowed to train each model. 
                                                Defaults to TIME_BUDGET_PER_MODEL.
    
    Returns:
        - results_df: pandas DataFrame containing the evaluation metrics (Accuracy, AUC, etc.), the best hyperparameters
                    and the fitted FLAML model object for each evaluated combination of prefix and encoding.
    '''
    all_results = []
    print("Start model evaluation for every encoding and prefix...", flush=True)

    for pl, data in fusion_dfs.items():
        print(f"\n{'='*40}", flush=True)
        print(f"EVALUATING PREFIX: {pl}", flush=True)
        print(f"\n{'='*40}", flush=True)

        f_train_global = data['f_train']
        f_val_global = data.get('f_val', pd.DataFrame())
        feature_dict = data['feature_dict']
        prefix_results = []     # To organize the storage of data in repositories

        if f_val_global.empty:
            print_yellow(f"[WARNING] Validation is empty for prefix {pl}. Metrics will be calculated on Train.")
            f_val_global = f_train_global.copy()

        # Encoding to be tested
        encoding_types = ['bin', 'freq', 'sidx', 'cidx', 'all']

        for enc_key in encoding_types:
            print(f" -> Validating Encoding: {enc_key.upper()}", flush=True)
            # 1. Isolate specific features for the current encoder
            if enc_key == 'cidx':
                cols_to_use = feature_dict['shared'] + feature_dict['sidx'] + feature_dict['cidx']
            elif enc_key == 'all':
                cols_to_use = sum(feature_dict.values(), [])
            else:
                cols_to_use = feature_dict['shared'] + feature_dict[enc_key]
            
            # --- PREPARATION OF TRAIN AND VAL DATA ---
            df_train_enc = f_train_global.reindex(columns=cols_to_use, fill_value=0)
            X_train = df_train_enc.drop(columns=[OUTCOME_KEY] + IGNORE_FEATURES, errors='ignore')
            y_train = f_train_global[OUTCOME_KEY]

            # WEIGHT CALCULATION: class_weight='balanced' assigns weights inversely proportional to the frequency
            classes_weight = compute_sample_weight(class_weight='balanced', y=y_train)

            df_val_enc = f_val_global.reindex(columns=cols_to_use, fill_value=0)
            X_val = df_val_enc.drop(columns=[OUTCOME_KEY] + IGNORE_FEATURES, errors='ignore')
            y_val = f_val_global[OUTCOME_KEY]

            # Clean columns name in order to avoid crashes with LightGBM/XGBoost
            clean_cols = [re.sub(r'[^A-Za-z0-9_]+', '_', str(col)) for col in X_train.columns]
            X_train.columns = clean_cols 
            X_val.columns = clean_cols

            # # Time-Series Splitter per FLAML
            # ts_splitter = TimeSeriesSplit(n_splits=3)

            # 2. AutoML Train (FLAML)
            automl = AutoML()
            os.makedirs(f"saved_data{N_EXP}/flaml_logs", exist_ok=True)
            settings = {
                "time_budget": time_budget_per_model,
                "metric": metric_to_optimize, 
                "task": 'classification',
                
                # Impostazioni per Time-Series Cross Validation interna sul Train Set
                # "eval_method": "cv",
                # "split_type": ts_splitter,

                "log_file_name": f"saved_data{N_EXP}/flaml_logs/flaml_{enc_key}_{pl}.log",
                "verbose": 0
            }

            # Validation method
            if VALIDATION_METHOD == 'holdout':
                # Chronological split at 90%
                split_idx = int(len(X_train) * 0.9)
                
                # Data and weights split
                X_train_int = X_train.iloc[:split_idx]
                y_train_int = y_train.iloc[:split_idx]
                weights_int = classes_weight[:split_idx]
                
                X_val_int = X_train.iloc[split_idx:]
                y_val_int = y_train.iloc[split_idx:]
                
                settings["eval_method"] = "holdout"
                
                automl.fit(
                    X_train=X_train_int, 
                    y_train=y_train_int, 
                    X_val=X_val_int, 
                    y_val=y_val_int, 
                    sample_weight=weights_int, 
                    **settings
                )
            elif VALIDATION_METHOD == 'time_series_cross':
                settings["eval_method"] = "cv"
                settings["split_type"] = TimeSeriesSplit(n_splits=3)
                automl.fit(
                    X_train=X_train, 
                    y_train=y_train, 
                    sample_weight=classes_weight, 
                    **settings
                )
            else:
                print_yellow(f"Validation method {VALIDATION_METHOD} not valid. Time-Series Cross Validation will be used.")
                settings["eval_method"] = "cv"
                settings["split_type"] = TimeSeriesSplit(n_splits=3)
                automl.fit(
                    X_train=X_train, 
                    y_train=y_train, 
                    sample_weight=classes_weight, 
                    **settings
                )

            # 3. Evaluation on the REAL Validation Set
            y_pred = automl.predict(X_val)
            y_prob = automl.predict_proba(X_val)

            # Dynamic handling of metrics (binary vs multi-class)
            n_classes = len(np.unique(y_val))
            n_classes_train = len(automl.classes_)
            try:
                if n_classes_train > 2:
                    auc_score = roc_auc_score(y_val, y_prob, multi_class='ovr', labels=automl.classes_)
                elif n_classes_train == 2:
                    # Probability of the positive class - to compute AUC in binary classification
                    prob_pos_class = y_prob[:, 1] if y_prob.shape[1] > 1 else y_prob
                    auc_score = roc_auc_score(y_val, prob_pos_class)
                else:   # Handle edge case: only one class present in the validation set
                    auc_score = np.nan
            except ValueError:  # If y_val does not contain all classes or mismatch
                auc_score = np.nan
            
            # 4. Dictionary with the result of the single model
            single_result = {
                'prefix': pl,
                'encoding': enc_key,
                'best_estimator': automl.best_estimator,
                'best_params': automl.best_config,
                'Accuracy': accuracy_score(y_val, y_pred),
                'AUC': auc_score,
                'Recall': recall_score(y_val, y_pred, average='weighted', zero_division=0),
                'Precision': precision_score(y_val, y_pred, average='weighted', zero_division=0),
                'F1': f1_score(y_val, y_pred, average='weighted', zero_division=0),  
                'Macro_f1': f1_score(y_val, y_pred, average='macro', zero_division=0),
                'Kappa': cohen_kappa_score(y_val, y_pred),
                'MCC': matthews_corrcoef(y_val, y_pred),
                'model_obj': automl     # Save the trained model
            }
            # Add the result both to the list of the current prefix and the total one
            prefix_results.append(single_result)
            all_results.append(single_result)

        # STORAGE in the sub-directory of the prefix
        # Create dir
        folder_path = f"saved_data{N_EXP}/pl_{pl}"
        os.makedirs(folder_path, exist_ok=True)
        # Convert only the 5 results of these prefix in DataFrame
        prefix_df = pd.DataFrame(prefix_results)
        with open(f"{folder_path}/models_{pl}.pkl", "wb") as f:
            pickle.dump(prefix_df, f)
        # Save pickle file
        prefix_df.drop(columns=['model_obj'], errors='ignore').to_csv(f"{folder_path}/metrics_{pl}.csv", index=False)
        # Save csv file (drop model object column)
        print(f"✅ Data and 5 models for prefix {pl} saved in {folder_path}", flush=True)

    results_df = pd.DataFrame(all_results)
    print(f"\n✅ All Evaluations Completed!", flush=True)

    return results_df    


def build_best_pipeline(config_dict):
    '''
    Orchestrates the entire AutoML pipeline for PPM.
    0. Initializes global parametrrs from the provided configuration dictionary.
    1. Prepare the dataset by loading, sorting and splitting the event log.
    2. Generates bucketing dataframes.
    3. Trains and evaluates models across all encodings (including the fusion one).
    4. Builds a comprehensive routing dictionary containing the overall best model and
        the best models for each individual encoding per prefix, along with all metrics.
    5. Creates and saves the final routing dictionary for the test/inference phase.

    Args:
        - config_dict (dict): A dictionary containing all the parameters needed for set_global_parameters().

    Returns:
        - tuple:
            - routing_dict (dict): A nested dictionary to be used during inference and baseline comparison. 
                                   Maps prefix -> {'encoders_dict', 'by_encoding', 'best_overall'}.
            - results_df (pd.DataFrame) : The full dataframe containing all evaluations.
    '''

    # # 0. Initilize global parameters
    print("Initializing global parameters...", flush=True)
    set_global_parameters(**config_dict)

    global METRIC_TO_OPTIMIZE, MIN_PREFIX_LENGTH, TIME_BUDGET_PER_MODEL
    target_metric = METRIC_TO_OPTIMIZE
    start_length = MIN_PREFIX_LENGTH
    time_budget = TIME_BUDGET_PER_MODEL

    custom_encoder_configs = config_dict.get('encoder_configs', None)

    print(f"\n{'*'*50}", flush=True)
    print(f"STARTING AUTOML BUCKETING PIPELINE", flush=True)
    print(f"Optimizing target metric: {target_metric}", flush=True)
    print(f"{'*'*50}\n", flush=True)

    # 1. Prepare dataset
    dfs = prepare_dataset()

    # 2. Generate fusion dataframe (bucketing)
    fusion_dfs = run_automl_bucketing(dfs, start_length=start_length, encoder_configs=custom_encoder_configs)

    # ## START TEST TODO CANCEL
    # print("⏳ Loading saved DataFrames...", flush=True)
    # with open(f"saved_data{N_EXP}/fusion_dfs.pkl", "rb") as f:
    #     fusion_dfs = pickle.load(f)
    # print("✅ Data loaded! Resume training...", flush=True)
    # ### END TEST TODO CANCEL

    # 3. Train and evaluate all combinations
    results_df = evaluate_and_select_best_models(fusion_dfs=fusion_dfs, dfs=dfs, time_budget_per_model=time_budget, metric_to_optimize=target_metric)

    # ### TODO CANCEL
    # print("⏳ Reloading saved results...")
    # all_results = []
    # for pkl_file in glob.glob(f"saved_data{N_EXP}/pl_*/models_*.pkl"):
    #     with open(pkl_file, "rb") as f:
    #         prefix_df = pickle.load(f)
    #         all_results.append(prefix_df)
    # results_df = pd.concat(all_results, ignore_index=True)
    # print("✅ results_df successfully reloaded.")
    # ### TODO CANCEL

    # 4. Select the best model for each prefix length
    routing_dict = {}
    print(f"\n{'='*40}", flush=True)
    print(f"BUILDING ROUTING DICTIONARY (Target: {target_metric.upper()})", flush=True)
    print(f"\n{'='*40}", flush=True)

    # List of metrics to extract and save
    metrics_list = ['Accuracy', 'AUC', 'Recall', 'Precision', 'F1', 'Macro_f1', 'Kappa', 'MCC']

    # Iterate through each unique prefix evaluated
    for pl in results_df['prefix'].unique():
        prefix_results = results_df[results_df['prefix'] == pl] # Filter result for the current prefix
        feat_dict = fusion_dfs[pl]['feature_dict']

        # Initialize the dictionary for this prefix
        routing_dict[pl] = {
            'encoders_dict': fusion_dfs[pl]['encoders_dict'],
            'by_encoding': {},
            'best_overall': {}
        }

        # Save the best model for each encoding (for later baseline comparison)
        for _, row in prefix_results.iterrows():
            enc_key = row['encoding']
            # Extract column mapping
            if enc_key == 'cidx':
                cols_to_use = feat_dict['shared'] + feat_dict['sidx'] + feat_dict['cidx']
            elif enc_key == 'all':
                cols_to_use = sum(feat_dict.values(), [])
            else:
                cols_to_use = feat_dict['shared'] + feat_dict[enc_key]
            
            # Store in 'by_encoding' sub-dictionary
            routing_dict[pl]['by_encoding'][enc_key] = {
                'model_obj': row['model_obj'],
                'best_estimator': row['best_estimator'],
                'cols_to_use': cols_to_use,
                'metrics': {m: row.get(m, row.get(m.replace('_', '-'), row.get(m.lower(), None))) for m in metrics_list}
            }

        # Identify and save the overall best model across all encodings
        metric_col_map = {'accuracy': 'Accuracy', 'roc_auc': 'AUC', 'f1': 'F1', 'macro_f1': 'Macro_f1'}
        df_metric = metric_col_map.get(target_metric, target_metric.capitalize())
        # If the column is not found, search ignoring uppercase/lowercase and hyphens
        if df_metric not in prefix_results.columns:
            for col in prefix_results.columns:
                if col.lower().replace('-', '_') == target_metric.lower().replace('-', '_'):
                    df_metric = col
                    break

        best_idx = prefix_results[df_metric].idxmax()
        best_row = prefix_results.loc[best_idx]
        best_enc = best_row['encoding']

        routing_dict[pl]['best_overall'] = {
            'encoding': best_enc,
            'model_obj': best_row['model_obj'],
            'best_estimator': best_row['best_estimator'],
            'cols_to_use': routing_dict[pl]['by_encoding'][best_enc]['cols_to_use'],
            'metrics': {m: best_row.get(m, best_row.get(m.replace('_', '-'), best_row.get(m.lower(), None))) for m in metrics_list}
        }

        print_green(f"Prefix {pl}: Best overall -> {best_enc.upper()} | {df_metric}: {best_row[df_metric]:.4f}")

    # 5. Save the final dictionary to disk
    # pkl
    os.makedirs(f"saved_data{N_EXP}", exist_ok=True)
    with open(f"saved_data{N_EXP}/routing_dict.pkl", "wb") as f:
        pickle.dump(routing_dict, f) 
    # csv (without 'model_obj')
    csv_path = f"saved_data{N_EXP}/pipeline_metrics_summary.csv"
    results_df.drop(columns=['model_obj'], errors='ignore').to_csv(csv_path, index=False)

    print("\n✅ Full Pipeline Completed.", flush=True)
    print(f"Routing dictionary saved as 'saved_data{N_EXP}/routing_dict.pkl'", flush=True)
    print(f"Human-readable summary saved as '{csv_path}'", flush=True)

    return routing_dict, results_df



def evaluate_test_set(df_test, routing_dict):
    '''
    Breaks down test set in incremental prefixes, assigns each prefix to the correct bucket,
    encodes and saves predictions of 'best_overall' model and baseline models of single encoders.

    Args:
        - df_test (pd.DataFrame): The raw test dataset.
        - routing_dict (dict): The dictionary contanining the trained models and routing rules.

    Returns:
        - final_results_df (pd.DataFrame): DataFrame with predictions for each step of every trace.
    '''
    print(f"\n{'='*50}", flush=True)
    print("START DYNAMIC EVALUATION ON TEST SET", flush=True)
    print(f"{'='*50}\n", flush=True)

    available_buckets = sorted(list(routing_dict.keys()))
    max_bucket = max(available_buckets)

    # 1. Partial prefixes generation
    print("\n1. Breaking test traces into incremental prefixes...")
    all_prefixes_data = []

    # Group by case id, maintaining chronological order
    grouped_test = df_test.sort_values(by=[CASE_ID_KEY, TIMESTAMP_KEY]).groupby(CASE_ID_KEY)

    for case_id, group in grouped_test:
        trace_length = len(group)

        # Test prefixes from 2 to N-1
        for pl in range(2, trace_length):
            # Assign to the correct bucket (the smaller bucket >= pl)
            # If the prefix is longer than max_bucket, use max_bucket (truncation)
            valid_buckets = [b for b in available_buckets if b >= pl]
            target_bucket = min(valid_buckets) if valid_buckets else max_bucket
            # Truncation logic: keep the FIRST events if prefix exceeds bucket size
            if pl > target_bucket:
                sub_trace = group.iloc[:pl].head(target_bucket).copy()
            else:
                sub_trace = group.iloc[:pl].copy()
                # Explicit padding
                current_len = len(sub_trace)
                if current_len < target_bucket:
                    rows_to_add = target_bucket - current_len
                    last_row = sub_trace.iloc[[-1]].copy()
                    last_time = last_row[TIMESTAMP_KEY].iloc[0]

                    padded_rows = []
                    for i in range(rows_to_add):
                        new_row = last_row.copy()
                        new_row[ACTIVITY_KEY] = PAD_TOKEN
                        # new_row[ACTIVITY_KEY] = END_TOKEN
                        new_row[TIMESTAMP_KEY] = last_time + pd.Timedelta(seconds=i+1)
                        padded_rows.append(new_row)

                    sub_trace = pd.concat([sub_trace] + padded_rows, ignore_index=True)
                
            true_label = group[OUTCOME_KEY].iloc[pl]

            # Create a 'fake' and unique Case ID for every prefix - avoid crashes
            unique_c_id = f"{case_id}_pl_{pl}"
            sub_trace[CASE_ID_KEY] = unique_c_id

            all_prefixes_data.append({
                'original_case_id': case_id,
                'unique_case_id': unique_c_id,
                'actual_length': pl,
                'target_bucket': target_bucket,
                'true_label': true_label,
                'raw_dataframe': sub_trace
            })
    print(f"Generated {len(all_prefixes_data)} prefixes from {df_test[CASE_ID_KEY].nunique()} original cases.")

    # 2. Group by bucket and encoding
    results_list = []
    prefixes_by_bucket = {}
    for p in all_prefixes_data:
        prefixes_by_bucket.setdefault(p['target_bucket'], []).append(p)
    
    print("\n2. Encoding and inference for each bucket...")
    for bucket in available_buckets:
        if bucket not in prefixes_by_bucket:
            continue
        bucket_data = prefixes_by_bucket[bucket]
        unique_cases_in_bucket = len(set(item['original_case_id'] for item in bucket_data))
        print(f"Processing bucket {bucket} ({len(bucket_data)} prefixes from {unique_cases_in_bucket} original cases)")
        # Merge all sub-dataframes into one large dataframe for bacth encoding
        df_bucket_raw = pd.concat([item['raw_dataframe'] for item in bucket_data], ignore_index=True)
        # Load configuration from routing_dict
        bucket_config = routing_dict[bucket]
        enc_dict = bucket_config['encoders_dict']
        # Generate fusion dataframe applied to these prefixes (freeze=True)
        f_test_bucket, feat_dict, _ = generate_fusion_dataframe(
            df=df_bucket_raw,
            prefix_length=bucket,
            freeze=True,
            encoders_dict=enc_dict
        )

        # 3. Predictions (Vectorized Batch + Ensemble)
        
        # Save metadata to preserve the original order
        meta_df = pd.DataFrame(bucket_data)
        
        # ----- Best overall model prediction -----
        best_conf = bucket_config['best_overall']
        X_best = f_test_bucket.reindex(columns=best_conf['cols_to_use'], fill_value=0)
        X_best.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', str(col)) for col in X_best.columns]
        
        # Vectorized inference on the best model
        f_test_bucket['Pred_Best'] = best_conf['model_obj'].predict(X_best)
        probs_best = best_conf['model_obj'].predict_proba(X_best)
        f_test_bucket['Prob_Array_Best'] = probs_best.tolist()
        f_test_bucket['Confidence_Best'] = probs_best.max(axis=1)
        f_test_bucket['Best_Model_Encoding'] = best_conf['encoding']

        # ----- Baseline models prediction & Ensemble Collection -----
        ensemble_preds = []
        
        for enc_key, enc_conf in bucket_config['by_encoding'].items():
            X_base = f_test_bucket.reindex(columns=enc_conf['cols_to_use'], fill_value=0)
            X_base.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', str(col)) for col in X_base.columns]
            
            # Label Prediction
            preds = enc_conf['model_obj'].predict(X_base)
            f_test_bucket[f'Pred_{enc_key.upper()}'] = preds
            ensemble_preds.append(preds)
            
            # Probability Prediction (with Try/Except for safety)
            try:
                probs = enc_conf['model_obj'].predict_proba(X_base)
                f_test_bucket[f'Prob_Array_{enc_key.upper()}'] = probs.tolist()
                f_test_bucket[f'Confidence_{enc_key.upper()}'] = probs.max(axis=1)
            except AttributeError:
                classes = enc_conf['model_obj'].classes_
                pseudo_probs = (np.array(preds)[:, None] == classes).astype(float)                
                f_test_bucket[f'Prob_Array_{enc_key.upper()}'] = pseudo_probs.tolist()                
                f_test_bucket[f'Confidence_{enc_key.upper()}'] = 1.0

        # ----- ENSEMBLE LOGIC -----
        # Prediction matrix (N_rows x N_baseline_models)
        pred_matrix = np.column_stack(ensemble_preds)
        # 1. HARD VOTING (Always possible to calculate for all buckets)
        f_test_bucket['Pred_Ensemble_Hard'] = pd.DataFrame(pred_matrix).mode(axis=1)[0].values

        # ----- Final compilation and safe merge -----
        f_test_bucket = f_test_bucket.rename(columns={CASE_ID_KEY: 'unique_case_id'})
        meta_df['unique_case_id'] = meta_df['unique_case_id'].astype(str)
        f_test_bucket['unique_case_id'] = f_test_bucket['unique_case_id'].astype(str)     
        # Merge metadata and predictions to keep everything aligned
        merged_results = pd.merge(meta_df, f_test_bucket, on='unique_case_id', how='left')
        # Rename for the final CSV
        merged_results = merged_results.rename(columns={
            'original_case_id': 'Case_ID',
            'actual_length': 'Prefix_Length',
            'target_bucket': 'Assigned_Bucket',
            'true_label': 'True_Label'
        })

        # Dynamic column extraction for the dump
        cols_to_keep = ['Case_ID', 'Prefix_Length', 'Assigned_Bucket', 'True_Label', 
                        'Best_Model_Encoding', 'Pred_Best', 'Prob_Array_Best', 'Confidence_Best',
                        'Pred_Ensemble_Hard']     
        for enc_key in bucket_config['by_encoding'].keys():
            cols_to_keep.extend([f'Pred_{enc_key.upper()}', f'Prob_Array_{enc_key.upper()}', f'Confidence_{enc_key.upper()}'])
        
        final_bucket_df = merged_results[cols_to_keep]
        # Convert to dictionary to extend the list (compatible with your step 4)
        results_list.extend(final_bucket_df.to_dict('records'))
        ###

    # 4. Final DataFrame compilation
    final_results_df = pd.DataFrame(results_list)

    # Storage
    os.makedirs(f"saved_data{N_EXP}/test_results", exist_ok=True)
    filename = "detailed_predictions"
    final_results_df.to_csv(f"saved_data{N_EXP}/test_results/{filename}.csv", index=False)
    print(f"\n✅ Evaluation completed. Results saved in {filename}")

    return final_results_df



# TODO predict_single_trace_real_time



def run_end_to_end_pipeline(config_dict, load_routing_path=None, load_results_path=None):
    '''
    Orchestrates the entire pipeline:
        1. Training and Validation (selection of the best models)
        2. Evaluation on Test Set
    
    Args:
        - config_dict (dict): A dictionary containing all the parameters needed for set_global_parameters().
        - load_routing_path (str, optional): If provided, skips training and loads saved models 
                                            (e.g. 'saved_data/routing_dict.pkl'). Defaults to None.
        - load_results_path (str, optional): CSV path with validation results 
                                            (e.g. 'saved_data/pipeline_metrics_summary.csv'). Defaults to None.

    Returns:
        - tuple:
            - routing_dict (dict): A nested dictionary to be used during inference and baseline comparison. 
                                   Maps prefix -> {'encoders_dict', 'by_encoding', 'best_overall'}.
            - results_df (pd.DataFrame): The full dataframe containing all evaluations from the Train/Validation phase.
            - test_results_df (pd.DataFrame): The dataframe contanining the detailed predictions on the Test Set,
                                                comparing the 'best_overall' model against the single-encoder baselines
                                                for each step of every trace.
    '''
    print(f"\n{'*'*50}", flush=True)
    print("START END-TO-END PIPELINE", flush=True)
    print(f"{'*'*50}\n", flush=True)

    # Initialize global parameters
    set_global_parameters(**config_dict)

    # 1. Loading or training
    if load_routing_path and os.path.exists(load_routing_path):
        print(f"⏩ load_routing_path paratmeter detected. Skipping training...")
        print(f"Loading routing_dict from: {load_routing_path}")
        with open(load_routing_path, "rb") as f:
            routing_dict = pickle.load(f)
        
        if load_results_path and os.path.exists(load_results_path):
            print(f"Loading results_df from {load_results_path}")
            results_df = pd.read_csv(load_results_path, sep=CSV_SEPARATOR)
        else:
            results_df = pd.DataFrame() # Empty if not provided
    else:   # Training pipeline
        routing_dict, results_df = build_best_pipeline(config_dict=config_dict)

    # 2. Retrieve test set
    dfs = prepare_dataset(verbose=False)
    df_test = dfs.get('test', None)

    # If df_test is None or empty, stop pipeline
    if df_test is None or df_test.empty:
        print_red("No Test Set available. Pipeline stopped.")
        return routing_dict, results_df, None

    # 3. Evaluation
    test_results_df = evaluate_test_set(df_test, routing_dict)

    print("\n✅ Pipeline End-to-End successfully completed.")

    return routing_dict, results_df, test_results_df
