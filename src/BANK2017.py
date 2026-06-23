# Validation to select the best models for bucketing (70-15-15)
# Sample weights
# Time-Series Cross Validation
# Batch Vectorization for predictions
# Ensemble with hard e soft (when possible) voting
# Bank
# ADDED: time

# target_activities = ["O_Accepted", "A_Pending", "O_Refused", "O_Cancelled", "A_Denied", "A_Cancelled"]


import time
from functions_for_automl import *

attributes = ['ApplicationType', 'LoanGoal', 'RequestedAmount', 'CreditScore', 'MonthlyCost', 'OfferedAmount', 'NumberOfTerms']

my_custom_encoders = {
    'shared': {
        'labeling_type': LabelingType.OUTCOME,
        'attributes': attributes,
        'prefix_strategy': PrefixStrategy.ONLY_SPECIFIED,
        'case_id_key': 'Case ID',
        'activity_key': 'Activity',
        'timestamp_key': 'time:timestamp',
        'outcome_key': 'label'
    },
    'bin':  {'include_latest_payload': True},
    'freq': {'include_latest_payload': True},
    'sidx': {'include_latest_payload': True},
    'cidx': {'include_timestamps': True, 'add_time_features': True}
}

test_config = {
    'filename': 'datasets/BPIC17_O_Accepted.csv',
    'case_id_key': 'Case ID',
    'activity_key': 'Activity',
    'timestamp_key': 'time:timestamp',
    'outcome_key': 'label',
    'attributes': attributes,
    'ignore_features': ['Case ID', 'time:timestamp', 'original_index'],
    'numeric_features': ['RequestedAmount_latest', 'CreditScore_latest', 'MonthlyCost_latest', 'OfferedAmount_latest', 'NumberOfTerms_latest'],
    'train_split': 0.70,
    'validation_split': 0.15,
    'test_split': 0.15,
    'min_prefix_length': 2,
    
    'time_budget_per_model': 120,
    'metric_to_optimize': 'macro_f1',

    'encoder_configs': my_custom_encoders,
    'n_quantiles': 5,
    'csv_separator': ';',
    'validation_method': 'time_series_cross',
    'n_exp': 'BANK2017',
    'target_activities': ["A_Pending", "A_Denied", "A_Cancelled"]
}

print("\nStart pipeline execution...")
start_time = time.time()

run_end_to_end_pipeline(config_dict=test_config)

end_time = time.time()

total_seconds = end_time - start_time
hours = int(total_seconds // 3600)
minutes = int((total_seconds % 3600) // 60)
seconds = int(total_seconds % 60)

print_green("\nTEST ENDED. Check 'saved_data'")
if hours > 0:
    print_green(f"⏱️ Total execution time: {hours}h {minutes}m {seconds}s")
else:
    print_green(f"⏱️ Total execution time: {minutes}m {seconds}s")