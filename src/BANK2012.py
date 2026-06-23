# Validation to select the best models for bucketing (70-15-15)
# Sample weights
# Time-Series Cross Validation
# Batch Vectorization for predictions
# Ensemble with hard e soft (when possible) voting
# Bank
# ADDED: time

# MODIFIED !: target_activities = ["A_APPROVED-COMPLETE", "A_DECLINED-COMPLETE", "A_CANCELLED-COMPLETE", "O_ACCEPTED-COMPLETE"]

import time
from functions_for_automl import *

my_custom_encoders = {
    'shared': {
        'labeling_type': LabelingType.OUTCOME,
        'attributes': ['AMOUNT_REQ'],
        'prefix_strategy': PrefixStrategy.ONLY_SPECIFIED,
        'case_id_key': 'Case ID',
        'activity_key': 'Activity',
        'timestamp_key': 'Complete Timestamp',
        'outcome_key': 'label'
    },
    'bin':  {'include_latest_payload': True},
    'freq': {'include_latest_payload': True},
    'sidx': {'include_latest_payload': True},
    'cidx': {'include_timestamps': True, 'add_time_features': True}
}

test_config = {
    'filename': 'datasets/bank_data.csv',
    'case_id_key': 'Case ID',
    'activity_key': 'Activity',
    'timestamp_key': 'Complete Timestamp',
    'outcome_key': 'label',
    'attributes': ['AMOUNT_REQ'],
    'ignore_features': ['Case ID', 'Complete Timestamp', 'original_index'],
    'numeric_features': ['AMOUNT_REQ_latest'],
    'train_split': 0.70,
    'validation_split': 0.15,
    'test_split': 0.15,
    'min_prefix_length': 2,
    
    'time_budget_per_model': 120,
    'metric_to_optimize': 'macro_f1',

    'encoder_configs': my_custom_encoders,
    'n_quantiles': 5,
    'validation_method': 'time_series_cross',
    'n_exp': 'BANK2012_new2',
    'target_activities': ["A_APPROVED-COMPLETE", "A_DECLINED-COMPLETE", "A_CANCELLED-COMPLETE"]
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