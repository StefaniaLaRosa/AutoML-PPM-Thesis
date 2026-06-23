# Validation to select the best models for bucketing (70-15-15)
# Sample weights
# Time-Series Cross Validation
# Batch Vectorization for predictions
# Ensemble with hard e soft (when possible) voting
# Sepsis
# MODIFIED: truncation when pl > max_bucket

import time
from functions_for_automl import *

# Complete list of all attributes
sepsis_all_attributes = [
    'Diagnose', 'DiagnosticArtAstrup', 'DiagnosticBlood', 'DiagnosticECG', 
    'DiagnosticIC', 'DiagnosticLacticAcid', 'DiagnosticLiquor', 'DiagnosticOther', 
    'DiagnosticSputum', 'DiagnosticUrinaryCulture', 'DiagnosticUrinarySediment', 
    'DiagnosticXthorax', 'DisfuncOrg', 'Hypotensie', 'Hypoxie', 'InfectionSuspected', 
    'Infusion', 'Oligurie', 'SIRSCritHeartRate', 'SIRSCritLeucos', 'SIRSCritTachypnea', 
    'SIRSCritTemperature', 'SIRSCriteria2OrMore', 'Age', 'org:group', 'CRP', 
    'LacticAcid', 'Leucocytes'
]

my_custom_encoders = {
    'shared': {
        'labeling_type': LabelingType.OUTCOME,
        'attributes': sepsis_all_attributes,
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
    'filename': 'datasets/sepsis_cases_1.csv',
    'case_id_key': 'Case ID',
    'activity_key': 'Activity',
    'timestamp_key': 'time:timestamp',
    'outcome_key': 'label',
    'attributes': sepsis_all_attributes,
    'ignore_features': [
        'Case ID', 'time:timestamp', 'original_index', 'timesincemidnight', 
        'month', 'weekday', 'hour', 'timesincelastevent', 'timesincecasestart', 
        'event_nr', 'open_cases'
    ],
    'numeric_features':  ['CRP_latest', 'LacticAcid_latest', 'Leucocytes_latest', 'Age_latest'],
    'train_split': 0.70,
    'validation_split': 0.15,
    'test_split': 0.15,
    'min_prefix_length': 2,
    
    'time_budget_per_model': 120,
    'metric_to_optimize': 'macro_f1',

    'encoder_configs': my_custom_encoders,
    'n_quantiles': 5,
    'validation_method': 'time_series_cross',
    'csv_separator': ';',
    'n_exp': 'SEPSIS'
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