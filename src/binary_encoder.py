import pandas as pd
from enc4ppm.frequency_encoder import FrequencyEncoder

class BinaryEncoder(FrequencyEncoder):

    # Override 
    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        # Call _encode method of FrequencyEncoder
        encoded_df = super()._encode(df)
        # Take all the unique activities in the log, except the last (end-of-trace)
        activities_to_binarize = self.log_activities[:-1]
        # Add unknown activities to the list
        columns_to_modify = activities_to_binarize + [self.UNKNOWN_VAL]
        # Delete any duplicates
        columns_to_modify = list(set(columns_to_modify))
        # Check if every column to modify exists in encoded_df (safetu check)
        columns_to_modify = [col for col in columns_to_modify if col in encoded_df.columns]
        # Select all rows and filtered columns and convert the value in 0/1
        encoded_df.loc[:, columns_to_modify] = (encoded_df.loc[:, columns_to_modify] > 0).astype(int)

        return encoded_df