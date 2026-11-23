import os
import pandas as pd
from src.data.loader import load_and_process_data
from src.config.loader import load_config
from src.config.paths import SEQUENCE_CACHE_DIR

config = load_config("regression")

def test_load_and_process_data():
    """
    Tests the load_and_process_data function to ensure it returns the correct dictionary structure
    and that the data shapes are as expected.
    """
    # Use a small portion of the data for quick testing
    test_start_date = "2021-01-01"
    test_end_date = "2022-01-01"
    
    data = load_and_process_data(
        ticker=config.TICKER,
        start_date=test_start_date,
        end_date=test_end_date,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP,
        test_size=config.TEST_SIZE,
        validation_size=config.VALIDATION_SIZE,
        split_leftover=config.SPLIT_LEFTOVER,
    )

    # 1. Check if the returned object is a dictionary
    assert isinstance(data, dict)

    # 2. Check for the presence of all expected keys
    expected_keys = ["df", "scalers", "X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
    for key in expected_keys:
        assert key in data

    # 3. Check the shapes of the training and testing data
    # Ensure that the number of steps and features are correct
    assert data["X_train"].shape[1] == config.N_STEPS
    assert data["X_train"].shape[2] == len(config.FEATURE_COLUMNS)
    assert data["X_test"].shape[1] == config.N_STEPS
    assert data["X_test"].shape[2] == len(config.FEATURE_COLUMNS)
    
    # 4. Check if the scalers dictionary is created correctly
    assert "Close" in data["scalers"]

    # 5. Clean up the created cache file
    cache_file = os.path.join(
        SEQUENCE_CACHE_DIR, f"{config.TICKER}_{test_start_date}_{test_end_date}.csv"
    )
    if os.path.exists(cache_file):
        os.remove(cache_file)