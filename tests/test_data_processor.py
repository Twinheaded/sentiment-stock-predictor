import hashlib

from src.config.loader import load_config
from src.data.loader import load_and_process_data

config = load_config("regression")


def test_load_and_process_data():
    """
    Tests the load_and_process_data function to ensure it returns the correct dictionary structure
    and that the data shapes are as expected.

    Since P4 (PHI-174) it reads the committed FNSPID price file. It used to
    download a year of prices from yfinance, so the suite needed the internet
    (NEW-09).
    """
    before = hashlib.sha256(open(config.PRICE_FILE, "rb").read()).hexdigest()

    data = load_and_process_data(
        config.PRICE_FILE,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP,
        test_size=config.TEST_SIZE,
        validation_size=config.VALIDATION_SIZE,
        split_leftover=config.SPLIT_LEFTOVER,
        price_repair=config.PRICE_REPAIR,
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

    # 5. Reading leaves the committed price file exactly as it was
    assert hashlib.sha256(open(config.PRICE_FILE, "rb").read()).hexdigest() == before
