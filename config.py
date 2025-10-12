# -- Data Parameters --
TICKER = "CBA.AX"
START_DATE = "2020-01-01"
END_DATE = "2023-12-31"
N_STEPS = 60  # Number of days in a sequence
LOOKUP_STEP = 5  # Number of days to predict into the future
FEATURE_COLUMNS = ['Open', 'High', 'Low', 'Close', 'Volume']
TEST_SIZE = 0.2
SPLIT_BY_DATE = True
SHUFFLE = True

# -- Model Parameters --
N_LAYERS = 2
LAYER_SIZE = 128
LAYER_TYPE = 'GRU'  # Can be 'LSTM', 'GRU', or 'RNN'
DROPOUT_RATE = 0.2

# -- Training Parameters --
BATCH_SIZE = 32
EPOCHS = 50

# -- Experiment Configurations for model_tester.py --
EXPERIMENTS = [
    {"name": "LSTM_2_layers_128_units_50_epochs_batch_32", "layer_type": "LSTM", "n_layers": 2, "layer_size": 128, "epochs": 50, "batch_size": 32},
]

# -- ARIMA Parameters for Ensemble --
ARIMA_PARAMETERS = {
    "p": 1,
    "d": 1,
    "q": 1
}