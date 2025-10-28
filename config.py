# -- Data Parameters --
TICKER = "ANZ.AX"
START_DATE = "2020-01-01"
END_DATE = "2023-12-31"
N_STEPS = 60  # Number of days in a sequence
LOOKUP_STEP = 5  # Number of days to predict into the future
FEATURE_COLUMNS = ['Open', 'High', 'Low', 'Close', 'Volume', 'Return', 'SMA_10', 'EMA_20', 'RSI_14']
TEST_SIZE = 0.2
SPLIT_BY_DATE = True
SHUFFLE = False

# -- Model Parameters --
N_LAYERS = 2
LAYER_SIZE = 128
LAYER_TYPE = 'GRU'  # Can be 'LSTM', 'GRU', or 'RNN'
DROPOUT_RATE = 0.2

# -- Training Parameters --
BATCH_SIZE = 32
EPOCHS = 50

# Add learning rate, early stopping, and a scheduler
OPTIMIZER = 'adam'
LEARNING_RATE = 1e-3
EARLY_STOPPING = True
PATIENCE = 5

# -- Ensemble Model Parameters --
# SARIMA parameters for the ensemble model that runs on the residuals.
# To experiment, change these values and re-run `python main.py ensemble`.
# order=(p, d, q) for non-seasonal components
SARIMA_ORDER = (1, 1, 1) 
# seasonal_order=(P, D, Q, m) for seasonal components
SARIMA_SEASONAL_ORDER = (1, 1, 1, 5)

# -- Experiment Configurations for model_tester.py --
EXPERIMENTS = [
    {"name": "LSTM_2_layers_128_units_50_epochs_batch_32", "layer_type": "LSTM", "n_layers": 2, "layer_size": 128, "epochs": 20, "batch_size": 32},
]