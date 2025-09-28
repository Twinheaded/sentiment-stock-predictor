import numpy as np
import pandas as pd
from datetime import timedelta

# Import our custom functions and the new config file
from data_processor import load_and_process_data
from model_builder import create_dl_model
from task_3_market_analyzer.visualizer import plot_future_forecast
import config

# This block ensures the code runs only when the script is executed directly
if __name__ == "__main__":

    # -- 1. Load and Process Data --
    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP
    )

    # -- 2. Create and Train the Model --
    n_features = data["X_train"].shape[2]

    model = create_dl_model(
        n_layers=config.N_LAYERS,
        layer_size=config.LAYER_SIZE,
        layer_type=config.LAYER_TYPE,
        input_shape=(data["X_train"].shape[1], n_features),
        output_sequence_length=config.LOOKUP_STEP
    )

    model.fit(
        data["X_train"], data["y_train"],
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(data["X_test"], data["y_test"])
    )

    # -- 3. Make a Future Forecast and Plot --
    plot_future_forecast(model, data, config)