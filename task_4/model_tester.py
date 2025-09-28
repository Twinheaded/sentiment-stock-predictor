import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.metrics import RootMeanSquaredError

from data_processor import load_and_process_data
from model_builder import create_dl_model
import config

# This block ensures the code runs only when the script is executed directly
if __name__ == "__main__":

    # -- 1. Load and Process Data --
    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS
    )
    n_features = data["X_train"].shape[2]

    # -- 2. Run Experiments from config --
    results = []

    for exp_config in config.EXPERIMENTS:
        print(f"--- Running Experiment: {exp_config['name']} ---")

        # Create the model using the config
        model = create_dl_model(
            n_layers=exp_config["n_layers"],
            layer_size=exp_config["layer_size"],
            layer_type=exp_config["layer_type"],
            input_shape=(config.N_STEPS, n_features)
        )

        # Train the model
        history = model.fit(
            data["X_train"], data["y_train"],
            batch_size=exp_config["batch_size"],
            epochs=exp_config["epochs"],
            validation_data=(data["X_test"], data["y_test"]),
            verbose=0  # Keep output clean
        )

        # Get validation metrics from the last epoch
        final_val_loss = history.history['val_loss'][-1]
        final_val_mae = history.history['val_mae'][-1]
        final_val_rmse = history.history['val_rmse'][-1]
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        print(f"Final Validation MAE: {final_val_mae:.4f}")
        print(f"Final Validation RMSE: {final_val_rmse:.4f}")

        # Store results
        results.append({
            "name": exp_config['name'],
            "validation_loss": final_val_loss,
            "validation_mae": final_val_mae,
            "validation_rmse": final_val_rmse
        })

    # -- 3. Display Results --
    print("\n--- Experiment Results ---")
    results_df = pd.DataFrame(results, columns=['name', 'validation_loss', 'validation_mae', 'validation_rmse'])
    results_df = results_df.sort_values(by="validation_loss")
    print(results_df)