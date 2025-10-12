import argparse
import pandas as pd
import numpy as np
from datetime import timedelta

from ensemble import run_ensemble_prediction
from data_processor import load_and_process_data
from model_builder import create_dl_model
from task_3_market_analyzer.visualizer import plot_backtest, plot_future_forecast
import config

def main():
    parser = argparse.ArgumentParser(description="Stock Prediction and Analysis Tool")
    parser.add_argument("action", choices=["predict", "backtest", "test", "ensemble"], help="The action to perform")
    args = parser.parse_args()

    if args.action == "predict":
        run_prediction()
    elif args.action == "backtest":
        run_backtest()
    elif args.action == "test":
        run_model_tester()
    elif args.action == "ensemble":
        run_ensemble_prediction()

def run_prediction():
    """
    Runs the future prediction flow.
    """
    print("--- Running Future Prediction ---")
    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP
    )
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
    plot_future_forecast(model, data, config)

def run_backtest():
    """
    Runs the backtesting flow.
    """
    print("--- Running Backtest ---")
    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP
    )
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
    plot_backtest(model, data, config)

def run_model_tester():
    """
    Runs the model testing/experimentation flow.
    """
    print("--- Running Model Tester ---")
    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS
    )
    n_features = data["X_train"].shape[2]
    results = []
    for exp_config in config.EXPERIMENTS:
        print(f"--- Running Experiment: {exp_config['name']} ---")
        model = create_dl_model(
            n_layers=exp_config["n_layers"],
            layer_size=exp_config["layer_size"],
            layer_type=exp_config["layer_type"],
            input_shape=(config.N_STEPS, n_features)
        )
        history = model.fit(
            data["X_train"], data["y_train"],
            batch_size=exp_config["batch_size"],
            epochs=exp_config["epochs"],
            validation_data=(data["X_test"], data["y_test"]),
            verbose=0
        )
        final_val_loss = history.history['val_loss'][-1]
        final_val_mae = history.history['val_mae'][-1]
        final_val_rmse = history.history['val_rmse'][-1]
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        print(f"Final Validation MAE: {final_val_mae:.4f}")
        print(f"Final Validation RMSE: {final_val_rmse:.4f}")
        results.append({
            "name": exp_config['name'],
            "validation_loss": final_val_loss,
            "validation_mae": final_val_mae,
            "validation_rmse": final_val_rmse
        })
    print("\n--- Experiment Results ---")
    results_df = pd.DataFrame(results, columns=['name', 'validation_loss', 'validation_mae', 'validation_rmse'])
    results_df = results_df.sort_values(by="validation_loss")
    print(results_df)

if __name__ == "__main__":
    main()