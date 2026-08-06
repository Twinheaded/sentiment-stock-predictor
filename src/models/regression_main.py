import argparse
import pandas as pd
import numpy as np
from datetime import timedelta
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Your project's modules
from src.data.loader import load_and_process_data
from src.models.regression import create_dl_model
from src.evaluation.visualization import plot_backtest_and_forecast
from src.models.ensemble import run_ensemble_prediction
from src.config.loader import load_config

config = load_config("regression")

def main():
    parser = argparse.ArgumentParser(description="Stock Prediction and Analysis Tool")
    parser.add_argument("action", choices=["predict", "test", "ensemble"], help="The action to perform")
    args = parser.parse_args()

    if args.action == "predict":
        run_prediction()
    elif args.action == "test":
        run_model_tester()
    elif args.action == "ensemble":
        run_ensemble_prediction()

def run_prediction():
    """
    Runs the future prediction flow with the main DL model.
    """
    print("--- Running Future Prediction ---")
    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP,
        shuffle=config.SHUFFLE,
        split_by_date=config.SPLIT_BY_DATE
    )
    
    if not config.SPLIT_BY_DATE:
        print("Warning: Running prediction/backtest plot with SPLIT_BY_DATE=False. Backtest plot dates might not be sequential if SHUFFLE=True.")

    n_features = data["X_train"].shape[2]
    model = create_dl_model(
        n_layers=config.N_LAYERS,
        layer_size=config.LAYER_SIZE,
        layer_type=config.LAYER_TYPE,
        input_shape=(data["X_train"].shape[1], n_features),
        output_sequence_length=config.LOOKUP_STEP,
        learning_rate=config.LEARNING_RATE,
        dropout_rate=config.DROPOUT_RATE
    )
    
    callbacks = []
    if config.EARLY_STOPPING:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=config.PATIENCE, restore_best_weights=True))
    callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3, verbose=1, min_lr=1e-7))

    model.fit(
        data["X_train"], data["y_train"],
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(data["X_test"], data["y_test"]),
        callbacks=callbacks,
        shuffle=config.SHUFFLE
    )
    plot_backtest_and_forecast(model, data, config)

def run_model_tester():
    """
    Runs the model testing/experimentation flow.
    """
    print("--- Running Model Tester ---")
    
    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP,
        shuffle=config.SHUFFLE,
        split_by_date=config.SPLIT_BY_DATE
    )
    n_features = data["X_train"].shape[2]
    results = []
    
    
    callbacks = []
    if config.EARLY_STOPPING:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=config.PATIENCE, restore_best_weights=True))
    if config.LEARNING_RATE > 1e-6: # Add Plateau only if LR is not already super small
        callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3, verbose=1, min_lr=1e-7))

    for exp_config in config.EXPERIMENTS:
        print(f"--- Running Experiment: {exp_config['name']} ---")
        model = create_dl_model(
            n_layers=exp_config["n_layers"],
            layer_size=exp_config["layer_size"],
            layer_type=exp_config["layer_type"],
            input_shape=(config.N_STEPS, n_features),
            output_sequence_length=config.LOOKUP_STEP,
            learning_rate=config.LEARNING_RATE,
            dropout_rate=config.DROPOUT_RATE # Added dropout rate from config
        )
        history = model.fit(
            data["X_train"], data["y_train"],
            batch_size=exp_config["batch_size"],
            epochs=exp_config["epochs"],
            validation_data=(data["X_test"], data["y_test"]),
            callbacks=callbacks,
            shuffle=config.SHUFFLE, # Use shuffle setting from config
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