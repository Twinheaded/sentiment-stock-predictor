import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Import our custom functions from the other files
from data_processor import load_and_process_data
from model_builder import create_dl_model

# This block ensures the code runs only when the script is executed directly
if __name__ == "__main__":
    
    # -- 1. Define Parameters --
    TICKER = "CBA.AX"
    START_DATE = "2015-01-01"
    END_DATE = "2023-12-31"
    N_STEPS = 50      # Use 50 days of historical data to predict the next days
    LOOKUP_STEP = 15  # Predict 15 days into the future
    
    # -- 2. Load and Process Data --
    # Call the function from data_processor.py for multivariate, multistep data
    data = load_and_process_data(TICKER, START_DATE, END_DATE, n_steps=N_STEPS, lookup_step=LOOKUP_STEP)

    # -- 3. Create and Train the Model --
    n_features = data["X_train"].shape[2]
    
    # Create an LSTM model for multivariate, multistep prediction
    model = create_dl_model(
        n_layers=2, 
        layer_size=128, 
        layer_type='LSTM', 
        input_shape=(data["X_train"].shape[1], n_features),
        output_sequence_length=LOOKUP_STEP
    )
    
    # Train the model
    model.fit(
        data["X_train"], data["y_train"],
        batch_size=64,
        epochs=20,
        validation_data=(data["X_test"], data["y_test"])
    )

    # -- 4. Make and Inverse-Transform Predictions --
    predictions = model.predict(data["X_test"])
    
    # Use the saved 'Close' scaler to transform predictions back to real prices
    close_scaler = data['scalers']['Close']
    y_test_real = close_scaler.inverse_transform(data['y_test'])
    predictions_real = close_scaler.inverse_transform(predictions)

    # -- 5. Plot the Results --
    # Calculate the correct date range for the x-axis
    # The test data starts after the training data and accounts for the sequence length
    test_start_index = len(data["X_train"]) + N_STEPS
    # Adjust the end index to match the length of our test data
    test_end_index = test_start_index + len(y_test_real)
    dates = data['df'].index[test_start_index:test_end_index]
    
    # Create a DataFrame for easier plotting
    plot_df = pd.DataFrame({
        'Actual': y_test_real[:, 0],      # We plot the first day of the actual sequence
        'Predicted': predictions_real[:, 0] # and the first day of the predicted sequence
    }, index=dates)

    plt.figure(figsize=(16,8))
    plt.title(f'Model for {TICKER} - Predicting {LOOKUP_STEP} Days Ahead')
    plt.xlabel('Date')
    plt.ylabel('Close Price AUD ($)')
    plt.plot(plot_df['Actual'], label='Actual Price')
    plt.plot(plot_df['Predicted'], label='Predicted Price')
    plt.legend()
    plt.grid(True)
    plt.show()