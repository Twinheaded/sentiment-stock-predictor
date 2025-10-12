# Set Up

For this program to work, you need to run this commands to create virtual environment and install the required dependencies
`python -m venv venv`
`pip install -r requirements.txt`

# Architecture

This document provides a high-level overview of the stock prediction project's architecture.

## 1. High-Level Architecture Overview

The application is structured as a modular pipeline with distinct components for data processing, model building, and analysis:

- **Configuration (`config.py`)**: A centralized file that holds all the parameters for data loading, model architecture, and training. This allows for easy modification of the experiment's settings without changing the core logic.
- **Data Processing (`data_processor.py`)**: This module is responsible for fetching historical stock data from Yahoo Finance, caching it locally to prevent redundant downloads, and then preprocessing it into a format suitable for training deep learning models.
- **Model Building (`model_builder.py`)**: This component defines the neural network architectures. It includes a flexible function, `create_dl_model`, that can dynamically create different types of recurrent neural networks (RNNs), such as LSTM, GRU, or SimpleRNN, with a variable number of layers and units.
- **Execution Scripts**:
  - **`stock_prediction.py`**: The main script for making future stock price predictions.
  - **`backtester.py`**: Used to evaluate the model's performance on historical data (backtesting).
  - **`task_4/model_tester.py`**: A script for running and comparing multiple experiments with different model configurations.
- **Visualization (`task_3_market_analyzer/visualizer.py`)**: A module containing functions to plot the results, including backtesting performance and future forecasts.

## 2. Main Entry Points and Core Flows

There are three primary entry points, each serving a different purpose:

1.  **Future Prediction (`stock_prediction.py`)**:

    - **Data Loading**: It starts by calling `load_and_process_data` from `data_processor.py` to get the stock data for the ticker specified in `config.py`.
    - **Model Creation and Training**: It then uses `create_dl_model` from `model_builder.py` to build a model according to the parameters in `config.py` and trains it on the historical data.
    - **Forecasting and Plotting**: Finally, it calls `plot_future_forecast` to predict the next `LOOKUP_STEP` days and visualize the forecast.

2.  **Backtesting (`backtester.py`)**:

    - The flow is similar to `stock_prediction.py`, but after training the model, it calls `plot_backtest`.
    - This function uses the trained model to make predictions on the held-out test dataset and plots these predictions against the actual historical prices to evaluate the model's accuracy.

3.  **Model Experimentation (`task_4/model_tester.py`)**:
    - This script loads the data and then iterates through a series of predefined experiments in the `EXPERIMENTS` list within `config.py`.
    - For each experiment, it creates, trains, and evaluates a model with the specified hyperparameters.
    - It prints out the validation loss, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE) for each experiment, allowing for comparison of different model architectures.

## 3. Key Dependencies and Their Purposes

The project relies on several key Python libraries, as listed in `requirements.txt`:

- **TensorFlow/Keras**: This is the core dependency for building and training the neural network models. `model_builder.py` heavily utilizes Keras's Sequential API to construct the models.
- **Pandas**: Used for data manipulation. It's central to `data_processor.py` for handling time-series data, reading CSVs, and creating DataFrames.
- **scikit-learn**: The `MinMaxScaler` from this library is used in `data_processor.py` to normalize the data before it's fed into the neural network, which is a standard practice to improve model training.
- **yfinance**: This library is used in `data_processor.py` to download historical stock data from Yahoo Finance.
- **Matplotlib & mplfinance**: These are used for all visualizations, such as candlestick charts and the plotting of prediction results in `visualizer.py`.

## 4. Data Flow Patterns

1.  **Data Ingestion and Caching**: The application first checks for a local CSV file in the `data_cache` directory. If the file for the requested ticker and date range exists, it loads the data from there. Otherwise, it downloads the data using `yfinance` and saves it as a CSV for future use. This caching mechanism is an efficient way to avoid repeated API calls to Yahoo Finance.
2.  **Data Transformation**: Once loaded, the data goes through several transformations in `data_processor.py`. The relevant feature columns are scaled to a range between 0 and 1. The data is then converted into sequences of a fixed length (`N_STEPS`), where each sequence of historical data points is paired with a future data point (`lookup_step`) that the model is trained to predict.
3.  **Data Splitting**: The generated sequences are split into training and testing sets. The default method is to split by date, which is crucial for time-series forecasting to prevent the model from seeing future data during training.
4.  **Prediction and Inverse Transformation**: After the model makes predictions, the output (which is in the scaled 0-1 range) is transformed back to its original scale using the `inverse_transform` method of the scaler saved during the preprocessing stage. This makes the predictions interpretable in real-world terms (e.g., actual stock prices).

## 5. Areas of Technical Debt or Concern

- **Code Duplication**: The files `task_3_market_analyzer/visualizer.py` and `task_3_market_analyzer/market_analyzer.py` are identical. This redundancy can lead to maintenance issues where a bug fixed in one file might be missed in the other.
- **Inconsistent Imports**: The `backtester.py` and `stock_prediction.py` scripts import visualization functions from different paths (`market_analyzer.visualizer` and `task_3_market_analyzer.visualizer`, respectively), which suggests a fragile and inconsistent project structure.
- **Bug in `plot_future_forecast`**: The version of `plot_future_forecast` in `task_3_market_analyzer/market_analyzer.py` contains a bug where it uses the last sequence from the _training_ data (`data["X_train"][-1]`) for its forecast, rather than the most recent data available. This bug is corrected in the `task_3_market_analyzer/visualizer.py` file, which correctly uses the tail end of the entire dataframe. This is another symptom of the code duplication issue.
- **Lack of a Central Entry Point**: The project has multiple scripts that can be run independently. A better design would be a single main script that takes command-line arguments to specify the desired action (e.g., `train`, `predict`, `backtest`).
- **No Unit Tests**: There are no automated tests for any of the functions. This makes it difficult to refactor the code or add new features without risking the introduction of new bugs.
- **Dependencies**: The `requirements.txt` file has a very large number of dependencies, many of which may not be necessary. A review of these dependencies could simplify the project setup.
