import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import numpy as np
from datetime import timedelta
import pandas_ta as ta

def plot_candlestick_chart(df, ticker, n_days=1):
    """
    Displays a candlestick chart for the given stock data.
    """
    # ... (rest of the function remains the same)
    ohlc_aggregation = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last'
    }
    resampled_df = df.resample(f'{n_days}D').agg(ohlc_aggregation)
    resampled_df.dropna(inplace=True)
    mpf.plot(
        resampled_df,
        type='candle',
        style='yahoo',
        title=f'{ticker} Candlestick Chart ({n_days}-Day Period)',
        ylabel='Price ($)',
        volume=False
    )

def plot_price_distribution_boxplot(df, ticker, n_days=21):
    """
    Displays a boxplot showing the distribution of the 'Close' price.
    """
    # ... (rest of the function remains the same)
    close_prices = df['Close']
    num_windows = len(close_prices) // n_days
    trimmed_prices = close_prices[:num_windows * n_days]
    reshaped_prices = trimmed_prices.values.reshape(num_windows, n_days)
    boxplot_df = pd.DataFrame(reshaped_prices)
    plt.figure(figsize=(16, 8))
    boxplot_df.T.boxplot()
    plt.title(f'{ticker} Price Distribution ({n_days}-Day Rolling Window)')
    plt.xlabel('Window Period')
    plt.ylabel('Price ($)')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.show()

def plot_backtest(model, data, config):
    """
    Generates and plots the backtesting results.
    """
    # Make predictions on the test set
    predictions = model.predict(data["X_test"])

    # Inverse-transform the predictions and actual values
    close_scaler = data['scalers']['Close']
    y_test_real = close_scaler.inverse_transform(data['y_test'])
    predictions_real = close_scaler.inverse_transform(predictions)

    # Align dates for plotting
    test_start_index = len(data["X_train"]) + config.N_STEPS
    test_end_index = test_start_index + len(y_test_real)
    dates = data['df'].index[test_start_index:test_end_index]

    # Create DataFrame for plotting
    plot_df = pd.DataFrame({
        'Actual': y_test_real[:, 0],
        'Predicted': predictions_real[:, 0]
    }, index=dates)

    # Plot the results
    plt.figure(figsize=(16, 8))
    plt.title(f'Backtesting: Model Performance for {config.TICKER}')
    plt.xlabel('Date')
    plt.ylabel('Close Price AUD ($)')
    plt.plot(plot_df['Actual'], label='Actual Price')
    plt.plot(plot_df['Predicted'], label='Predicted Price')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_future_forecast(model, data, config):
    """
    Generates and plots a future forecast based on the last available data.
    """
    close_scaler = data['scalers']['Close']
    
    # Get the original full dataframe
    full_df = data['df'].copy()

    # Perform the same feature engineering on the full dataframe
    # This ensures the dataframe has all the columns needed for scaling and prediction
    full_df['Return'] = full_df['Close'].pct_change()
    full_df.ta.sma(length=10, append=True, col_names=('SMA_10',))
    full_df.ta.ema(length=20, append=True, col_names=('EMA_20',))
    full_df.ta.rsi(length=14, append=True, col_names=('RSI_14',))
    full_df.ffill(inplace=True)
    full_df.dropna(inplace=True)

    # Scale all feature columns using the saved scalers from the data dictionary
    for col in config.FEATURE_COLUMNS:
        full_df[col] = data['scalers'][col].transform(full_df[[col]])

    # Extract the last N_STEPS rows of the scaled features from the full dataframe
    last_sequence_scaled = full_df[config.FEATURE_COLUMNS].tail(config.N_STEPS).values
    
    # Reshape for prediction
    last_sequence_scaled = np.expand_dims(last_sequence_scaled, axis=0)

    # Predict the future
    future_prediction_scaled = model.predict(last_sequence_scaled)
    future_prediction_real = close_scaler.inverse_transform(future_prediction_scaled)[0]

    # Generate future dates
    last_date = data['df'].index[-1]
    future_dates = [last_date + timedelta(days=x) for x in range(1, config.LOOKUP_STEP + 1)]

    # Get historical data for context
    historical_data = data['df']['Close'].iloc[-100:]

    # Plot the forecast
    plt.figure(figsize=(16, 8))
    plt.title(f'Future Forecast: Next {config.LOOKUP_STEP} Days for {config.TICKER}')
    plt.xlabel('Date')
    plt.ylabel('Close Price AUD ($)')
    plt.plot(historical_data.index, historical_data.values, label='Historical Price')
    plt.plot(future_dates, future_prediction_real, 'r-o', label=f'Forecasted Price for Next {config.LOOKUP_STEP} Days')
    plt.legend()
    plt.grid(True)
    plt.show()