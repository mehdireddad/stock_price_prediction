import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import yfinance as yf

def fetch_data(ticker, start_date, end_date):
    """Fetches stock data from Yahoo Finance."""
    data = yf.download(ticker, start=start_date, end=end_date)
    return data

def preprocess_data(data):
    """Basic data preprocessing."""
    data['Prediction'] = data['Close'].shift(-1)
    data.dropna(inplace=True)
    return data

def train_model(data):
    """Trains a simple linear regression model."""
    X = data[['Close']]
    y = data['Prediction']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    return model, X_test, y_test

def evaluate_model(model, X_test, y_test):
    """Evaluates the model's performance."""
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    print(f"Mean Squared Error: {mse}")

def main():
    """Main function to run the stock prediction."""
    ticker = 'AAPL'
    start_date = '2020-01-01'
    end_date = '2023-01-01'
    
    # Fetch and preprocess data
    stock_data = fetch_data(ticker, start_date, end_date)
    processed_data = preprocess_data(stock_data)
    
    # Train the model
    model, X_test, y_test = train_model(processed_data)
    
    # Evaluate the model
    evaluate_model(model, X_test, y_test)
    
    # Predict the next day's price
    last_close = processed_data['Close'].iloc[-1]
    prediction = model.predict([[last_close]])
    print(f"Predicted next day's closing price for {ticker}: {prediction[0]}")

if __name__ == "__main__":
    main()
