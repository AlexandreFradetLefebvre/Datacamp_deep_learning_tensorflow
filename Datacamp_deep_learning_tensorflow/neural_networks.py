import pandas as pd
import seaborn as sns
from binance.client import Client
from datetime import datetime
from keys import api_key, api_secret_key
import talib
from scipy.signal import argrelextrema
import matplotlib.pyplot as plt
import numpy as np
from collections import deque
import statsmodels.api as sm

import tensorflow as tf
from tensorflow import feature_column as fc

from keras.models import Sequential
from keras.layers import Dense

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import scale
from sklearn.metrics import r2_score


# Initialise the client
client = Client(api_key=api_key, api_secret=api_secret_key)

ticker = "BTCUSDT"

candles = client.get_historical_klines(ticker,
                                       Client.KLINE_INTERVAL_1MINUTE,
                                       start_str="2022-06-13 07:21",
                                       end_str="2022-06-14 00:00"
                                       )

candles_Dataframe = pd.DataFrame(candles)

candles_Dataframe.columns = ['Date',
                             'Open',
                             'High',
                             'Low',
                             'Close',
                             'Volume',
                             'Close time',
                             'Quote asset volume',
                             'Number of trades',
                             'Taker buy base asset volume',
                             'Taker buy quote asset volume',
                             'Can be ignored'
                             ]

candles_data_frame_date = candles_Dataframe['Date']
final_date = []

for time in candles_data_frame_date.unique():
    readable = datetime.fromtimestamp(int(time/1000))
    final_date.append(readable)

dataframe_final_date = pd.DataFrame(final_date)
dataframe_final_date.columns = ['Date and time']
final_Dataframe = pd.DataFrame(candles_Dataframe.join(dataframe_final_date))
final_Dataframe.pop('Date')
final_Dataframe.pop('Can be ignored')
final_Dataframe['Close'] = final_Dataframe['Close'].astype(float)
final_Dataframe['Low'] = final_Dataframe['Low'].astype(float)
final_Dataframe['High'] = final_Dataframe['High'].astype(float)



# Create the exponential moving average variables (21 and 50 days)
final_Dataframe['EMA_100'] = talib.EMA(final_Dataframe['Close'], timeperiod=100)
final_Dataframe['EMA_200'] = talib.EMA(final_Dataframe['Close'], timeperiod=200)
macd, macdsignal, macdhist = talib.MACD(final_Dataframe['Close'], fastperiod=12, slowperiod=26, signalperiod=9)
final_Dataframe['macd'] = macd.astype(float)
final_Dataframe['macdsignal'] = macdsignal
final_Dataframe['macdhist'] = macdhist
final_Dataframe['rsi'] = talib.RSI(final_Dataframe['Close'], timeperiod=14)
final_Dataframe['ATR'] = talib.ATR(final_Dataframe['High'], final_Dataframe['Low'], final_Dataframe['Close'], timeperiod=21)
final_Dataframe['ATRX3_up'] = (final_Dataframe['ATR'] * 3) + final_Dataframe['Close']
final_Dataframe['ATRX3_down'] = final_Dataframe['Close'] - (final_Dataframe['ATR'] * 3)


final_Dataframe = final_Dataframe.iloc[200:]

print(final_Dataframe.columns)
print(final_Dataframe.head())

# Here is the Dataframes
train_features = pd.DataFrame(final_Dataframe[['High', 'Low', 'Close', 'Volume',
                                           'Quote asset volume', 'Number of trades', 'Taker buy base asset volume',
                                           'Taker buy quote asset volume', 'EMA_100', 'EMA_200',
                                           'macd', 'macdsignal', 'macdhist', 'rsi', 'ATR', 'ATRX3_up',
                                           'ATRX3_down']].iloc[:751], dtype=float)

train_targets = pd.DataFrame(final_Dataframe[['Open']].iloc[1:752], dtype=float)

test_features = pd.DataFrame(final_Dataframe[['High', 'Low', 'Close', 'Volume',
                                          'Quote asset volume', 'Number of trades', 'Taker buy base asset volume',
                                          'Taker buy quote asset volume', 'EMA_100', 'EMA_200',
                                          'macd', 'macdsignal', 'macdhist', 'rsi', 'ATR', 'ATRX3_up',
                                          'ATRX3_down']].iloc[751:799], dtype=float)


test_targets = pd.DataFrame(final_Dataframe[['Open']].iloc[752:], dtype=float)

df = pd.concat([train_targets, train_features], axis=1).reindex(train_targets.index)

df = df[:-1]

# Here scale the data

scaled_train_features = scale(df[['High', 'Low', 'Close', 'Volume',
                                  'Quote asset volume', 'Number of trades', 'Taker buy base asset volume',
                                  'Taker buy quote asset volume', 'EMA_100', 'EMA_200',
                                  'macd', 'macdsignal', 'macdhist', 'rsi', 'ATR', 'ATRX3_up',
                                  'ATRX3_down']])

scaled_train_targets = scale(df['Open'])

scaled_test_features = scale(test_features[['High', 'Low', 'Close', 'Volume',
                                          'Quote asset volume', 'Number of trades', 'Taker buy base asset volume',
                                          'Taker buy quote asset volume', 'EMA_100', 'EMA_200',
                                          'macd', 'macdsignal', 'macdhist', 'rsi', 'ATR', 'ATRX3_up',
                                          'ATRX3_down']])

# Here is the model for neural networks
model = Sequential()
model.add(Dense(50,
                input_dim=scaled_train_features.shape[1],
                activation='relu'))
model.add(Dense(10, activation='relu'))
model.add(Dense(10, activation='linear'))
model.compile(optimizer='adam', loss='mse')
history = model.fit(scaled_train_features,
                    train_targets[:-1],
                    epochs=50)


train_preds = model.predict(scaled_test_features)

print(train_preds)






















































































