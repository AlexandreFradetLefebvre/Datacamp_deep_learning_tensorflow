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

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression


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

test_features = pd.DataFrame(final_Dataframe[['High', 'Low', 'Close', 'Volume',
                                          'Quote asset volume', 'Number of trades', 'Taker buy base asset volume',
                                          'Taker buy quote asset volume', 'EMA_100', 'EMA_200',
                                          'macd', 'macdsignal', 'macdhist', 'rsi', 'ATR', 'ATRX3_up',
                                          'ATRX3_down']].iloc[751:799], dtype=float)

train_targets = pd.DataFrame(final_Dataframe[['Open']].iloc[1:752], dtype=float)

test_targets = pd.DataFrame(final_Dataframe[['Open']].iloc[752:], dtype=float)

df = pd.concat([train_targets, train_features], axis=1).reindex(train_targets.index)

df = df[:-1]

model = sm.OLS(df['Open'], df[['Volume', 'Quote asset volume', 'Number of trades', 'Taker buy base asset volume',
                               'Taker buy quote asset volume', 'EMA_100', 'EMA_200',
                               'macd', 'macdsignal', 'macdhist', 'rsi', 'ATR', 'ATRX3_up',
                               'ATRX3_down']])
results = model.fit()

print(results.summary())


# Here is they arrays
# x_train_array = tf.cast(x_train_df[['High', 'Low', 'Close', 'Volume', 'Close time',
#                                     'Quote asset volume', 'Number of trades', 'Taker buy base asset volume',
#                                     'Taker buy quote asset volume', 'EMA_100', 'EMA_200',
#                                     'macd', 'macdsignal', 'macdhist', 'rsi', 'ATR', 'ATRX3_up',
#                                     'ATRX3_down']], tf.float32)
#
# y_train_array = tf.cast(x_test_df[['High', 'Low', 'Close', 'Volume', 'Close time',
#                                    'Quote asset volume', 'Number of trades', 'Taker buy base asset volume',
#                                    'Taker buy quote asset volume', 'EMA_100', 'EMA_200',
#                                    'macd', 'macdsignal', 'macdhist', 'rsi', 'ATR', 'ATRX3_up',
#                                    'ATRX3_down']], tf.float32)
#
# x_test_array = tf.cast(y_train_df['Open'], tf.float32)
# y_test_array = tf.cast(y_test_df['Open'], tf.float32)

# open_train_array = np.array(y_train_df['Open'].pct_change(), np.float32)
# open_test_array = np.array(y_test_df['Open'].pct_change(), np.float32)
# atr_array = np.array(x_train_df['ATR'].pct_change(), np.float32)
# rsi_array = np.array(x_train_df['rsi'].pct_change(), np.float32)
#
# open_train_array = open_train_array[1:]
# open_test_array = open_test_array[1:]
# atr_array = atr_array[1:].reshape(1, -1)
# rsi_array = rsi_array[1:]

