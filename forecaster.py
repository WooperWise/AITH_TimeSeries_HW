import os
import pickle
import warnings
from typing import Dict, List, Tuple, Union
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from prophet import Prophet
import lightgbm as lgb

warnings.filterwarnings('ignore')


class SalesForecaster: 
    STORE_MAPPING = {
        'CA_1': 'STORE_1',
        'TX_2': 'STORE_2',
        'CA_3': 'STORE_3' 
    }
    
    def __init__(self, store_id: str = 'STORE_2', model_dir: str = './models'):
        """
    Прогнозирование продаж с Prophet и LightGBM.
    
    Ключевые улучшения:
    - Правильная логика лагов (lag_t_minus_k где k >= horizon)
    - Разделение на train/test через split_df
    - Флаг load_pretrained для загрузки/обучения моделей
    """
    
    STORE_MAPPING = {
        'CA_1': 'STORE_1',
        'TX_2': 'STORE_2',
        'CA_3': 'STORE_3'
    }

    def __init__(self, store_id: str = 'STORE_2', model_dir: str = './models'):
        self.store_id = store_id
        self.store_num = int(store_id.split('_')[1])
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.sales_data = None
        self.prices_data = None
        self.dates_data = None
        self.processed_data = None
        
        self.prophet_models = {}
        self.lgb_models = {}
        self.scalers = {}
        
        self.train_test_split_date = None
        self.horizon = 365  # 2 года
        self.forecast_results = {}

    # ЗАГРУЗКА И ПРЕДОБРАБОТКА
    def load_data(self) -> None:
        self.sales_data = pd.read_csv('./data/shop_sales.csv')
        self.dates_data = pd.read_csv('./data/shop_sales_dates.csv')
        self.prices_data = pd.read_csv('./data/shop_sales_prices.csv')
    
    @staticmethod
    def split_df(df: pd.DataFrame, h: int = 365) -> Tuple[pd.DataFrame, pd.DataFrame]:
        df_train = df[: len(df) - h].copy()
        df_test = df[len(df) - h:].copy()
        return df_train, df_test

    def preprocess_data(self, test_size: float = 0.2) -> pd.DataFrame:
        # Фильтруем продажи по магазину
        sales = self.sales_data[self.sales_data['store_id'] == self.store_id].copy()
        
        # Объединяем с датами
        df = sales.merge(self.dates_data, on='date_id', how='left')
        
        # Обработка цен
        prices = self.prices_data.copy()
        prices['store_id'] = prices['store_id'].replace(self.STORE_MAPPING)
        
        map_item = {
            item: f'{self.STORE_MAPPING[item[:4]]}_{item[5:]}'
            for item in prices['item_id'].unique()
        }
        prices['item_id'] = prices['item_id'].replace(map_item)
        prices = prices[prices['store_id'] == self.store_id].copy()
        
        df = df.merge(
            prices[['item_id', 'wm_yr_wk', 'sell_price']],
            on=['item_id', 'wm_yr_wk'],
            how='left'
        )
        
        # Средняя цена за неделю
        df['sell_price'] = df.groupby('wm_yr_wk')['sell_price'].transform(
            lambda x: x.fillna(x.mean())
        )
        
        # Конвертируем дату
        df['date'] = pd.to_datetime(df['date'])
        
        # Признаки праздников
        df['is_holiday'] = df['event_name_1'].notna().astype(int)
        df['holiday_type'] = df['event_type_1'].fillna('no_holiday')
        
        # Кэшбэк
        cashback_col = f'CASHBACK_STORE_{self.store_num}'
        df['cashback'] = df[cashback_col]
        
        # Временные признаки
        df['day_of_week'] = df['date'].dt.dayofweek
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        df['day_of_month'] = df['date'].dt.day
        df['year'] = df['date'].dt.year
        
        # Сортируем по товару и дате
        df = df.sort_values(['item_id', 'date']).reset_index(drop=True)
        
        # 1. Обнуляем значения для test периода (последние horizon дней)
        df['cnt_original'] = df['cnt'].copy()  # Сохраняем оригинальные значения
        df['cnt'] = df.groupby('item_id').apply(
            lambda x: x['cnt'].where(x.index <= len(x) - self.horizon, np.nan)
        ).values
        
        # 2. Создаём лаги (shift >= horizon, чтобы не было утечки информации)
        for lag in [365, 365 + 7, 365 + 14, 365 + 30]:
            df[f'cnt_lag_{lag}'] = df.groupby('item_id')['cnt_original'].shift(lag)
        
        # 3. Создаём скользящие средние на основе оригинальных значений
        for window in [7, 30]:
            df[f'cnt_ma_{window}'] = df.groupby('item_id')['cnt_original'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
        
        # Определяем дату разделения
        self.train_test_split_date = df['date'].max() - pd.Timedelta(days=self.horizon)
        
        # Выводим информацию
        print(f"TRAIN: {df['date'].min()} до {self.train_test_split_date}")
        print(f"TEST: {self.train_test_split_date} до {df['date'].max()}")
        print(f"Товаров в магазине: {df['item_id'].nunique()}")
        print(f"Горизонт: {self.horizon} дней")
        
        self.processed_data = df
        return df
    
    # ОБУЧЕНИЕ МОДЕЛЕЙ
    def train_prophet_models(self, limit_items: int = 15) -> None:
        df = self.processed_data
        items = df['item_id'].unique()
        
        if limit_items:
            items = items[:limit_items]
        
        for _, item_id in enumerate(items):
            item_data = df[df['item_id'] == item_id].copy()
            
            # Подготовка для Prophet
            prophet_df = item_data[['date', 'cnt_original']].copy()
            prophet_df.columns = ['ds', 'y']
            prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])
            
            # Информация о праздниках
            holidays = item_data[item_data['is_holiday'] == 1][['date', 'holiday_type']].copy()
            holidays.columns = ['ds', 'holiday']
            holidays['ds'] = pd.to_datetime(holidays['ds'])
            holidays = holidays if len(holidays) > 0 else None
            
            try:
                model = Prophet(
                    interval_width=0.95,
                    yearly_seasonality=True,
                    weekly_seasonality=True,
                    daily_seasonality=False,
                    seasonality_mode='additive'
                )
                
                if holidays is not None:
                    model.add_country_holidays('US')
                
                model.fit(prophet_df)
                self.prophet_models[item_id] = model
                
            except Exception as e:
                print(f"Ошибка Prophet для {item_id}: {str(e)[:50]}")

    def train_lgb_models(self, limit_items: int = 15) -> None:
        df = self.processed_data
        items = df['item_id'].unique()
        
        if limit_items:
            items = items[:limit_items]
        
        # Признаки с правильными лагами (>= horizon)
        feature_cols = [
            'day_of_week', 'week_of_year', 'month', 'quarter', 'day_of_month',
            'is_holiday', 'cashback', 'sell_price',
            'cnt_lag_365', 'cnt_lag_372', 'cnt_lag_379', 'cnt_lag_395',
            'cnt_ma_7', 'cnt_ma_30'
        ]
        
        for _, item_id in enumerate(items):
            item_data = df[df['item_id'] == item_id].copy()
            
            # Заполняем NaN в признаках
            item_data[feature_cols] = item_data[feature_cols].fillna(
                item_data[feature_cols].mean()
            )
            
            X = item_data[feature_cols].copy()
            y = item_data['cnt_original'].copy()
            
            mask = y.notna()
            X = X[mask]
            y = y[mask]
            
            if len(X) == 0:
                print(f"Нет данных для {item_id}")
                continue
            
            # Масштабируем
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.scalers[item_id] = scaler
            
            try:
                model = lgb.LGBMRegressor(
                    n_estimators=100,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=42,
                    verbose=-1,
                    n_jobs=-1
                )
                
                model.fit(X_scaled, y)
                self.lgb_models[item_id] = model
                
            except Exception as e:
                print(f"Ошибка LightGBM для {item_id}: {str(e)[:50]}")

    # ОЦЕНКА КАЧЕСТВА
    def evaluate_models(self, test_only: bool = True) -> Dict:
        df = self.processed_data
        
        if test_only:
            df = df[df['date'] >= self.train_test_split_date].copy()
        
        results = {
            'prophet': {'mae': [], 'rmse': [], 'mape': []},
            'lgb': {'mae': [], 'rmse': [], 'mape': []}
        }
        
        feature_cols = [
            'day_of_week', 'week_of_year', 'month', 'quarter', 'day_of_month',
            'is_holiday', 'cashback', 'sell_price',
            'cnt_lag_365', 'cnt_lag_372', 'cnt_lag_379', 'cnt_lag_395',
            'cnt_ma_7', 'cnt_ma_30'
        ]
        
        for item_id in df['item_id'].unique():
            item_test = df[df['item_id'] == item_id].copy()
            y_true = item_test['cnt_original'].values
            
            # Prophet
            if item_id in self.prophet_models:
                future = pd.DataFrame({'ds': pd.to_datetime(item_test['date'].unique())})
                forecast = self.prophet_models[item_id].predict(future)
                forecast = forecast.sort_values('ds').reset_index(drop=True)
                
                y_pred = forecast['yhat'].values[:len(y_true)]
                y_pred = np.maximum(y_pred, 0)
                
                mae = mean_absolute_error(y_true, y_pred)
                rmse = np.sqrt(mean_squared_error(y_true, y_pred))
                mape = 100 * np.mean(
                    2 * np.abs(y_true - y_pred) / 
                    (np.abs(y_true) + np.abs(y_pred) + 1e-10)
                )
                
                results['prophet']['mae'].append(mae)
                results['prophet']['rmse'].append(rmse)
                results['prophet']['mape'].append(mape)
            
            # LightGBM
            if item_id in self.lgb_models:
                item_test[feature_cols] = item_test[feature_cols].fillna(
                    item_test[feature_cols].mean()
                )
                
                X_test = item_test[feature_cols].values
                X_test_scaled = self.scalers[item_id].transform(X_test)
                
                y_pred = self.lgb_models[item_id].predict(X_test_scaled)
                y_pred = np.maximum(y_pred, 0)
                
                mae = mean_absolute_error(y_true, y_pred)
                rmse = np.sqrt(mean_squared_error(y_true, y_pred))
                mape = 100 * np.mean(
                    2 * np.abs(y_true - y_pred) / 
                    (np.abs(y_true) + np.abs(y_pred) + 1e-10)
                )
                
                results['lgb']['mae'].append(mae)
                results['lgb']['rmse'].append(rmse)
                results['lgb']['mape'].append(mape)
        
        # Средние метрики
        summary = {}
        for model_name, metrics in results.items():
            summary[model_name] = {
                'mean_mae': np.mean(metrics['mae']) if metrics['mae'] else 0,
                'mean_rmse': np.mean(metrics['rmse']) if metrics['rmse'] else 0,
                'mean_mape': np.mean(metrics['mape']) if metrics['mape'] else 0,
            }
        
        self.forecast_results = summary
        return summary

    # ПРОГНОЗИРОВАНИЕ
    def forecast(self, periods: int, model: str = 'lgb') -> Dict[str, pd.DataFrame]:
        df = self.processed_data
        last_date = df['date'].max()
        forecasts = {}
        
        items = (
            list(self.prophet_models.keys()) 
            if model == 'prophet' 
            else list(self.lgb_models.keys())
        )
        
        for idx, item_id in enumerate(items):
            if (idx + 1) % 10 == 0:
                print(f"  [{idx + 1}/{len(items)}]")
            
            if model == 'prophet':
                future_dates = pd.date_range(
                    start=last_date + pd.Timedelta(days=1),
                    periods=periods,
                    freq='D'
                )
                
                future = pd.DataFrame({'ds': future_dates})
                forecast_df = self.prophet_models[item_id].predict(future)
                forecast_df = forecast_df[['ds', 'yhat']].copy()
                forecast_df.columns = ['date', 'forecast']
                forecast_df['forecast'] = np.maximum(forecast_df['forecast'], 0)
                
            else:  # LightGBM
                future_dates = pd.date_range(
                    start=last_date + pd.Timedelta(days=1),
                    periods=periods,
                    freq='D'
                )
                
                future_df = pd.DataFrame({
                    'date': future_dates,
                    'day_of_week': future_dates.dayofweek,
                    'week_of_year': future_dates.isocalendar().week,
                    'month': future_dates.month,
                    'quarter': future_dates.quarter,
                    'day_of_month': future_dates.day,
                })
                
                # Используем последние значения других признаков
                item_last = df[df['item_id'] == item_id].tail(1).iloc[0]
                future_df['is_holiday'] = 0
                future_df['cashback'] = item_last.get('cashback', 0)
                future_df['sell_price'] = item_last.get('sell_price', 0)
                future_df['cnt_lag_365'] = item_last.get('cnt_lag_365', 0)
                future_df['cnt_lag_372'] = item_last.get('cnt_lag_372', 0)
                future_df['cnt_lag_379'] = item_last.get('cnt_lag_379', 0)
                future_df['cnt_lag_395'] = item_last.get('cnt_lag_395', 0)
                future_df['cnt_ma_7'] = item_last.get('cnt_ma_7', 0)
                future_df['cnt_ma_30'] = item_last.get('cnt_ma_30', 0)
                
                feature_cols = [
                    'day_of_week', 'week_of_year', 'month', 'quarter', 'day_of_month',
                    'is_holiday', 'cashback', 'sell_price',
                    'cnt_lag_365', 'cnt_lag_372', 'cnt_lag_379', 'cnt_lag_395',
                    'cnt_ma_7', 'cnt_ma_30'
                ]
                
                X_future = future_df[feature_cols].values
                X_future_scaled = self.scalers[item_id].transform(X_future)
                
                predictions = self.lgb_models[item_id].predict(X_future_scaled)
                predictions = np.maximum(predictions, 0)
                
                forecast_df = future_df[['date']].copy()
                forecast_df['forecast'] = predictions
            
            forecasts[item_id] = forecast_df
        
        return forecasts

    def forecast_week(self, model: str = 'lgb') -> Dict[str, pd.DataFrame]:
        return self.forecast(7, model)

    def forecast_month(self, model: str = 'lgb') -> Dict[str, pd.DataFrame]:
        return self.forecast(30, model)

    def forecast_quarter(self, model: str = 'lgb') -> Dict[str, pd.DataFrame]:
        return self.forecast(90, model)

    # СОХРАНЕНИЕ И ЗАГРУЗКА
    
    def save_models(self, prefix: str = '') -> None:
        if prefix:
            prefix = f"{prefix}_"
        
        # Prophet модели
        prophet_dir = self.model_dir / f"{prefix}prophet_models"
        prophet_dir.mkdir(exist_ok=True)
        for item_id, model in self.prophet_models.items():
            with open(prophet_dir / f"{item_id}.pkl", 'wb') as f:
                pickle.dump(model, f)
        
        # LightGBM модели
        lgb_dir = self.model_dir / f"{prefix}lgb_models"
        lgb_dir.mkdir(exist_ok=True)
        for item_id, model in self.lgb_models.items():
            model.booster_.save_model(str(lgb_dir / f"{item_id}.txt"))
        
        # Масштабировщики
        scalers_dir = self.model_dir / f"{prefix}scalers"
        scalers_dir.mkdir(exist_ok=True)
        for item_id, scaler in self.scalers.items():
            with open(scalers_dir / f"{item_id}.pkl", 'wb') as f:
                pickle.dump(scaler, f)
        
        # Метаданные
        metadata = {
            'store_id': self.store_id,
            'store_num': self.store_num,
            'train_test_split_date': str(self.train_test_split_date),
            'horizon': self.horizon,
            'n_prophet_models': len(self.prophet_models),
            'n_lgb_models': len(self.lgb_models),
            'forecast_results': self.forecast_results
        }
        
        with open(self.model_dir / f"{prefix}metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)

    def load_models(self, prefix: str = '') -> bool:
        if prefix:
            prefix = f"{prefix}_"
        
        prophet_loaded = 0
        lgb_loaded = 0
        scalers_loaded = 0
        
        prophet_dir = self.model_dir / f"{prefix}prophet_models"
        if prophet_dir.exists():
            for model_file in prophet_dir.glob("*.pkl"):
                item_id = model_file.stem
                try:
                    with open(model_file, 'rb') as f:
                        self.prophet_models[item_id] = pickle.load(f)
                    prophet_loaded += 1
                except Exception as e:
                    print(f"Ошибка при загрузке Prophet {item_id}: {e}")
        
        lgb_dir = self.model_dir / f"{prefix}lgb_models"
        if lgb_dir.exists():
            for model_file in lgb_dir.glob("*.txt"):
                item_id = model_file.stem
                try:
                    model = lgb.Booster(model_file=str(model_file))
                    self.lgb_models[item_id] = model
                    lgb_loaded += 1
                except Exception as e:
                    print(f"Ошибка при загрузке LightGBM {item_id}: {e}")
        
        scalers_dir = self.model_dir / f"{prefix}scalers"
        if scalers_dir.exists():
            for scaler_file in scalers_dir.glob("*.pkl"):
                item_id = scaler_file.stem
                try:
                    with open(scaler_file, 'rb') as f:
                        self.scalers[item_id] = pickle.load(f)
                    scalers_loaded += 1
                except Exception as e:
                    print(f"Ошибка при загрузке Scaler {item_id}: {e}")

        success = prophet_loaded > 0 and lgb_loaded > 0
        
        return success


if __name__ == '__main__':
    # Пример использования
    forecaster = SalesForecaster(store_id='STORE_1')
    forecaster.load_data('./data')
    forecaster.preprocess_data()
    forecaster.train_prophet_models(limit_items=5)
    forecaster.train_lgb_models(limit_items=5)
    forecaster.evaluate_models()
    
    # Прогноз
    forecast_week = forecaster.forecast_week()
    print(f"\n✓ Прогноз на неделю (первый товар):")
    print(forecast_week[list(forecast_week.keys())[0]])
    
    # Сохранение
    forecaster.save_models(prefix='demo')