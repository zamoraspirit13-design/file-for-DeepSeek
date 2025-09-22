# src/data_processing/feature_engineering.py

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import ta
from ta import add_all_ta_features
from ta.utils import dropna
import logging
from scipy import stats
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from config.model_config import FEATURE_ENGINEERING
from src.utils.logger import get_logger

logger = get_logger(__name__)

class AdvancedFeatureEngineer:
    """مهندس ميزات متقدم لإنشاء مؤشرات فنية وإحصائية"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = []
        self.feature_mapping = {}  # خريطة المؤشرات
        self.is_fitted = False
        # ✅ **التحديث: تحديد الأعمدة المتوقعة**
        self.expected_columns = ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']
        # ✅ **التحديث: الأعمدة الفعلية الموجودة في البيانات**
        self.available_columns = []
        
    def create_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """إنشاء مؤشرات فنية متقدمة"""
        # ✅ **التحديث: التحقق من الأعمدة المتاحة**
        self.available_columns = [col.lower() for col in df.columns]
        # تحديد الأعمدة الأساسية المتوفرة
        base_cols = {}
        for expected_col in self.expected_columns:
            # البحث عن العمود بأي حالة أحرف
            found_col = next((col for col in df.columns if col.lower() == expected_col), None)
            if found_col:
                base_cols[expected_col] = found_col
            else:
                logger.warning(f"⚠️ العمود المتوقع '{expected_col}' غير موجود في البيانات")
        
        # إنشاء نسخة من البيانات مع أسماء الأعمدة الموحدة
        df_features = df.copy()
        # إعادة تسمية الأعمدة إذا لزم الأمر
        rename_dict = {v: k for k, v in base_cols.items() if k != v}
        df_features.rename(columns=rename_dict, inplace=True)
        
        # المؤشرات التقليدية باستخدام ta library
        try:
            # التأكد من توفر الأعمدة المطلوبة
            required_ta_cols = ['open', 'high', 'low', 'close', 'tick_volume']
            available_ta_cols = [col for col in required_ta_cols if col in df_features.columns]
            if len(available_ta_cols) >= 4: # نحتاج على الأقل إلى 4 أعمدة
                df_features = add_all_ta_features(
                    df_features, open="open", high="high", low="low", 
                    close="close", volume="tick_volume", fillna=True
                )
            else:
                logger.warning("⚠️ بيانات غير كافية لإنشاء المؤشرات التقليدية باستخدام ta")
        except Exception as e:
            logger.warning(f"⚠️ تحذير في إنشاء المؤشرات التقليدية: {str(e)}")
        
        # مؤشرات إضافية مخصصة
        df_features = self._add_custom_indicators(df_features)
        
        # مؤشرات زمنية
        df_features = self._add_time_features(df_features)
        
        # مؤشرات تقلب
        df_features = self._add_volatility_features(df_features)
        
        # مؤشرات اتجاه
        df_features = self._add_trend_features(df_features)
        
        # مؤشرات زخم
        df_features = self._add_momentum_features(df_features)
        
        # مؤشرات حجم
        df_features = self._add_volume_features(df_features)
        
        # مؤشرات احصائية
        df_features = self._add_statistical_features(df_features)
        
        # مؤشرات تأخير
        df_features = self._add_lag_features(df_features)
        
        # مؤشرات تدوير
        df_features = self._add_rolling_features(df_features)
        
        logger.info(f"🎯 تم إنشاء {len(df_features.columns) - len([c for c in self.expected_columns if c in df_features.columns])} مؤشر فني")
        return df_features
    
    def _add_custom_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات مخصصة"""
        df = df.copy()
        
        # التأكد من توفر العمود المطلوب
        if 'close' not in df.columns:
            logger.warning("⚠️ العمود 'close' غير متوفر لإنشاء المؤشرات المخصصة")
            return df
            
        # مؤشر القوة النسبية المعدلة
        try:
            df['rsi_smooth'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi().rolling(3).mean()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'rsi_smooth': {e}")
        
        # مؤشر المتوسط المتحرك المعدل
        try:
            df['ema_20'] = ta.trend.EMAIndicator(df['close'], window=20).ema_indicator()
            df['ema_50'] = ta.trend.EMAIndicator(df['close'], window=50).ema_indicator()
            df['ema_ratio'] = df['ema_20'] / df['ema_50']
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات EMA: {e}")
        
        # مؤشر القناة العليا والسفلى
        try:
            df['upper_channel'] = df['high'].rolling(20).max()
            df['lower_channel'] = df['low'].rolling(20).min()
            df['channel_position'] = (df['close'] - df['lower_channel']) / (df['upper_channel'] - df['lower_channel'])
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات القناة: {e}")
        
        # مؤشر التسارع
        try:
            df['acceleration'] = df['close'].diff().diff()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'acceleration': {e}")
        
        # مؤشر التغير المئوي
        try:
            df['pct_change_1'] = df['close'].pct_change(1)
            df['pct_change_5'] = df['close'].pct_change(5)
            df['pct_change_20'] = df['close'].pct_change(20)
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات التغير المئوي: {e}")
        
        return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات زمنية"""
        df = df.copy()
        
        # التأكد من أن الفهرس هو datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            logger.warning("⚠️ فهرس البيانات ليس من نوع DatetimeIndex، لن يتم إنشاء مؤشرات زمنية")
            return df
            
        # ميزات الوقت
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['day_of_month'] = df.index.day
        df['month'] = df.index.month
        df['quarter'] = df.index.quarter
        
        # مؤشرات دورية
        df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['sin_day'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['cos_day'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df
    
    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات التقلب"""
        df = df.copy()
        
        # التأكد من توفر الأعمدة المطلوبة
        required_cols = ['close', 'high', 'low']
        if not all(col in df.columns for col in required_cols):
            logger.warning("⚠️ أعمدة غير كافية لإنشاء مؤشرات التقلب")
            return df
            
        # التقلب التاريخي
        for window in FEATURE_ENGINEERING['volatility_windows']:
            try:
                df[f'volatility_{window}'] = df['close'].pct_change().rolling(window).std()
                df[f'volatility_ratio_{window}'] = df[f'volatility_{window}'] / df[f'volatility_{window}'].mean()
            except Exception as e:
                logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات التقلب لفترة {window}: {e}")
        
        # ATR (مدى الحقيقي المتوسط) - مهم جداً لـ TP/SL الديناميكي
        try:
            df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'atr': {e}")
        
        # Bollinger Bands
        try:
            bb_indicator = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
            df['bb_upper'] = bb_indicator.bollinger_hband()
            df['bb_lower'] = bb_indicator.bollinger_lband()
            df['bb_width'] = bb_indicator.bollinger_wband()
            df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات Bollinger Bands: {e}")
        
        return df
    
    def _add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات الاتجاه"""
        df = df.copy()
        
        # التأكد من توفر الأعمدة المطلوبة
        required_cols = ['close', 'high', 'low']
        if not all(col in df.columns for col in required_cols):
            logger.warning("⚠️ أعمدة غير كافية لإنشاء مؤشرات الاتجاه")
            return df
            
        # ADX
        try:
            adx_indicator = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=14)
            df['adx'] = adx_indicator.adx()
            df['adx_pos'] = adx_indicator.adx_pos()
            df['adx_neg'] = adx_indicator.adx_neg()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات ADX: {e}")
        
        # MACD
        try:
            macd_indicator = ta.trend.MACD(df['close'])
            df['macd'] = macd_indicator.macd()
            df['macd_signal'] = macd_indicator.macd_signal()
            df['macd_diff'] = macd_indicator.macd_diff()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات MACD: {e}")
        
        # Ichimoku Cloud
        try:
            ichimoku = ta.trend.IchimokuIndicator(df['high'], df['low'])
            df['ichimoku_conv'] = ichimoku.ichimoku_conversion_line()
            df['ichimoku_base'] = ichimoku.ichimoku_base_line()
            df['ichimoku_a'] = ichimoku.ichimoku_a()
            df['ichimoku_b'] = ichimoku.ichimoku_b()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات Ichimoku: {e}")
        
        return df
    
    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات الزخم"""
        df = df.copy()
        
        # التأكد من توفر العمود المطلوب
        if 'close' not in df.columns:
            logger.warning("⚠️ العمود 'close' غير متوفر لإنشاء مؤشرات الزخم")
            return df
            
        # Stochastic Oscillator
        try:
            if all(col in df.columns for col in ['high', 'low']):
                stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'])
                df['stoch_k'] = stoch.stoch()
                df['stoch_d'] = stoch.stoch_signal()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات Stochastic: {e}")
        
        # Williams %R
        try:
            if all(col in df.columns for col in ['high', 'low']):
                df['williams_r'] = ta.momentum.WilliamsRIndicator(df['high'], df['low'], df['close']).williams_r()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'williams_r': {e}")
        
        # CCI
        try:
            if all(col in df.columns for col in ['high', 'low']):
                df['cci'] = ta.trend.CCIIndicator(df['high'], df['low'], df['close']).cci()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'cci': {e}")
        
        # ROC
        try:
            for period in [10, 20, 30]:
                df[f'roc_{period}'] = ta.momentum.ROCIndicator(df['close'], window=period).roc()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات ROC: {e}")
        
        return df
    
    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات الحجم"""
        df = df.copy()
        
        # التأكد من توفر الأعمدة المطلوبة
        if 'tick_volume' not in df.columns:
            logger.warning("⚠️ العمود 'tick_volume' غير متوفر لإنشاء مؤشرات الحجم")
            return df
            
        # OBV
        try:
            if 'close' in df.columns:
                df['obv'] = ta.volume.OnBalanceVolumeIndicator(df['close'], df['tick_volume']).on_balance_volume()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'obv': {e}")
        
        # Volume MA
        try:
            df['volume_ma_20'] = df['tick_volume'].rolling(20).mean()
            df['volume_ratio'] = df['tick_volume'] / df['volume_ma_20']
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات حجم المتوسط: {e}")
        
        # Volume Rate of Change
        try:
            df['volume_roc'] = df['tick_volume'].pct_change(10)
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'volume_roc': {e}")
        
        return df
    
    def _add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات إحصائية"""
        df = df.copy()
        
        # التأكد من توفر العمود المطلوب
        if 'close' not in df.columns:
            logger.warning("⚠️ العمود 'close' غير متوفر لإنشاء المؤشرات الإحصائية")
            return df
            
        # Z-Score
        try:
            df['z_score'] = (df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std()
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'z_score': {e}")
        
        # Skewness
        try:
            df['skewness'] = df['close'].rolling(20).apply(lambda x: stats.skew(x) if len(x.dropna()) > 1 else 0, raw=True)
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'skewness': {e}")
        
        # Kurtosis
        try:
            df['kurtosis'] = df['close'].rolling(20).apply(lambda x: stats.kurtosis(x) if len(x.dropna()) > 1 else 0, raw=True)
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'kurtosis': {e}")
        
        # Entropy (مُبسط لتجنب الأخطاء)
        try:
            df['entropy'] = df['close'].rolling(20).apply(
                lambda x: -np.sum((x/(x.sum()+1e-10)) * np.log((x/(x.sum()+1e-10)) + 1e-10)) if x.sum() != 0 else 0, 
                raw=True
            )
        except Exception as e:
            logger.debug(f"ℹ️ لم يتم إنشاء 'entropy': {e}")
        
        return df
    
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات التأخير"""
        df = df.copy()
        
        if FEATURE_ENGINEERING['include_lag_features']:
            # تحديد الأعمدة الرقمية المتاحة
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            for period in FEATURE_ENGINEERING['lag_periods']:
                for col in numeric_cols:
                    try:
                        df[f'{col}_lag_{period}'] = df[col].shift(period)
                    except Exception as e:
                        logger.debug(f"ℹ️ لم يتم إنشاء مؤشر التأخير لـ {col} فترة {period}: {e}")
        
        return df
    
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """إضافة مؤشرات التدوير"""
        df = df.copy()
        
        if FEATURE_ENGINEERING['include_rolling_features']:
            # تحديد الأعمدة الرقمية المتاحة
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            for window in FEATURE_ENGINEERING['rolling_windows']:
                for col in numeric_cols:
                    try:
                        # المتوسطات المتحركة
                        df[f'{col}_ma_{window}'] = df[col].rolling(window).mean()
                        # الانحراف المعياري
                        df[f'{col}_std_{window}'] = df[col].rolling(window).std()
                        # الحد الأقصى والأدنى
                        df[f'{col}_max_{window}'] = df[col].rolling(window).max()
                        df[f'{col}_min_{window}'] = df[col].rolling(window).min()
                    except Exception as e:
                        logger.debug(f"ℹ️ لم يتم إنشاء مؤشرات التدوير لـ {col} فترة {window}: {e}")
        
        return df
    
    def fit_transform(self, df: pd.DataFrame, keep_original: bool = True) -> pd.DataFrame:
        """تناسب وتحويل البيانات"""
        df_features = self.create_technical_indicators(df)
        
        # تحديد الأعمدة المطلوبة
        if keep_original:
            # نحتفظ بالأعمدة الأصلية للاستخدام في التحليل
            original_cols = [col for col in self.expected_columns if col in df_features.columns]
            feature_cols = [col for col in df_features.columns if col not in ['tick_volume']]
        else:
            cols_to_drop = ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']
            feature_cols = [col for col in df_features.columns if col not in cols_to_drop]
        
        # ملء القيم المفقودة
        df_features[feature_cols] = df_features[feature_cols].fillna(method='ffill').fillna(method='bfill')
        
        # تطبيع البيانات
        if not self.is_fitted:
            df_features[feature_cols] = self.scaler.fit_transform(df_features[feature_cols])
            self.is_fitted = True
        else:
            df_features[feature_cols] = self.scaler.transform(df_features[feature_cols])
        
        self.feature_names = feature_cols
        
        # إنشاء خريطة المؤشرات
        self._create_feature_mapping(df_features.columns.tolist())
        
        logger.info(f"✅ تم تجهيز {len(feature_cols)} ميزة")
        return df_features[feature_cols + (original_cols if keep_original else [])]
    
    def transform(self, df: pd.DataFrame, keep_original: bool = True) -> pd.DataFrame:
        """تحويل البيانات فقط"""
        if not self.is_fitted:
            raise ValueError("يجب تنفيذ fit_transform أولاً")
            
        df_features = self.create_technical_indicators(df)
        
        # تحديد الأعمدة المطلوبة
        if keep_original:
            original_cols = [col for col in self.expected_columns if col in df_features.columns]
            feature_cols = [col for col in self.feature_names if col in df_features.columns]
        else:
            cols_to_drop = ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']
            feature_cols = [col for col in self.feature_names if col in df_features.columns and col not in cols_to_drop]
        
        # ملء القيم المفقودة
        df_features[feature_cols] = df_features[feature_cols].fillna(method='ffill').fillna(method='bfill')
        
        # تطبيع البيانات
        df_features[feature_cols] = self.scaler.transform(df_features[feature_cols])
        
        original_cols = [col for col in self.expected_columns if col in df_features.columns]
        return df_features[feature_cols + (original_cols if keep_original else [])]
    
    def get_feature_names(self) -> List[str]:
        """الحصول على أسماء الميزات"""
        return self.feature_names.copy()
    
    def get_feature_mapping(self) -> Dict[str, int]:
        """الحصول على خريطة المؤشرات (اسم -> فهرس)"""
        return self.feature_mapping.copy()
    
    def _create_feature_mapping(self, all_columns: List[str]):
        """إنشاء خريطة المؤشرات"""
        self.feature_mapping = {col: idx for idx, col in enumerate(all_columns)}
        logger.debug(f"📊 تم إنشاء خريطة مؤشرات تحتوي على {len(self.feature_mapping)} مؤشر")

    def get_indicators_at_entry(self, df: pd.DataFrame, timestamp: pd.Timestamp) -> Dict[str, float]:
        """
        الحصول على قيم المؤشرات في وقت محدد (لتسجيلها في الصفقات)
        """
        try:
            # البحث عن الصف المقابل للوقت
            if timestamp in df.index:
                row = df.loc[timestamp]
            else:
                # البحث عن أقرب وقت
                if isinstance(df.index, pd.DatetimeIndex):
                    closest_idx = df.index.get_indexer([timestamp], method='nearest')[0]
                    row = df.iloc[closest_idx]
                else:
                    logger.warning("⚠️ فهرس البيانات ليس من نوع DatetimeIndex")
                    return {}
            
            # جمع جميع المؤشرات (باستثناء الأعمدة الأصلية)
            indicators = {}
            exclude_cols = ['open', 'high', 'low', 'tick_volume', 'spread', 'real_volume']
            for col in df.columns:
                # استبعاد الأعمدة الأصلية التي لا نحتاجها في التحليل
                if col not in exclude_cols:
                    try:
                        value = float(row[col])
                        if not np.isnan(value) and not np.isinf(value):
                            indicators[col] = value
                    except (ValueError, TypeError):
                        continue
            
            return indicators
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على مؤشرات الدخول: {str(e)}")
            return {}

    def prepare_features_for_analysis(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        تحضير الميزات للتحليل مع خريطة المؤشرات
        """
        try:
            # نستخدم الميزات دون التطبيع لتحليل الأداء
            df_features = self.create_technical_indicators(df)
            
            # ملء القيم المفقودة
            # ✅ **التحديث: تحديد الأعمدة الرقمية فقط**
            numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [col for col in numeric_cols if col not in ['tick_volume']]
            df_features[feature_cols] = df_features[feature_cols].fillna(method='ffill').fillna(method='bfill')
            
            # تحويل إلى مصفوفة numpy
            features_array = df_features[feature_cols].values
            
            # إنشاء خريطة المؤشرات
            self._create_feature_mapping(feature_cols)
            
            return features_array, self.feature_mapping.copy()
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحضير الميزات للتحليل: {str(e)}")
            return np.array([]), {}

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        واجهة برمجية مبسطة لإنشاء الميزات
        """
        return self.fit_transform(df, keep_original=True)

# إنشاء نسخة عامة للاستخدام
feature_engineer = AdvancedFeatureEngineer()

def get_feature_engineer() -> AdvancedFeatureEngineer:
    """الحصول على نسخة من مهندس الميزات"""
    return feature_engineer