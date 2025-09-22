# src/data_processing/data_preprocessor.py
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Union
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

from config.model_config import FEATURE_ENGINEERING
from src.utils.logger import get_logger

logger = get_logger(__name__)

class AdvancedDataPreprocessor:
    """معالج بيانات متقدم للتحضير والتنظيف"""
    
    def __init__(self):
        self.scalers = {}
        self.pca = None
        self.feature_selector = None
        self.selected_features = []
        self.is_fitted = False
        self.sequence_length = FEATURE_ENGINEERING['max_window_size']
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """تنظيف البيانات وإزالة القيم المفقودة"""
        df_clean = df.copy()
        
        # إزالة الصفوف المكررة
        df_clean = df_clean.drop_duplicates()
        
        # إزالة القيم غير المعقولة
        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            # إزالة القيم المتطرفة باستخدام IQR
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
        
        # ملء القيم المفقودة
        df_clean = df_clean.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        logger.info(f"🧹 تم تنظيف البيانات - من {len(df)} إلى {len(df_clean)} صف")
        return df_clean
    
    def normalize_data(self, df: pd.DataFrame, method: str = 'standard') -> pd.DataFrame:
        """تطبيع البيانات"""
        df_norm = df.copy()
        numeric_columns = df_norm.select_dtypes(include=[np.number]).columns
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError("الطريقة يجب أن تكون 'standard' أو 'minmax'")
        
        if not self.is_fitted:
            df_norm[numeric_columns] = scaler.fit_transform(df_norm[numeric_columns])
            self.scalers[method] = scaler
        else:
            if method in self.scalers:
                df_norm[numeric_columns] = self.scalers[method].transform(df_norm[numeric_columns])
            else:
                scaler.fit(df_norm[numeric_columns])
                df_norm[numeric_columns] = scaler.transform(df_norm[numeric_columns])
                self.scalers[method] = scaler
        
        logger.info(f"📊 تم تطبيع {len(numeric_columns)} عمود باستخدام طريقة {method}")
        return df_norm
    
    def reduce_dimensions(self, df: pd.DataFrame, n_components: Optional[int] = None) -> pd.DataFrame:
        """تقليل الأبعاد باستخدام PCA"""
        df_reduced = df.copy()
        numeric_columns = df_reduced.select_dtypes(include=[np.number]).columns
        
        if n_components is None:
            n_components = min(len(numeric_columns), 100)
        
        if not self.is_fitted:
            self.pca = PCA(n_components=n_components)
            reduced_data = self.pca.fit_transform(df_reduced[numeric_columns])
        else:
            reduced_data = self.pca.transform(df_reduced[numeric_columns])
        
        # إنشاء DataFrame جديد مع المكونات الرئيسية
        pca_columns = [f'pc_{i+1}' for i in range(n_components)]
        df_pca = pd.DataFrame(reduced_data, index=df_reduced.index, columns=pca_columns)
        
        logger.info(f"📉 تم تقليل الأبعاد من {len(numeric_columns)} إلى {n_components} مكون")
        return df_pca
    
    def select_features(self, df: pd.DataFrame, target: pd.Series, k: int = 200) -> pd.DataFrame:
        """اختيار أفضل الميزات"""
        df_selected = df.copy()
        numeric_columns = df_selected.select_dtypes(include=[np.number]).columns
        
        if not self.is_fitted:
            self.feature_selector = SelectKBest(score_func=f_classif, k=min(k, len(numeric_columns)))
            selected_data = self.feature_selector.fit_transform(df_selected[numeric_columns], target)
            selected_mask = self.feature_selector.get_support()
            self.selected_features = list(numeric_columns[selected_mask])
        else:
            selected_data = self.feature_selector.transform(df_selected[numeric_columns])
        
        df_final = pd.DataFrame(selected_data, index=df_selected.index, columns=self.selected_features)
        
        logger.info(f"🎯 تم اختيار {len(self.selected_features)} ميزة من أصل {len(numeric_columns)}")
        return df_final
    
    def create_sequences(self, df: pd.DataFrame, sequence_length: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """إنشاء تسلسلات للنماذج الزمنية"""
        if sequence_length is None:
            sequence_length = self.sequence_length
            
        df_array = df.values
        X, y = [], []
        
        for i in range(sequence_length, len(df_array)):
            X.append(df_array[i-sequence_length:i])
            y.append(df_array[i])
        
        logger.info(f"🔄 تم إنشاء {len(X)} تسلسل بطول {sequence_length}")
        return np.array(X), np.array(y)
    
    def create_sliding_window(self, df: pd.DataFrame, window_size: int = 100) -> List[pd.DataFrame]:
        """إنشاء نوافذ منزلقة للتحليل الديناميكي"""
        windows = []
        for i in range(window_size, len(df) + 1):
            window = df.iloc[i-window_size:i]
            windows.append(window)
        
        logger.info(f"🪟 تم إنشاء {len(windows)} نافذة منزلقة بحجم {window_size}")
        return windows
    
    def detect_outliers(self, df: pd.DataFrame, method: str = 'isolation_forest') -> pd.DataFrame:
        """كشف القيم المتطرفة"""
        df_clean = df.copy()
        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
        
        if method == 'isolation_forest':
            from sklearn.ensemble import IsolationForest
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            outliers = iso_forest.fit_predict(df_clean[numeric_columns])
            df_clean = df_clean[outliers == 1]
        elif method == 'zscore':
            from scipy import stats
            z_scores = np.abs(stats.zscore(df_clean[numeric_columns]))
            df_clean = df_clean[(z_scores < 3).all(axis=1)]
        
        logger.info(f"🔍 تم كشف وإزالة القيم المتطرفة - من {len(df)} إلى {len(df_clean)}")
        return df_clean
    
    def handle_missing_data(self, df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
        """معالجة البيانات المفقودة"""
        df_handled = df.copy()
        
        if method == 'interpolate':
            df_handled = df_handled.interpolate(method='linear')
        elif method == 'forward_fill':
            df_handled = df_handled.fillna(method='ffill')
        elif method == 'backward_fill':
            df_handled = df_handled.fillna(method='bfill')
        elif method == 'mean':
            df_handled = df_handled.fillna(df_handled.mean())
        elif method == 'median':
            df_handled = df_handled.fillna(df_handled.median())
        
        # ملء القيم المتبقية بالصفر
        df_handled = df_handled.fillna(0)
        
        logger.info(f"🔧 تم معالجة البيانات المفقودة باستخدام طريقة {method}")
        return df_handled
    
    def fit_transform(self, df: pd.DataFrame, target: Optional[pd.Series] = None) -> pd.DataFrame:
        """التناسب والتحويل الكامل للبيانات"""
        # تنظيف البيانات
        df_processed = self.clean_data(df)
        
        # معالجة البيانات المفقودة
        df_processed = self.handle_missing_data(df_processed)
        
        # تطبيع البيانات
        df_processed = self.normalize_data(df_processed, method='standard')
        
        # اختيار الميزات إذا كان هناك هدف
        if target is not None:
            df_processed = self.select_features(df_processed, target, k=200)
        
        self.is_fitted = True
        logger.info("✅ تم الانتهاء من معالجة البيانات")
        return df_processed
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """تحويل البيانات فقط"""
        if not self.is_fitted:
            raise ValueError("يجب تنفيذ fit_transform أولاً")
            
        # تنظيف البيانات
        df_processed = self.clean_data(df)
        
        # معالجة البيانات المفقودة
        df_processed = self.handle_missing_data(df_processed)
        
        # تطبيع البيانات
        df_processed = self.normalize_data(df_processed, method='standard')
        
        logger.info("✅ تم تحويل البيانات")
        return df_processed

    # ✅ **إضافة دالة preprocess_data**
    def preprocess_data(self, df: pd.DataFrame, target: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        معالجة البيانات باستخدام سلسلة من الخطوات.
        هذه الدالة تُستخدم كنقطة دخول موحدة لمعالجة البيانات.
        
        Args:
            df: DataFrame يحتوي على البيانات الخام.
            target: السلسلة المستهدفة (اختياري).
            
        Returns:
            DataFrame: البيانات المعالجة.
        """
        try:
            logger.info("⚙️ جاري معالجة البيانات باستخدام دالة preprocess_data...")
            
            # استخدام fit_transform إذا لم تتم المعالجة بعد
            if not self.is_fitted:
                processed_df = self.fit_transform(df, target)
                logger.info("✅ تم معالجة البيانات باستخدام fit_transform")
                return processed_df
            else:
                # استخدام transform إذا تم المعالجة مسبقًا
                processed_df = self.transform(df)
                logger.info("✅ تم معالجة البيانات باستخدام transform")
                return processed_df
                
        except Exception as e:
            logger.error(f"❌ خطأ في معالجة البيانات باستخدام preprocess_: {str(e)}")
            # في حالة الخطأ، نعيد DataFrame الأصلي
            return df

# إنشاء نسخة عامة للاستخدام
data_preprocessor = AdvancedDataPreprocessor()

def get_data_preprocessor() -> AdvancedDataPreprocessor:
    """الحصول على نسخة من معالج البيانات"""
    return data_preprocessor