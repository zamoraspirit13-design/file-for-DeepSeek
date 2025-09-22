# src/utils/helpers.py

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime, timedelta
import json
import os
import pickle
import hashlib
import base64
import warnings
warnings.filterwarnings('ignore')

# محاولة استيراد cryptography
try:
    from cryptography.fernet import Fernet
    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    CRYPTOGRAPHY_AVAILABLE = False
    Fernet = None

from src.utils.logger import get_logger

logger = get_logger(__name__)

class DataProcessor:
    """معالج البيانات العام"""
    
    @staticmethod
    def normalize_data(data: np.ndarray, method: str = 'minmax') -> np.ndarray:
        """تطبيع البيانات"""
        try:
            if method == 'minmax':
                min_val = np.min(data, axis=0)
                max_val = np.max(data, axis=0)
                normalized = (data - min_val) / (max_val - min_val + 1e-8)
            elif method == 'zscore':
                mean_val = np.mean(data, axis=0)
                std_val = np.std(data, axis=0)
                normalized = (data - mean_val) / (std_val + 1e-8)
            elif method == 'robust':
                median_val = np.median(data, axis=0)
                mad_val = np.median(np.abs(data - median_val), axis=0)
                normalized = (data - median_val) / (mad_val * 1.4826 + 1e-8)
            else:
                raise ValueError(f"طريقة التطبيع غير مدعومة: {method}")
            
            return normalized
            
        except Exception as e:
            logger.error(f"❌ خطأ في تطبيع البيانات: {str(e)}")
            return data
    
    @staticmethod
    def denormalize_data(normalized_data: np.ndarray, original_data: np.ndarray, method: str = 'minmax') -> np.ndarray:
        """إلغاء تطبيع البيانات"""
        try:
            if method == 'minmax':
                min_val = np.min(original_data, axis=0)
                max_val = np.max(original_data, axis=0)
                denormalized = normalized_data * (max_val - min_val + 1e-8) + min_val
            elif method == 'zscore':
                mean_val = np.mean(original_data, axis=0)
                std_val = np.std(original_data, axis=0)
                denormalized = normalized_data * (std_val + 1e-8) + mean_val
            elif method == 'robust':
                median_val = np.median(original_data, axis=0)
                mad_val = np.median(np.abs(original_data - median_val), axis=0)
                denormalized = normalized_data * (mad_val * 1.4826 + 1e-8) + median_val
            else:
                raise ValueError(f"طريقة إلغاء التطبيع غير مدعومة: {method}")
            
            return denormalized
            
        except Exception as e:
            logger.error(f"❌ خطأ في إلغاء تطبيع البيانات: {str(e)}")
            return normalized_data
    
    @staticmethod
    def create_sequences(data: np.ndarray, sequence_length: int, prediction_steps: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """إنشاء تسلسلات للنماذج الزمنية"""
        try:
            X, y = [], []
            
            for i in range(len(data) - sequence_length - prediction_steps + 1):
                X.append(data[i:(i + sequence_length)])
                y.append(data[i + sequence_length:i + sequence_length + prediction_steps])
            
            return np.array(X), np.array(y)
            
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء التسلسلات: {str(e)}")
            return np.array([]), np.array([])
    
    @staticmethod
    def split_data(data: np.ndarray, train_ratio: float = 0.8, val_ratio: float = 0.1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """تقسيم البيانات إلى تدريب وتحقق واختبار"""
        try:
            total_samples = len(data)
            train_size = int(total_samples * train_ratio)
            val_size = int(total_samples * val_ratio)
            
            train_data = data[:train_size]
            val_data = data[train_size:train_size + val_size]
            test_data = data[train_size + val_size:]
            
            return train_data, val_data, test_data
            
        except Exception as e:
            logger.error(f"❌ خطأ في تقسيم البيانات: {str(e)}")
            return data, np.array([]), np.array([])

class TimeConverter:
    """محول التوقيت"""
    
    @staticmethod
    def convert_timezone(dt: datetime, from_tz: str, to_tz: str) -> datetime:
        """تحويل التوقيت بين المناطق الزمنية"""
        try:
            import pytz
            
            from_timezone = pytz.timezone(from_tz)
            to_timezone = pytz.timezone(to_tz)
            
            if dt.tzinfo is None:
                dt = from_timezone.localize(dt)
            
            converted_dt = dt.astimezone(to_timezone)
            return converted_dt
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحويل التوقيت: {str(e)}")
            return dt
    
    @staticmethod
    def get_trading_session(dt: datetime) -> str:
        """الحصول على جلسة التداول"""
        try:
            hour = dt.hour
            
            if 0 <= hour < 7:
                return "ASIA"
            elif 7 <= hour < 14:
                return "EUROPE"
            elif 14 <= hour < 21:
                return "AMERICA"
            else:
                return "ASIA_NEXT"
                
        except Exception as e:
            logger.error(f"❌ خطأ في تحديد جلسة التداول: {str(e)}")
            return "UNKNOWN"
    
    @staticmethod
    def is_market_open(dt: datetime) -> bool:
        """التحقق من فتح السوق"""
        try:
            day_of_week = dt.weekday()  # 0=Monday, 6=Sunday
            hour = dt.hour
            minute = dt.minute
            
            # السوق مغلق في عطلات نهاية الأسبوع
            if day_of_week >= 5:  # الجمعة والسبت
                return False
            
            # السوق مغلق من 00:00 إلى 01:00 و من 23:55 إلى 00:00
            if (hour == 0 and minute < 1) or (hour == 23 and minute >= 55):
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من فتح السوق: {str(e)}")
            return True

class SecurityHelper:
    """مساعد الأمان"""
    
    def __init__(self):
        if CRYPTOGRAPHY_AVAILABLE:
            self.key = self._generate_key()
            self.cipher = Fernet(self.key)
        else:
            self.key = None
            self.cipher = None
    
    def _generate_key(self) -> bytes:
        """توليد مفتاح التشفير"""
        try:
            if not CRYPTOGRAPHY_AVAILABLE:
                return b'default_key_32_bytes_long_string!!'
            
            # استخدام مفتاح ثابت لضمان الاستمرارية
            key_string = "TradingAI_System_Security_Key_2024"
            key = base64.urlsafe_b64encode(hashlib.sha256(key_string.encode()).digest())
            return key
        except Exception as e:
            logger.error(f"❌ خطأ في توليد المفتاح: {str(e)}")
            # إنشاء مفتاح عشوائي كاحتياطي
            if CRYPTOGRAPHY_AVAILABLE:
                return Fernet.generate_key()
            else:
                return b'default_key_32_bytes_long_string!!'
    
    def encrypt_data(self, data: str) -> str:
        """تشفير البيانات"""
        try:
            if not CRYPTOGRAPHY_AVAILABLE:
                return data  # إرجاع البيانات بدون تشفير
            
            encrypted_data = self.cipher.encrypt(data.encode())
            return base64.urlsafe_b64encode(encrypted_data).decode()
        except Exception as e:
            logger.error(f"❌ خطأ في تشفير البيانات: {str(e)}")
            return data
    
    def decrypt_data(self, encrypted_data: str) -> str:
        """فك تشفير البيانات"""
        try:
            if not CRYPTOGRAPHY_AVAILABLE:
                return encrypted_data  # إرجاع البيانات كما هي
            
            decoded_data = base64.urlsafe_b64decode(encrypted_data.encode())
            decrypted_data = self.cipher.decrypt(decoded_data)
            return decrypted_data.decode()
        except Exception as e:
            logger.error(f"❌ خطأ في فك تشفير البيانات: {str(e)}")
            return encrypted_data
    
    def hash_data(self, data: str) -> str:
        """تشفير البيانات بتشفير SHA256"""
        try:
            return hashlib.sha256(data.encode()).hexdigest()
        except Exception as e:
            logger.error(f"❌ خطأ في تشفير البيانات: {str(e)}")
            return data

class FileManager:
    """مدير الملفات"""
    
    @staticmethod
    def ensure_directory_exists(directory_path: str) -> bool:
        """التأكد من وجود المجلد وإنشاؤه إذا لم يكن موجوداً"""
        try:
            os.makedirs(directory_path, exist_ok=True)
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء المجلد {directory_path}: {str(e)}")
            return False
    
    @staticmethod
    def save_json(data: Dict[str, Any], file_path: str, ensure_ascii: bool = False) -> bool:
        """حفظ البيانات بصيغة JSON"""
        try:
            directory = os.path.dirname(file_path)
            if directory:
                FileManager.ensure_directory_exists(directory)
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=ensure_ascii)
            
            logger.debug(f"💾 تم حفظ ملف JSON: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ ملف JSON {file_path}: {str(e)}")
            return False
    
    @staticmethod
    def load_json(file_path: str) -> Optional[Dict[str, Any]]:
        """تحميل البيانات من ملف JSON"""
        try:
            if not os.path.exists(file_path):
                logger.warning(f"⚠️ ملف JSON غير موجود: {file_path}")
                return None
            
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.debug(f"📂 تم تحميل ملف JSON: {file_path}")
            return data
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل ملف JSON {file_path}: {str(e)}")
            return None
    
    @staticmethod
    def save_pickle(data: Any, file_path: str) -> bool:
        """حفظ البيانات بصيغة Pickle"""
        try:
            directory = os.path.dirname(file_path)
            if directory:
                FileManager.ensure_directory_exists(directory)
            
            with open(file_path, 'wb') as f:
                pickle.dump(data, f)
            
            logger.debug(f"💾 تم حفظ ملف Pickle: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ ملف Pickle {file_path}: {str(e)}")
            return False
    
    @staticmethod
    def load_pickle(file_path: str) -> Optional[Any]:
        """تحميل البيانات من ملف Pickle"""
        try:
            if not os.path.exists(file_path):
                logger.warning(f"⚠️ ملف Pickle غير موجود: {file_path}")
                return None
            
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            logger.debug(f"📂 تم تحميل ملف Pickle: {file_path}")
            return data
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل ملف Pickle {file_path}: {str(e)}")
            return None
    
    @staticmethod
    def get_file_size(file_path: str) -> Optional[int]:
        """الحصول على حجم الملف بالبايت"""
        try:
            if os.path.exists(file_path):
                return os.path.getsize(file_path)
            return None
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على حجم الملف {file_path}: {str(e)}")
            return None
    
    @staticmethod
    def delete_file(file_path: str) -> bool:
        """حذف الملف"""
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.debug(f"🗑️ تم حذف الملف: {file_path}")
                return True
            return False
        except Exception as e:
            logger.error(f"❌ خطأ في حذف الملف {file_path}: {str(e)}")
            return False

class PerformanceTimer:
    """مؤقت الأداء"""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.elapsed_time = 0
    
    def start(self):
        """بدء المؤقت"""
        self.start_time = datetime.now()
        logger.debug("⏱️ بدء المؤقت")
    
    def stop(self) -> float:
        """إيقاف المؤقت"""
        self.end_time = datetime.now()
        if self.start_time:
            self.elapsed_time = (self.end_time - self.start_time).total_seconds()
            logger.debug(f"⏱️ توقف المؤقت - الوقت المنقضي: {self.elapsed_time:.4f} ثانية")
        return self.elapsed_time
    
    def get_elapsed_time(self) -> float:
        """الحصول على الوقت المنقضي"""
        if self.start_time and not self.end_time:
            current_elapsed = (datetime.now() - self.start_time).total_seconds()
            return current_elapsed
        return self.elapsed_time
    
    def format_time(self, seconds: float) -> str:
        """تنسيق الوقت"""
        if seconds < 60:
            return f"{seconds:.2f} ثانية"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.2f} دقيقة"
        else:
            hours = seconds / 3600
            return f"{hours:.2f} ساعة"

class MathHelper:
    """مساعد الرياضيات"""
    
    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.02/252) -> float:
        """حساب نسبة شارب"""
        try:
            if len(returns) < 2:
                return 0.0
            
            excess_returns = returns - risk_free_rate
            std_returns = np.std(excess_returns)
            
            if std_returns == 0:
                return 0.0
            
            sharpe_ratio = np.mean(excess_returns) / std_returns
            return sharpe_ratio
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب نسبة شارب: {str(e)}")
            return 0.0
    
    @staticmethod
    def calculate_sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.02/252) -> float:
        """حساب نسبة سورتينو"""
        try:
            if len(returns) < 2:
                return 0.0
            
            excess_returns = returns - risk_free_rate
            negative_returns = excess_returns[excess_returns < 0]
            
            if len(negative_returns) == 0:
                downside_deviation = 0
            else:
                downside_deviation = np.std(negative_returns)
            
            if downside_deviation == 0:
                return 0.0
            
            sortino_ratio = np.mean(excess_returns) / downside_deviation
            return sortino_ratio
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب نسبة سورتينو: {str(e)}")
            return 0.0
    
    @staticmethod
    def calculate_max_drawdown(equity_curve: np.ndarray) -> float:
        """حساب الانخفاض الأقصى"""
        try:
            if len(equity_curve) == 0:
                return 0.0
            
            peak = equity_curve[0]
            max_drawdown = 0.0
            
            for equity in equity_curve:
                if equity > peak:
                    peak = equity
                else:
                    drawdown = (peak - equity) / peak if peak > 0 else 0
                    max_drawdown = max(max_drawdown, drawdown)
            
            return max_drawdown
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب الانخفاض الأقصى: {str(e)}")
            return 0.0
    
    @staticmethod
    def calculate_volatility(returns: np.ndarray, annualize: bool = True) -> float:
        """حساب التقلب"""
        try:
            if len(returns) < 2:
                return 0.0
            
            volatility = np.std(returns)
            
            if annualize:
                # افتراض 252 يوم تداول في السنة
                volatility = volatility * np.sqrt(252)
            
            return volatility
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب التقلب: {str(e)}")
            return 0.0

class StringHelper:
    """مساعد السلاسل النصية"""
    
    @staticmethod
    def format_number(number: float, decimals: int = 2) -> str:
        """تنسيق الأرقام"""
        try:
            return f"{number:,.{decimals}f}"
        except Exception as e:
            logger.error(f"❌ خطأ في تنسيق الرقم: {str(e)}")
            return str(number)
    
    @staticmethod
    def truncate_string(text: str, max_length: int = 50) -> str:
        """اقتطاع السلسلة النصية"""
        try:
            if len(text) <= max_length:
                return text
            return text[:max_length-3] + "..."
        except Exception as e:
            logger.error(f"❌ خطأ في اقتطاع السلسلة: {str(e)}")
            return text
    
    @staticmethod
    def clean_string(text: str) -> str:
        """تنظيف السلسلة النصية"""
        try:
            # إزالة الأحرف غير المرغوب فيها
            import re
            cleaned = re.sub(r'[^\w\s\-_\.]', '', text)
            # إزالة المسافات الزائدة
            cleaned = ' '.join(cleaned.split())
            return cleaned
        except Exception as e:
            logger.error(f"❌ خطأ في تنظيف السلسلة: {str(e)}")
            return text

# إنشاء نسخ عامة للاستخدام
data_processor = DataProcessor()
time_converter = TimeConverter()
security_helper = SecurityHelper()
file_manager = FileManager()
performance_timer = PerformanceTimer()
math_helper = MathHelper()
string_helper = StringHelper()

def get_data_processor() -> DataProcessor:
    """الحصول على معالج البيانات"""
    return data_processor

def get_time_converter() -> TimeConverter:
    """الحصول على محول التوقيت"""
    return time_converter

def get_security_helper() -> SecurityHelper:
    """الحصول على مساعد الأمان"""
    return security_helper

def get_file_manager() -> FileManager:
    """الحصول على مدير الملفات"""
    return file_manager

def get_performance_timer() -> PerformanceTimer:
    """الحصول على مؤقت الأداء"""
    return performance_timer

def get_math_helper() -> MathHelper:
    """الحصول على مساعد الرياضيات"""
    return math_helper

def get_string_helper() -> StringHelper:
    """الحصول على مساعد السلاسل النصية"""
    return string_helper