# src/utils/logger.py
# -*- coding: utf-8 -*-

"""
مُسجّل النظام
System Logger
مسؤول عن تسجيل جميع أحداث النظام والتداول
"""

import logging
import os
import sys
import platform
import hashlib
import time
import json
import numpy as np
from datetime import datetime
from typing import Optional, Any

# إصلاح مشكلة الإيموجي في ويندوز: استخدام UTF-8 لوحدة التحكم
def setup_utf8_console():
    """إعداد وحدة التحكم لدعم UTF-8"""
    if os.name == 'nt':  # إذا كان النظام هو ويندوز
        try:
            import ctypes
            # تغيير ترميز وحدة التحكم إلى UTF-8
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleOutputCP(65001)  # UTF-8
        except Exception:
            pass  # تجاهل الأخطاء في تغيير الترميز

# استدعاء الدالة عند استيراد الملف
setup_utf8_console()

# ✅ **التحديث: مُشفّر مخصص لتحويل أنواع NumPy إلى JSON**
class NumpyEncoder(json.JSONEncoder):
    """مُشفّر مخصص لتحويل أنواع NumPy إلى أنواع Python/JSON قابلة لل序列化"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            # ✅ **التحديث: تحويل المصفوفة إلى قائمة، مع تقريب الأرقام**
            # تحديد عدد الأرقام العشرية لتجنب الأرقام الطويلة
            rounded_list = np.round(obj, decimals=5).tolist()
            # إذا كانت القائمة كبيرة جدًا، نعرض فقط جزءًا منها
            if isinstance(rounded_list, list) and len(rounded_list) > 20:
                return f"[Array of {len(rounded_list)} items, first 20: {rounded_list[:20]}...]"
            return rounded_list
        elif isinstance(obj, np.bool_):
            return bool(obj)
        # ✅ **التحديث: معالجة قوائم تحتوي على أنواع NumPy**
        elif isinstance(obj, list):
            # تحويل القائمة يدويًا إذا احتوت على أنواع NumPy
            converted_list = []
            for item in obj:
                if isinstance(item, (np.integer, np.floating, np.bool_, np.ndarray)):
                    converted_list.append(self.default(item))
                else:
                    converted_list.append(item)
            # إذا كانت القائمة كبيرة جدًا، نعرض فقط جزءًا منها
            if len(converted_list) > 20:
                return f"[List of {len(converted_list)} items, first 20: {converted_list[:20]}...]"
            return converted_list
        return super(NumpyEncoder, self).default(obj)

# ✅ **التحديث: دالة مساعدة لتحويل الكائنات قبل التسجيل**
def convert_for_logging(obj: Any) -> Any:
    """تحويل كائن إلى شكل مناسب للتسجيل"""
    try:
        # استخدام المُشفّر المخصص
        return json.loads(json.dumps(obj, cls=NumpyEncoder, ensure_ascii=False))
    except (TypeError, ValueError):
        # إذا فشل التحويل، نعيد تمثيل النص الافتراضي
        return str(obj)

class NoRepeatConsoleHandler(logging.StreamHandler):
    """
    معالج وحدة التحكم الذي يمنع طباعة نفس رسالة الخطأ أكثر من مرة متتالية.
    ✅ **التحديث: يعالج أنواع NumPy قبل الطباعة**
    """
    def __init__(self, stream=None, repeat_interval_minutes: int = 1):
        """
        :param stream: تيار الإخراج (مثل sys.stdout).
        :param repeat_interval_minutes: الفترة (بالدقائق) بعد انقضاءها يُسمح بطباعة الرسالة مرة أخرى.
        """
        super().__init__(stream)
        self.repeat_interval_seconds = repeat_interval_minutes * 60
        # مخزن للرسائل الأخيرة مع الطابع الزمني
        self._last_messages = {} # {message_hash: timestamp}

    def emit(self, record: logging.LogRecord):
        """
        إصدار السجل. نتحقق هنا مما إذا كانت الرسالة قد طُبعت مؤخرًا.
        ✅ **التحديث: معالجة محتوى الرسالة قبل الطباعة**
        """
        try:
            # ✅ **التحديث: تحويل معلمات السجل قبل التنسيق**
            if record.args:
                # تحويل كل معلمة في السجل
                converted_args = tuple(convert_for_logging(arg) for arg in record.args)
                record.args = converted_args

            # تنسيق الرسالة
            msg = self.format(record)
            
            # الحصول على محتوى الرسالة الفعلي بعد التنسيق
            # ✅ **التحديث: التأكد من أن الرسالة نفسها لا تحتوي على أشياء غير قابلة لل序列化**
            # في هذه المرحلة، تم بالفعل معالجة record.args بواسطة الكود أعلاه
            
            # إنشاء مفتاح فريد للرسالة
            message_key = f"{record.name}:{record.levelname}:{msg}"
            # إنشاء بصمة (hash) للرسالة لتسهيل التخزين والمقارنة
            message_hash = hashlib.md5(message_key.encode('utf-8')).hexdigest()

            current_time = time.time()
            last_time = self._last_messages.get(message_hash, 0)

            # إذا لم تكن الرسالة قد طُبعت أو انقضى الوقت المحدد
            if (current_time - last_time) > self.repeat_interval_seconds:
                # تحديث وقت آخر طباعة
                self._last_messages[message_hash] = current_time
                # استدعاء الطريقة الأصلية لطباعة الرسالة
                super().emit(record)
            # إذا كانت الرسالة مكررة وضمن الفترة، نتجاهلها (لا نطبعها)

            # تنظيف المخزن من الرسائل القديمة جدًا لتحرير الذاكرة
            # إزالة الرسائل الأقدم من 10 دقائق
            cutoff_time = current_time - (10 * 60) # 10 دقائق
            self._last_messages = {k: v for k, v in self._last_messages.items() if v > cutoff_time}

        except Exception:
            # في حالة حدوث خطأ في المعالج، لا نمنع طباعة السجل الأصلي
            self.handleError(record)

class ColoredFormatter(logging.Formatter):
    """منسق السجلات الملون"""
    
    # أكواد الألوان
    COLORS = {
        'DEBUG': '\033[36m',    # سماوي
        'INFO': '\033[32m',     # أخضر
        'WARNING': '\033[33m',  # أصفر
        'ERROR': '\033[31m',    # أحمر
        'CRITICAL': '\033[35m', # بنفسجي
        'RESET': '\033[0m'      # إعادة تعيين
    }
    
    def __init__(self, fmt=None, datefmt=None, style='%', no_emoji=False):
        super().__init__(fmt, datefmt, style)
        self.no_emoji = no_emoji  # خيار جديد لتعطيل الإيموجي
    
    def format(self, record):
        # إضافة اللون إلى المستوى (إذا لم يكن في وضع بدون إيموجي)
        if not self.no_emoji and record.levelname in self.COLORS:
            level_color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
            record.levelname_colored = f"{level_color}{record.levelname}{self.COLORS['RESET']}"
            # استبدال %(levelname)s بالمستوى الملون في التنسيق النهائي
            formatted = super().format(record)
            return formatted.replace(record.levelname, record.levelname_colored)
        else:
            return super().format(record)

def setup_logger(name: str, log_file: Optional[str] = None, level: int = logging.INFO, no_emoji: bool = False) -> logging.Logger:
    """إعداد المسجل"""
    
    # إنشاء المسجل
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # تجنب إضافة المعالجات المتعددة
    if logger.handlers:
        # إعادة تكوين المعالجات الموجودة إذا لزم الأمر
        for handler in logger.handlers:
            if isinstance(handler.formatter, ColoredFormatter):
                handler.formatter.no_emoji = no_emoji
        return logger
    
    # تنسيق السجلات
    formatter = ColoredFormatter(
        '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        no_emoji=no_emoji  # تمرير خيار تعطيل الإيموجي
    )
    
    # معالج وحدة التحكم المخصص لمنع التكرار
    console_handler = NoRepeatConsoleHandler(sys.stdout, repeat_interval_minutes=1) # منع التكرار لمدة دقيقة واحدة
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # معالج الملف إذا تم تحديد اسم الملف
    if log_file:
        # إنشاء المجلد إذا لم يكن موجوداً
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        
        # معالج الملف مع التدوير
        try:
            from logging.handlers import RotatingFileHandler
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=10*1024*1024,  # 10 ميغابايت
                backupCount=5,
                encoding='utf-8' # تحديد الترميز إلى UTF-8
            )
        except ImportError:
            # إذا لم يكن RotatingFileHandler متوفر، نستخدم FileHandler العادي
            file_handler = logging.FileHandler(log_file, encoding='utf-8') # تحديد الترميز
        
        # تنسيق ملف السجلات بدون ألوان
        file_formatter = logging.Formatter(
            '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    # منع انتشار السجلات إلى المسجل الأصلي
    logger.propagate = False
    
    return logger

def get_logger(name: str, no_emoji: bool = False) -> logging.Logger:
    """الحصول على مسجل باسم معين"""
    # تحديد مسار ملف السجل
    timestamp = datetime.now().strftime("%Y%m%d")
    log_file = f"logs/system_logs/{timestamp}_{name}.log"
    
    return setup_logger(name, log_file, no_emoji=no_emoji)

def get_trading_logger(no_emoji: bool = False) -> logging.Logger:
    """الحصول على مسجل التداول"""
    timestamp = datetime.now().strftime("%Y%m%d")
    log_file = f"logs/trading_logs/{timestamp}_trading.log"
    
    return setup_logger("trading", log_file, no_emoji=no_emoji)

def get_training_logger(no_emoji: bool = False) -> logging.Logger:
    """الحصول على مسجل التدريب"""
    timestamp = datetime.now().strftime("%Y%m%d")
    log_file = f"logs/training_logs/{timestamp}_training.log"
    
    return setup_logger("training", log_file, no_emoji=no_emoji)

def setup_global_logging(level: int = logging.INFO, no_emoji: bool = False):
    """إعداد السجلات العامة"""
    
    # إنشاء مجلدات السجلات
    log_dirs = [
        "logs/system_logs",
        "logs/trading_logs", 
        "logs/training_logs"
    ]
    
    for log_dir in log_dirs:
        os.makedirs(log_dir, exist_ok=True)
    
    # إعداد المسجل الجذر
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # إزالة المعالجات الموجودة
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # إضافة معالج وحدة التحكم المخصص لمنع التكرار
    console_handler = NoRepeatConsoleHandler(sys.stdout, repeat_interval_minutes=1) # منع التكرار لمدة دقيقة واحدة
    console_formatter = ColoredFormatter(
        '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
        no_emoji=no_emoji  # تمرير خيار تعطيل الإيموجي
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # إضافة معالج ملف عام
    file_handler = logging.FileHandler("logs/system_logs/general.log", encoding='utf-8') # تحديد الترميز
    file_formatter = logging.Formatter(
        '%(asctime)s | %(name)s | %(levelname)s | %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)

# إضافة اسم بديل للدالة لحل مشكلة الاستيراد في main.py
setup_logging = setup_global_logging

# إعداد السجلات العامة عند استيراد الملف
# تحديد ما إذا كنا في بيئة ويندوز ونحتاج إلى تعطيل الإيموجي
is_windows = os.name == 'nt'
setup_global_logging(no_emoji=is_windows)

# إنشاء مسجلات مسبقة
system_logger = get_logger("system", no_emoji=is_windows)
trading_logger = get_trading_logger(no_emoji=is_windows)
training_logger = get_training_logger(no_emoji=is_windows)

def log_system_event(event: str, level: str = "INFO"):
    """تسجيل حدث نظام"""
    if level.upper() == "ERROR":
        system_logger.error(event)
    elif level.upper() == "WARNING":
        system_logger.warning(event)
    elif level.upper() == "DEBUG":
        system_logger.debug(event)
    else:
        system_logger.info(event)

def log_trading_event(event: str, level: str = "INFO"):
    """تسجيل حدث تداول"""
    if level.upper() == "ERROR":
        trading_logger.error(event)
    elif level.upper() == "WARNING":
        trading_logger.warning(event)
    elif level.upper() == "DEBUG":
        trading_logger.debug(event)
    else:
        trading_logger.info(event)

def log_training_event(event: str, level: str = "INFO"):
    """تسجيل حدث تدريب"""
    if level.upper() == "ERROR":
        training_logger.error(event)
    elif level.upper() == "WARNING":
        training_logger.warning(event)
    elif level.upper() == "DEBUG":
        training_logger.debug(event)
    else:
        training_logger.info(event)

# التأكد من أن هذا الملف يمكن تشغيله كبرنامج مستقل (لأغراض الاختبار)
if __name__ == "__main__":
    # اختبار المسجل
    logger = get_logger(__name__)
    logger.info("اختبار المسجل - رسالة معلومات")
    logger.warning("اختبار المسجل - رسالة تحذير")
    logger.error("اختبار المسجل - رسالة خطأ")
    
    # اختبار منع التكرار
    for i in range(5):
        logger.error("❌ هذا خطأ مكرر - يجب أن يظهر مرة واحدة فقط")
        time.sleep(0.1) # انتظار قصير
        
    # ✅ **اختبار معالجة NumPy**
    import numpy as np
    test_array = np.array([1.123456789, 2.987654321, 3.141592653589793])
    logger.info(f"اختبار مصفوفة NumPy: {test_array}")
    
    large_array = np.random.rand(50) * 10000
    logger.debug(f"اختبار مصفوفة كبيرة: {large_array}")
        
    logger.info("انتهى اختبار المسجل")