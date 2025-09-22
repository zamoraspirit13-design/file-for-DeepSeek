# config/trading_config.py
from datetime import time
import pytz
import os

# أوقات التداول بتوقيت القاهرة
CAIRO_TZ = pytz.timezone('Africa/Cairo')
TRADING_START_TIME = time(1, 7)  # 01:07 Cairo time
TRADING_END_TIME = time(23, 55)  # 23:55 Cairo time
TRADING_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

# إعدادات الصفقة الاختبارية الافتتاحية فقط
INITIAL_TEST_TRADE = {
    'sl_pips': 25,
    'tp_pips': 30,
    'type': 'BUY'
}

# إعدادات الصفقات العادية (سيتم تحديدها ديناميكيًا من النموذج)
DEFAULT_SL_PIPS = None  # سيتم تحديدها من الذكاء الاصطناعي
DEFAULT_TP_PIPS = None  # سيتم تحديدها من الذكاء الاصطناعي

# إعدادات الاختبار الخلفي
MIN_TRADES = 10000
# ✅ **التحديث: تعليق MAX_TRADES لأنه لم يعد مستخدمًا**
# MAX_TRADES = 15000 # ❌ تمت إزالته من الكود المحدث

# إعدادات التحديث
BACKTEST_INTERVAL_HOURS = 1

# إعدادات النظام
LOG_LEVEL = "INFO"
ENABLE_LOGGING = True

# إعدادات إعادة الاتصال
MT5_RECONNECT_INTERVAL = 30  # ثواني
MAX_RECONNECT_ATTEMPTS = 5

# إعدادات الذاكرة
MAX_DATA_POINTS = 100000  # الحد الأقصى لنقاط البيانات في الذاكرة

# ✅ **التحسين: إضافة عتبة الثقة الدنيا**
# إعدادات إدارة المخاطر
# ✅ **التحديث: خفض العتبة لتكون أكثر مرونة مع الاستراتيجيات الجديدة**
MIN_CONFIDENCE_THRESHOLD = 0.0  # عتبة الثقة الدنيا لفتح الصفقة (0.0 تعني السماح بجميع الإشارات)

# ✅ **الحل: إضافة مسار حفظ الاستراتيجيات**
# تحديد المسار الأساسي للمشروع (مجلد المشروع)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# تحديد مسار حفظ الاستراتيجيات
STRATEGY_SAVE_PATH = os.path.join(PROJECT_ROOT, "data", "trained_models", "strategies")

# التأكد من وجود مجلد الحفظ
os.makedirs(STRATEGY_SAVE_PATH, exist_ok=True)

# إعدادات مبدئية للاستراتيجية الافتراضية
DEFAULT_STRATEGY_PARAMS = {
    'model_type': 'Ensemble',
    'confidence_threshold': 0.75,
    'minimum_models_agreement': 2,
    'risk_factor': 1.0,
    'rsi_oversold': 30,
    'rsi_overbought': 70,
    'ema_fast_period': 12,
    'ema_slow_period': 26,
    'bollinger_bands_period': 20,
    'bollinger_bands_std': 2,
    'stop_loss_pips': 25,
    'take_profit_pips': 30
}