# config/mt5_config.py
# -*- coding: utf-8 -*-
"""إعدادات MT5
MT5 Configuration Settings
"""

# إعدادات تسجيل الدخول إلى MT5
MT5_LOGIN = 641013430
MT5_PASSWORD = "Zamora@Spirit@3"
MT5_SERVER = "ValetaxGlobal-Live3"

# إعدادات التداول
MAGIC_NUMBER = 68128324
SYMBOL = "XAUUSD.vx" # الذهب مقابل الدولار الأمريكي

# إعدادات الصفقات
LOT_SIZE = 0.01 # الحجم الافتراضي للصفقات
POINT_VALUE_PER_LOT = 10.0 # ✅ الاسم الصحيح: كل 10 نقاط = 1 دولار عند اللوت 0.01

# ✅ **الحل: إضافة المتغيرات المفقودة المطلوبة للاستيراد**
# إعدادات TP/SL الثابتة (للاستخدام الاحتياطي أو كقيم افتراضية)
STOP_LOSS_PIPS = 25
TAKE_PROFIT_PIPS = 30

# ✅ **الحل: إضافة أوقات التداول المطلوبة للاستيراد**
TRADING_HOURS_START = "01:07" # تنسيق HH:MM
TRADING_HOURS_END = "23:55"   # تنسيق HH:MM

# إعدادات الصفقة الاختبارية الافتراضية فقط (للاستخدام عند بدء النظام لأول مرة)
INITIAL_TEST_TRADE = {
    'sl_pips': 25,
    'tp_pips': 30,
    'type': 'BUY'
}

# إعدادات الصفقات العادية (سيتم تحديدها ديناميكيًا من النموذج)
DEFAULT_SL_PIPS = None # سيتم تحديدها من الذكاء الاصطناعي
DEFAULT_TP_PIPS = None # سيتم تحديدها من الذكاء الاصطناعي

# إعدادات البيانات
DATA_LOOKBACK_DAYS = 60 # جلب بيانات 60 يوم سابقة

# ✅ **الحل: إضافة إطار الزمن للبيانات المفقود**
DATA_TIMEFRAME = 'M1' # إطار زمني دقيقة

# إعدادات الاختبار الخلفي
MIN_TRADES = 10000
MAX_TRADES = 15000

# إعدادات التحديث
BACKTEST_INTERVAL_HOURS = 1

# إعدادات النظام
LOG_LEVEL = "INFO"
ENABLE_LOGGING = True

# إعدادات إعادة الاتصال
MT5_RECONNECT_INTERVAL = 30 # ثواني
MAX_RECONNECT_ATTEMPTS = 5

# إعدادات الذاكرة
MAX_DATA_POINTS = 100000 # الحد الأقصى لنقاط البيانات في الذاكرة

# ✅ **التحسين: إضافة عتبة الثقة الدنيا**
# إعدادات إدارة المخاطر
MIN_CONFIDENCE_THRESHOLD = 0.3 # عتبة الثقة الدنيا لفتح الصفقة

# إعدادات الاتصال
MT5_TIMEOUT = 60000 # ميلي ثانية
MT5_MAX_RETRIES = 3

# إعدادات التعلم الآلي
ML_TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 32,
    'learning_rate': 0.001,
    'validation_split': 0.2
}

# إعدادات التعلم المعزز
RL_TRAINING_CONFIG = {
    'total_timesteps': 100000,
    'learning_rate': 0.0003,
    'gamma': 0.99,
    'gae_lambda': 0.95
}

# إعدادات التعلم التوليدي
GAN_TRAINING_CONFIG = {
    'epochs': 50,
    'batch_size': 64,
    'learning_rate': 0.0002
}

# إعدادات التعلم المباشر
ONLINE_LEARNING_CONFIG = {
    'window_size': 100,
    'update_frequency': 10,
    'learning_rate': 0.01
}

# إعدادات التنبؤ
PREDICTION_CONFIG = {
    'sequence_length': 100,
    'prediction_horizon': 10,
    'confidence_threshold': 0.7
}

# إعدادات المراقبة
MONITORING_CONFIG = {
    'health_check_interval': 30, # ثواني
    'performance_update_interval': 60, # ثواني
    'telegram_update_interval': 300 # ثواني (5 دقائق)
}

# إعدادات السجلات
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s| %(name)s| %(levelname)s| %(message)s',
    'date_format': '%Y-%m-%d %H:%M:%S'
}

# إعدادات النظام
SYSTEM_CONFIG = {
    'max_threads': 10,
    'queue_size': 1000,
    'buffer_size': 10000
}

# إعدادات الأداء
PERFORMANCE_CONFIG = {
    'max_memory_usage_gb': 8.0,
    'max_cpu_usage_percent': 80.0,
    'max_disk_usage_percent': 90.0
}

# إعدادات الأمان
SECURITY_CONFIG = {
    'encryption_enabled': True,
    'key_rotation_days': 30,
    'max_login_attempts': 5
}

# إعدادات النسخ الاحتياطي
BACKUP_CONFIG = {
    'backup_enabled': True,
    'backup_interval_hours': 24,
    'backup_path': 'data/backups/',
    'max_backups': 10
}

# إعدادات الاختبار
TESTING_CONFIG = {
    'test_mode': False,
    'test_data_path': 'data/test_data/',
    'test_results_path': 'data/test_results/'
}

# إعدادات التطوير
DEVELOPMENT_CONFIG = {
    'debug_mode': False,
    'profiling_enabled': False,
    'memory_profiling_enabled': False
}

# إعدادات التوزيع
DISTRIBUTION_CONFIG = {
    'distributed_training_enabled': False,
    'num_workers': 4,
    'gpu_acceleration_enabled': True
}

# إعدادات التكامل
INTEGRATION_CONFIG = {
    'api_enabled': True,
    'websocket_enabled': True,
    'rest_api_port': 8080
}

# إعدادات التخصيص
CUSTOMIZATION_CONFIG = {
    'theme': 'dark',
    'language': 'ar',
    'timezone': 'Africa/Cairo'
}

# إعدادات التقييم
EVALUATION_CONFIG = {
    'evaluation_metrics': ['accuracy', 'precision', 'recall', 'f1_score'],
    'cross_validation_folds': 5,
    'test_size': 0.2
}

# إعدادات التعلم الآلي المتقدم
ADVANCED_ML_CONFIG = {
    'hyperparameter_tuning_enabled': True,
    'auto_ml_enabled': True,
    'ensemble_methods_enabled': True
}

# إعدادات التعلم المعزز المتقدم
ADVANCED_RL_CONFIG = {
    'multi_agent_enabled': False,
    'hierarchical_rl_enabled': True,
    'transfer_learning_enabled': True
}

# إعدادات التعلم التوليدي المتقدم
ADVANCED_GAN_CONFIG = {
    'conditional_gan_enabled': True,
    'wasserstein_gan_enabled': True,
    'style_gan_enabled': False
}

# إعدادات التعلم المباشر المتقدم
ADVANCED_ONLINE_LEARNING_CONFIG = {
    'continual_learning_enabled': True,
    'meta_learning_enabled': False,
    'few_shot_learning_enabled': True
}

# إعدادات التنبؤ المتقدم
ADVANCED_PREDICTION_CONFIG = {
    'uncertainty_quantification_enabled': True,
    'anomaly_detection_enabled': True,
    'market_regime_detection_enabled': True
}

# إعدادات المراقبة المتقدمة
ADVANCED_MONITORING_CONFIG = {
    'real_time_monitoring_enabled': True,
    'predictive_maintenance_enabled': True,
    'automated_alerting_enabled': True
}
