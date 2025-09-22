# config/model_config.py
import torch
import os

# === إعدادات النظام المتقدم ===
# إعدادات التوازي والتدريب
USE_PARALLEL_TRAINING = True
MAX_TRAINING_WORKERS = min(4, os.cpu_count())  # استخدام 4 أو عدد الأنوية الأقل
TRAINING_TIMEOUT = 3600  # 1 ساعة كحد أقصى

# إعدادات الذاكرة لـ GPU
if torch.cuda.is_available():
    GPU_MEMORY_FRACTION = 0.8  # استخدام 80% من الذاكرة
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)

# مسارات الحفظ
MODEL_SAVE_PATH = "data/trained_models/"
MODEL_BACKUP_PATH = "data/trained_models/backup/"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(MODEL_BACKUP_PATH, exist_ok=True)

# === الإعدادات الأساسية ===

# إعدادات التدريب العام
BATCH_SIZE = 128  # زيادة من 64 للاستفادة من GPU
EPOCHS = 100
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42

# معلومات الجهاز
def get_device_info():
    """الحصول على معلومات مفصلة عن الجهاز"""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_memory, total_memory = torch.cuda.mem_get_info()
        return {
            'name': torch.cuda.get_device_name(0),
            'memory_total': total_memory,
            'memory_free': free_memory,
            'compute_capability': f"{props.major}.{props.minor}",
            'cores': props.multi_processor_count,
            'cuda_version': torch.version.cuda
        }
    return {'name': 'CPU', 'memory_total': 'N/A'}

# طباعة معلومات الجهاز
device_info = get_device_info()
print(f"🚀 Training Device: {DEVICE}")
if DEVICE == 'cuda':
    print(f"🎮 GPU: {device_info['name']}")
    print(f"🧠 GPU Memory: {device_info['memory_total'] / 1024**3:.2f} GB")
    print(f"⚡ Compute Capability: {device_info['compute_capability']}")
    print(f"🔢 CUDA Cores: {device_info['cores']}")

# === إعدادات النماذج ===

# إعدادات Reinforcement Learning - PPO
RL_CONFIG = {
    'gamma': 0.99,
    'learning_rate': 3e-4,
    'buffer_size': 100000,
    'batch_size': 128,
    'n_steps': 2048,
    'n_epochs': 10,
    'clip_range': 0.2,
    'gae_lambda': 0.95,
    'ent_coef': 0.01,
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'target_kl': 0.01,
    'device': DEVICE,
    'verbose': 1,
    'tensorboard_log': "logs/ppo/"
}

# DRL_CONFIG - ✅ إصلاح كامل بإضافة dropout
DRL_CONFIG = {
    'input_dim': 500,
    'learning_rate': 1e-4,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_epsilon': 0.2,
    'batch_size': 128,  # زيادة من 64
    'buffer_size': 10000,
    'target_update_freq': 100,
    'beta1': 0.9,
    'device': DEVICE,
    'hidden_dim': 256,
    'n_steps': 5,
    'entropy_coef': 0.01,
    'value_loss_coef': 0.5,
    'dropout': 0.2,  # ✅ إضافة dropout المفقودة
}

# LSTM_TRANSFORMER_CONFIG
LSTM_TRANSFORMER_CONFIG = {
    'input_dim': 300,
    'lstm_hidden_dim': 256,
    'lstm_layers': 2,
    'transformer_d_model': 512,
    'transformer_nhead': 8,
    'transformer_num_layers': 6,
    'transformer_dim_feedforward': 2048,
    'dropout': 0.1,
    'output_dim': 3,
    'sequence_length': 100,
    'device': DEVICE,
    'batch_size': 64,
    'learning_rate': 1e-4,
    'num_epochs': 100,
}

# TFT_CONFIG
TFT_CONFIG = {
    'input_size': 300,
    'hidden_size': 256,
    'num_heads': 4,
    'num_layers': 2,
    'dropout': 0.1,
    'output_size': 3,
    'device': DEVICE,
    'batch_size': 64,
    'learning_rate': 1e-4,
    'num_epochs': 100,
}

# ✅ **تحديث: تعديل XGBOOST_CONFIG ليتوافق مع xgboost_classifier.py**
XGBOOST_CONFIG = {
    'n_estimators': 1000,
    'max_depth': 10,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'n_jobs': -1,
    'tree_method': 'gpu_hist' if torch.cuda.is_available() else 'auto',  # تفعيل GPU لـ XGBoost
    'predictor': 'gpu_predictor' if torch.cuda.is_available() else 'cpu_predictor',
    'sampling_method': 'gradient_based',
    # ✅ **إضافة معلمات مفقودة قد تكون مطلوبة**
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'early_stopping_rounds': 20,
}

# GAN_CONFIG
GAN_CONFIG = {
    'latent_dim': 100,
    'generator_hidden_dim': 256,
    'discriminator_hidden_dim': 256,
    'output_dim': 300,
    'learning_rate': 0.0002,
    'beta1': 0.5,
    'device': DEVICE,
    'batch_size': 64,
    'num_epochs': 200,
    'label_smoothing': 0.1,
}

# NEURAL_ODE_CONFIG
NEURAL_ODE_CONFIG = {
    'input_dim': 300,
    'hidden_dim': 256,
    'output_dim': 3,
    'tol': 1e-3,
    'device': DEVICE,
    'batch_size': 64,
    'learning_rate': 1e-3,
    'num_epochs': 100,
}

# ✅ **تحديث: تعديل ONLINE_LEARNING_CONFIG ليكون مكتملاً ومحدثاً**
ONLINE_LEARNING_CONFIG = {
    'learning_rate': 0.01,
    'window_size': 1000,
    'update_frequency': 100,
    'device': DEVICE,
    'batch_size': 32,
    'momentum': 0.9,
    'weight_decay': 1e-4,
    'input_dim': 300,      # ✅ إضافة الحقول المفقودة
    'hidden_dim': 64,
    'output_dim': 1,
    'num_layers': 1,
}

# GNN_CONFIG - ✅ تحسين لإصلاح مشكلة الذاكرة
GNN_CONFIG = {
    'input_dim': 300,
    'hidden_dim': 64,        # ✅ تقليل من 128 إلى 64
    'num_classes': 3,
    'num_heads': 4,
    'dropout': 0.5,
    'learning_rate': 3e-4,
    'device': DEVICE,
    'sequence_length': 30,   # ✅ تقليل من 50 إلى 30
    'batch_size': 32,        # ✅ تقليل من 64 إلى 32
    'num_layers': 2,         # ✅ تقليل من 3 إلى 2
    'pooling_type': 'global_mean',
}

# === توزيع الموارد والأولويات ===
MODEL_PRIORITY_CONFIG = {
    'critical': [  # ضروري للتداول الحي
        'online_learning',
        'xgboost'
    ],
    'strategic': [  # للتحديث الاستراتيجي
        'ppo',
        'lstm_transformer'
    ],
    'advanced': [  # للتحسين المتقدم (دورياً)
        'drl_custom',
        'gnn',
        'tft',
        'gans',
        'neural_ode'
    ]
}

# جدولة التدريب حسب الاستخدام
TRAINING_SCHEDULE = {
    'real_time': [  # التداول الحي (مستمر)
        'online_learning'
    ],
    'hourly': [  # كل ساعة
        'xgboost',
        'ppo'
    ],
    'periodic': [  # دورياً (كل 3-6 ساعات)
        'lstm_transformer',
        'drl_custom',
        'gnn',
        'tft',
        'neural_ode'
    ],
    'weekly': [  # أسبوعياً
        'gans'
    ]
}

# === إدارة الموارد ===
RESOURCE_MANAGEMENT = {
    'memory_limits_mb': {
        'critical': 2048,      # 2GB للنماذج الحرجة
        'strategic': 4096,     # 4GB للنماذج الاستراتيجية
        'advanced': 8192       # 8GB للنماذج المتقدمة
    },
    'cpu_allocation': {
        'real_time': 2,        # نواة لـ التداول الحي
        'hourly': 4,           # 4 نوى للتدريب.Hourly
        'periodic': 6,         # 6 نوى للتدريب الدوري
        'weekly': 8            # 8 نوى للتدريب الأسبوعي
    },
    'gpu_memory_allocation': {
        'real_time': 0.3,      # 30% من GPU للتداول الحي
        'hourly': 0.4,         # 40% للتدريب.Hourly
        'periodic': 0.8,       # 80% للتدريب الدوري
        'weekly': 1.0          # 100% للتدريب الأسبوعي
    },
    'timeout_limits': {
        'real_time': 30,       # 30 ثانية للتداول الحي
        'hourly': 1800,        # 30 دقيقة للتدريب.Hourly
        'periodic': 7200,      # 2 ساعة للتدريب الدوري
        'weekly': 14400        # 4 ساعات للتدريب الأسبوعي
    }
}

# === تكوين التدريب المتوازي ===
PARALLEL_TRAINING_SETTINGS = {
    'enable_parallel_training': True,
    'max_concurrent_models': 3,  # الحد الأقصى للنماذج المتزامنة
    'model_priority_weights': {
        'critical': 1.0,
        'strategic': 0.7,
        'advanced': 0.4
    },
    'resource_check_before_training': True,
    'auto_scale_workers': True
}

# === إعدادات تحسين Hyperparameters ===
HYPERPARAM_OPTIMIZATION = {
    'optimizer': 'optuna',
    'n_trials': 100,
    'timeout': 3600,  # ساعة واحدة
    'direction': 'maximize',
    'sampler': 'TPESampler',
    'pruner': 'MedianPruner',
}

# === إعدادات Feature Engineering ===
FEATURE_ENGINEERING = {
    'num_technical_indicators': 500,
    'max_window_size': 200,
    'include_lag_features': True,
    'lag_periods': [1, 2, 3, 5, 10, 20],
    'include_rolling_features': True,
    'rolling_windows': [5, 10, 20, 50, 100],
    'include_volatility_features': True,
    'volatility_windows': [10, 20, 50],
    'include_momentum_features': True,
    'momentum_windows': [10, 20, 50],
}

# === إعدادات Market Regime Detection ===
MARKET_REGIME_DETECTION = {
    'n_regimes': 3,  # صاعد, هابط, جانبي
    'features_for_regime_detection': 50,
    'model_type': 'lstm',
    'sequence_length': 50,
    'hidden_dim': 128,
    'num_epochs': 50,
}

# === إعدادات Uncertainty Quantification ===
UNCERTAINTY_QUANTIFICATION = {
    'mc_dropout_samples': 100,
    'confidence_threshold': 0.8,
    'risk_tolerance': 0.2,
    'temperature_scaling': 1.0,
}

# === إعدادات مراقبة الأداء ===
PERFORMANCE_MONITORING = {
    'log_frequency': 10,
    'save_checkpoints': True,
    'checkpoint_frequency': 50,
    'early_stopping_patience': 20,
    'gradient_clipping': 1.0,
    'validation_split': 0.2,
    'monitor_metric': 'val_loss',
}

# === إعدادات التوازي المتقدم ===
PARALLEL_TRAINING_CONFIG = {
    'max_workers': MAX_TRAINING_WORKERS,
    'timeout': TRAINING_TIMEOUT,
    'use_process_pool': False,  # False لـ ThreadPool, True لـ ProcessPool
    'memory_monitoring': True,
    'progress_callback_frequency': 5,
}

# === إعدادات TensorBoard ===
TENSORBOARD_CONFIG = {
    'log_dir': 'logs/tensorboard/',
    'flush_secs': 120,
    'max_queue': 10,
    'purge_step': None,
}

# === إعدادات التسجيل والسجلات ===
LOGGING_CONFIG = {
    'model_training_logs': 'logs/training/',
    'performance_logs': 'logs/performance/',
    'debug_logs': 'logs/debug/',
    'max_log_size': 10 * 1024 * 1024,  # 10MB
    'backup_count': 5,
}

# إنشاء مجلدات السجلات
for log_dir in [LOGGING_CONFIG['model_training_logs'], 
                LOGGING_CONFIG['performance_logs'], 
                LOGGING_CONFIG['debug_logs'],
                TENSORBOARD_CONFIG['log_dir']]:
    os.makedirs(log_dir, exist_ok=True)

print("✅ Model configuration loaded successfully!")
print(f"📊 Using device: {DEVICE}")
if DEVICE == 'cuda':
    print(f"🎮 GPU Acceleration: ENABLED")
else:
    print(f"⚠️  GPU Acceleration: DISABLED - Using CPU")