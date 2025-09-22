# main.py
# -*- coding: utf-8 -*-
import argparse
import logging
import sys
import os
import time
import random
from datetime import datetime
import signal
import json
import psutil
import numpy as np
import pandas as pd

# إضافة مسار src إلى sys.path
project_root = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, src_path)

# Import logging setup first to ensure logger is configured
from src.utils.logger import setup_logging, get_logger

# Setup logging early
setup_logging()
logger = get_logger(__name__)

# Import configuration
try:
    from config.mt5_config import MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, SYMBOL, DATA_LOOKBACK_DAYS, DATA_TIMEFRAME
    from config.telegram_config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
    from config.trading_config import MIN_CONFIDENCE_THRESHOLD, MIN_TRADES, MAX_TRADES, BACKTEST_INTERVAL_HOURS
    from config.model_config import DEVICE, USE_PARALLEL_TRAINING, MAX_TRAINING_WORKERS, PARALLEL_TRAINING_CONFIG
except ImportError as e:
    logger.error(f"Error importing configuration: {e}")
    sys.exit(1)

# Import core components - Use the get_* functions as singletons are defined in the code snippets
try:
    # Data Processing
    from src.data_processing.data_fetcher import get_data_fetcher
    from src.data_processing.feature_engineering import get_feature_engineer
    from src.data_processing.data_preprocessor import get_data_preprocessor
    # Backtesting
    from src.backtesting.random_backtester import get_backtester
    from src.backtesting.strategy_backtester import get_strategy_backtester
    from src.backtesting.performance_analyzer import get_performance_analyzer
    from src.backtesting.trade_recorder import get_trade_recorder
    # AI Models
    from src.ai_models.reinforcement_learning.ppo_model import get_ppo_model
    from src.ai_models.reinforcement_learning.drl_custom import get_drl_system
    from src.ai_models.time_series.lstm_transformer import get_lstm_transformer_system
    from src.ai_models.time_series.tft_model import get_tft_system
    from src.ai_models.time_series.neural_ode import get_neural_ode_system
    from src.ai_models.classification.xgboost_classifier import get_xgboost_classifier
    from src.ai_models.classification.gnn_model import get_gnn_system
    from src.ai_models.generative.gans import get_gan_system
    from src.ai_models.online_learning.online_models import get_online_trading_predictor
    # Trading
    from src.trading.trading_engine import get_trading_engine
    from src.trading.strategy_manager import get_strategy_manager
    from src.trading.risk_management import get_risk_manager
    # Monitoring
    from src.monitoring.health_monitor import get_health_monitor
    from src.monitoring.performance_dashboard import get_performance_dashboard
    from src.monitoring.telegram_bot import get_telegram_bot, init_telegram_bot
    # إضافة الاستيراد للتوازي
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import torch
    
    # ✅ **إضافة استيراد MT5**
    import MetaTrader5 as mt5
except Exception as e:
    logger.error(f"Error importing modules: {e}")
    logger.error("Please check your project structure and sys.path.")
    sys.exit(1)

class TradingAISystem:
    """نظام التداول الذكي المتقدم"""
    def __init__(self):
        self.is_running = False
        self.data_fetcher = None
        self.feature_engineer = None
        self.data_preprocessor = None
        self.backtester = None
        self.strategy_backtester = None
        self.performance_analyzer = None
        self.trade_recorder = None
        self.ppo_model = None
        self.drl_system = None
        self.lstm_transformer_system = None
        self.tft_system = None
        self.neural_ode_system = None
        self.xgboost_classifier = None
        self.gnn_system = None
        self.gan_system = None
        self.online_learning_system = None
        self.trading_engine = None
        self.strategy_manager = None
        self.risk_manager = None
        self.health_monitor = None
        self.performance_dashboard = None
        self.telegram_bot = None
        self.initial_backtest_trades = None
        self.historical_data = None

    def initialize_components(self):
        """تهيئة المكونات باستخدام دوال get_* لتوفير النماذج المطلوبة"""
        logger.info("🔧 جاري تهيئة مكونات النظام...")
        start_time = time.time()
        try:
            # Data Processing
            self.data_fetcher = get_data_fetcher()
            self.feature_engineer = get_feature_engineer()
            self.data_preprocessor = get_data_preprocessor()
            # Backtesting
            self.backtester = get_backtester()
            self.strategy_backtester = get_strategy_backtester()
            self.performance_analyzer = get_performance_analyzer()
            self.trade_recorder = get_trade_recorder()
            # AI Models
            self.ppo_model = get_ppo_model()
            self.drl_system = get_drl_system()
            self.lstm_transformer_system = get_lstm_transformer_system()
            self.tft_system = get_tft_system()
            self.neural_ode_system = get_neural_ode_system()
            self.xgboost_classifier = get_xgboost_classifier()
            self.gnn_system = get_gnn_system()
            self.gan_system = get_gan_system()
            self.online_learning_system = get_online_trading_predictor()
            # Trading
            self.trading_engine = get_trading_engine()
            self.strategy_manager = get_strategy_manager()
            self.risk_manager = get_risk_manager()
            # Monitoring
            self.health_monitor = get_health_monitor()
            self.performance_dashboard = get_performance_dashboard()
            self.telegram_bot = get_telegram_bot()
            logger.info("✅ تم تهيئة جميع مكونات النظام بنجاح")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في تهيئة المكونات: {e}")
            return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت تهيئة المكونات: {end_time - start_time:.2f} ثانية")

    def setup_project(self):
        """إعداد المشروع والبيئة"""
        logger.info("🔧 جاري إعداد المشروع...")
        start_time = time.time()
        try:
            # **الخطوة 1: الاتصال بـ MT5 أولاً**
            self.data_fetcher = get_data_fetcher()
            if self.data_fetcher:
                if hasattr(self.data_fetcher, 'connect'):
                    if not self.data_fetcher.connect():
                        logger.error("❌ فشل الاتصال بـ MT5 عبر data_fetcher")
                        return False
                    else:
                        logger.info("✅ تم الاتصال بنجاح بـ MT5")
                else:
                    logger.warning("data_fetcher.connect method not found. Assuming connection handled elsewhere.")
            else:
                logger.error("❌ data_fetcher غير مهيأ")
                return False
            
            # **الخطوة 2: تهيئة المكونات الأخرى**
            if not self.initialize_components():
                logger.error("❌ فشل في تهيئة المكونات الأساسية")
                return False
            
            # بدء بوت Telegram
            if self.telegram_bot:
                if init_telegram_bot():
                    logger.info("✅ تم بدء بوت تليجرام بنجاح")
                else:
                    logger.error("❌ فشل في بدء بوت تليجرام")
            else:
                logger.warning("⚠️ بوت تليجرام غير مهيأ")
            
            # إرسال رسالة بدء التشغيل
            if self.telegram_bot:
                try:
                    account_info = self.data_fetcher.get_account_info()
                    balance = account_info.get('balance', 'غير متوفر') if account_info else 'غير متوفر'
                    currency = account_info.get('currency', 'USD') if account_info else 'USD'
                    message = (
                        "🚀 *بدء تشغيل نظام التداول الذكي*\n"
                        f"📈 الرصيد الحالي: ${balance} {currency}\n"
                        f"🕒 الوقت: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                    )
                    self.telegram_bot.queue_message(message)
                except Exception as e:
                    logger.error(f"❌ خطأ في إرسال رسالة بدء التشغيل: {e}")
            
            logger.info("✅ تم إعداد المشروع بنجاح")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في إعداد المشروع: {str(e)}")
            return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت الإعداد: {end_time - start_time:.2f} ثانية")

    def fetch_data(self):
        """جلب البيانات من MT5"""
        logger.info("📥 جاري جلب البيانات من MT5...")
        start_time = time.time()
        try:
            if not self.data_fetcher:
                logger.error("❌ data_fetcher غير مهيأ")
                return None
            
            # جلب البيانات التاريخية
            raw_data = self.data_fetcher.get_historical_data(
                timeframe=getattr(mt5, f"TIMEFRAME_{DATA_TIMEFRAME}", mt5.TIMEFRAME_M1),
                days_back=DATA_LOOKBACK_DAYS
            )
            
            if raw_data is None or len(raw_data) == 0:
                logger.error("❌ فشل في جلب البيانات أو لا توجد بيانات")
                return None
            
            logger.info(f"✅ تم جلب {len(raw_data)} نقطة بيانات")
            self.historical_data = raw_data
            return raw_data
        except Exception as e:
            logger.error(f"❌ خطأ في جلب البيانات: {str(e)}")
            return None
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت جلب البيانات: {end_time - start_time:.2f} ثانية")

    def process_data(self, raw_data):
        """معالجة البيانات"""
        logger.info("⚙️ جاري معالجة البيانات...")
        start_time = time.time()
        try:
            if raw_data is None or len(raw_data) == 0:
                logger.error("❌ لا توجد بيانات أولية للمعالجة")
                return None
            
            # استخراج المؤشرات الفنية مع الحفاظ على الأعمدة الأصلية
            engineered_data = self.feature_engineer.create_technical_indicators(raw_data)
            if engineered_data is None or len(engineered_data) == 0:
                logger.error("❌ فشل في استخراج المؤشرات الفنية")
                return None
            
            # معالجة البيانات
            if hasattr(self.data_preprocessor, 'preprocess_data'):
                processed_data = self.data_preprocessor.preprocess_data(engineered_data)
            else:
                logger.warning("⚠️ data_preprocessor لا يحتوي على دالة preprocess_data، سيتم استخدام البيانات كما هي")
                processed_data = engineered_data
            
            if processed_data is None or len(processed_data) == 0:
                logger.error("❌ فشل في معالجة البيانات أو لا توجد بيانات معالجة")
                return None
            
            logger.info("✅ تم معالجة البيانات بنجاح")
            return processed_data
        except Exception as e:
            logger.error(f"❌ خطأ في معالجة البيانات: {str(e)}")
            return None
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت معالجة البيانات: {end_time - start_time:.2f} ثانية")

    def run_initial_backtesting(self, data):
        """إجراء الاختبارات الخلفية الأولية"""
        logger.info("🔬 جاري إجراء الاختبارات الخلفي العشوائي الأولي...")
        start_time = time.time()
        try:
            if not self.backtester:
                logger.error("❌ backtester غير مهيأ")
                return False
            
            # إرسال رسالة بدء الاختبار الخلفي
            if self.telegram_bot:
                try:
                    self.telegram_bot.queue_message("🔬 *بدء الاختبار الخلفي العشوائي الأولي*")
                except Exception as e:
                    logger.error(f"❌ خطأ في إرسال رسالة بدء الاختبار الخلفي: {e}")
            
            # تمرير البيانات إلى backtester
            if data is not None:
                self.backtester.historical_data = data
                logger.debug("✅ تم تمرير البيانات إلى RandomBacktester")
            else:
                logger.error("❌ البيانات المقدمة للاختبار الخلفي فارغة")
                return False
            
            # إنشاء عدد عشوائي من الصفقات بين 10,000 و 15,000
            trade_count = random.randint(MIN_TRADES, MAX_TRADES)
            logger.info(f"🎲 سيتم إنشاء {trade_count} صفقة عشوائية")
            
            # تنفيذ الاختبار الخلفي
            backtest_results = self.backtester.run_backtest(trade_count=trade_count)
            if not backtest_results:
                logger.error("❌ فشل في إجراء الاختبار الخلفي أو لم تُرجع نتائج")
                return False
            
            # تحليل النتائج
            if self.performance_analyzer and 'trades' in backtest_results:
                try:
                    analysis = self.performance_analyzer.generate_performance_report(backtest_results['trades'])
                    backtest_results.update(analysis)
                except Exception as e:
                    logger.error(f"❌ خطأ في تحليل نتائج الاختبار الخلفي: {e}")
            
            # تسجيل الصفقات
            if self.trade_recorder and 'trades' in backtest_results:
                try:
                    self.trade_recorder.save_trades(backtest_results['trades'])
                except Exception as e:
                    logger.error(f"❌ خطأ في تسجيل الصفقات: {e}")
            
            # حفظ قائمة الصفقات للاستخدام في تدريب النماذج
            if 'trades' in backtest_results:
                self.initial_backtest_trades = backtest_results['trades']
                logger.info(f"✅ تم حفظ {len(self.initial_backtest_trades)} صفقة من الاختبار الخلفي العشوائي")
                
                # التحقق من الحد الأدنى
                if len(self.initial_backtest_trades) < MIN_TRADES:
                    logger.warning(f"⚠️ عدد الصفقات {len(self.initial_backtest_trades)} أقل من الحد المطلوب {MIN_TRADES}")
            
            # حفظ نتائج الاختبار
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                os.makedirs("data/backtest_results", exist_ok=True)
                filename = f"data/backtest_results/random_backtest_{timestamp}.json"
                
                import copy
                serializable_results = copy.deepcopy(backtest_results)
                
                def convert_for_json(obj):
                    if isinstance(obj, dict):
                        return {k: convert_for_json(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [convert_for_json(item) for item in obj]
                    elif isinstance(obj, (pd.Timestamp, datetime)):
                        return obj.isoformat()
                    elif isinstance(obj, np.integer):
                        return int(obj)
                    elif isinstance(obj, np.floating):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, (np.bool_, bool)):
                        return bool(obj)
                    elif pd.isna(obj):
                        return None
                    else:
                        try:
                            json.dumps(obj)
                            return obj
                        except (TypeError, ValueError):
                            return str(obj) if obj is not None else None
                
                serializable_results = convert_for_json(serializable_results)
                
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(serializable_results, f, indent=2, ensure_ascii=False, default=str)
                logger.info(f"💾 تم حفظ نتائج الاختبار الخلفي في: {filename}")
            except Exception as e:
                logger.error(f"❌ خطأ في حفظ نتائج الاختبار الخلفي: {str(e)}")
            
            # إرسال رسالة نتائج الاختبار الخلفي
            if self.telegram_bot and backtest_results:
                try:
                    total_trades = backtest_results.get('total_trades', 0)
                    winning_trades = backtest_results.get('winning_trades', 0)
                    losing_trades = total_trades - winning_trades if total_trades > 0 else 0
                    starting_balance = backtest_results.get('starting_balance', 10000.0)
                    ending_balance = backtest_results.get('ending_balance', starting_balance + backtest_results.get('total_profit', 0.0))
                    execution_time_seconds = backtest_results.get('execution_time', 0)
                    duration = "حسب التنفيذ الفعلي"
                    period = f"{DATA_LOOKBACK_DAYS} Days (M1 Data)"
                    profit_factor = backtest_results.get('profit_factor', 0.0)
                    max_drawdown = abs(backtest_results.get('max_loss', 0.0)) if 'max_loss' in backtest_results else 0.0
                    new_strategy_version = "تحليل أداء عشوائي"
                    
                    self.telegram_bot.send_backtest_results(
                        starting_balance=starting_balance,
                        ending_balance=ending_balance,
                        total_trades=total_trades,
                        profitable_trades=winning_trades,
                        losing_trades=losing_trades,
                        duration=duration,
                        period=period,
                        profit_factor=profit_factor,
                        max_drawdown=max_drawdown,
                        new_strategy_version=new_strategy_version,
                        execution_time_seconds=execution_time_seconds
                    )
                except Exception as e:
                    logger.error(f"❌ خطأ في إرسال رسالة نتائج الاختبار الخلفي: {e}")
            
            logger.info("✅ تم إجراء الاختبارات الخلفية الأولية بنجاح")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في الاختبارات الخلفية: {str(e)}")
            return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت الاختبارات الخلفية: {end_time - start_time:.2f} ثانية")

    def _train_model_safe(self, train_func, model_name=""):
        """وظيفة آمنة لتدريب النموذج مع معالجة الأخطاء"""
        try:
            logger.info(f"🚀 بدء تدريب نموذج {model_name}...")
            result = train_func()
            if result:
                logger.info(f"✅ انتهى تدريب نموذج {model_name} بنجاح")
            else:
                logger.error(f"❌ فشل تدريب نموذج {model_name}")
            return result
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب {model_name}: {str(e)}")
            return False

    def train_all_models_parallel_gpu(self):
        """تدريب جميع النماذج بالتوازي على GPU"""
        logger.info("🤖 جاري تدريب جميع النماذج بالتوازي على GPU...")
        start_time = time.time()
        try:
            # التحقق من بيانات الاختبار الخلفي
            if not self.initial_backtest_trades or len(self.initial_backtest_trades) == 0:
                logger.error("❌ لا توجد بيانات صفقات من الاختبار الخلفي العشوائي لتدريب النماذج")
                return False
            
            # الحصول على البيانات التاريخية
            historical_data = self.backtester.historical_data
            if historical_data is None or historical_data.empty:
                logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                return False
            
            # التحقق من توفر GPU
            try:
                if isinstance(DEVICE, torch.device):
                    device_obj = DEVICE
                elif isinstance(DEVICE, str):
                    device_obj = torch.device(DEVICE)
                else:
                    device_obj = torch.device('cpu')
                
                if device_obj.type == 'cuda' and torch.cuda.is_available():
                    logger.info(f"✅ استخدام GPU: {torch.cuda.get_device_name(0)}")
                    free_memory = torch.cuda.mem_get_info()[0]
                    logger.info(f"📊 الذاكرة الحرة: {free_memory / 1024**3:.2f} GB")
                else:
                    logger.warning("⚠️ GPU غير متوفر، سيتم استخدام CPU")
                    device_obj = torch.device('cpu')
            except Exception as e:
                logger.warning(f"⚠️ خطأ في التحقق من GPU، سيتم استخدام CPU: {str(e)}")
                device_obj = torch.device('cpu')
            
            # تعريف وظائف التدريب
            training_tasks = []
            
            # 1. PPO Model
            if self.ppo_model and hasattr(self.ppo_model, 'train_from_backtest_trades'):
                training_tasks.append(('PPO', lambda: self._train_model_safe(
                    lambda: self.ppo_model.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="PPO"
                )))
            
            # 2. DRL Custom Model
            if self.drl_system and hasattr(self.drl_system, 'train_from_backtest_trades'):
                training_tasks.append(('DRL', lambda: self._train_model_safe(
                    lambda: self.drl_system.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="DRL"
                )))
            
            # 3. LSTM Transformer
            if self.lstm_transformer_system and hasattr(self.lstm_transformer_system, 'train_from_backtest_trades'):
                training_tasks.append(('LSTM-Transformer', lambda: self._train_model_safe(
                    lambda: self.lstm_transformer_system.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="LSTM-Transformer"
                )))
            
            # 4. TFT Model
            if self.tft_system and hasattr(self.tft_system, 'train_from_backtest_trades'):
                training_tasks.append(('TFT', lambda: self._train_model_safe(
                    lambda: self.tft_system.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="TFT"
                )))
            
            # 5. Neural ODE
            if self.neural_ode_system and hasattr(self.neural_ode_system, 'train_from_backtest_trades'):
                training_tasks.append(('Neural-ODE', lambda: self._train_model_safe(
                    lambda: self.neural_ode_system.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="Neural-ODE"
                )))
            
            # 6. XGBoost Classifier
            if self.xgboost_classifier and hasattr(self.xgboost_classifier, 'train_from_backtest_trades'):
                training_tasks.append(('XGBoost', lambda: self._train_model_safe(
                    lambda: self.xgboost_classifier.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="XGBoost"
                )))
            
            # 7. GNN Model
            if self.gnn_system and hasattr(self.gnn_system, 'train_from_backtest_trades'):
                training_tasks.append(('GNN', lambda: self._train_model_safe(
                    lambda: self.gnn_system.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="GNN"
                )))
            
            # 8. GAN System (تدريب أقل أولوية)
            if self.gan_system and hasattr(self.gan_system, 'train_from_backtest_trades'):
                training_tasks.append(('GAN', lambda: self._train_model_safe(
                    lambda: self.gan_system.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="GAN"
                )))
            
            # 9. Online Learning System
            if self.online_learning_system and hasattr(self.online_learning_system, 'train_from_backtest_trades'):
                training_tasks.append(('Online-Learning', lambda: self._train_model_safe(
                    lambda: self.online_learning_system.train_from_backtest_trades(self.initial_backtest_trades, historical_data),
                    model_name="Online-Learning"
                )))
            
            if not training_tasks:
                logger.error("❌ لا توجد نماذج متاحة للتدريب")
                return False
            
            # إرسال رسالة بدء التدريب
            if self.telegram_bot:
                try:
                    self.telegram_bot.queue_message(
                        f"🏋️‍♂️ *بدء تدريب النماذج*\n"
                        f"📊 عدد النماذج: {len(training_tasks)}\n"
                        f"🔢 عدد الصفقات: {len(self.initial_backtest_trades)}"
                    )
                except Exception as e:
                    logger.error(f"❌ خطأ في إرسال رسالة بدء التدريب: {e}")
            
            # تدريب النماذج بالتوازي مع الحد الأقصى للعمالة
            max_workers = min(MAX_TRAINING_WORKERS, len(training_tasks))
            logger.info(f"⚙️ عدد خيوط التدريب: {max_workers}")
            
            trained_models_count = 0
            failed_models = []
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # تقديم المهام
                future_to_model = {executor.submit(task_func): model_name for model_name, task_func in training_tasks}
                
                # جمع النتائج
                for future in as_completed(future_to_model):
                    model_name = future_to_model[future]
                    try:
                        success = future.result()
                        if success:
                            trained_models_count += 1
                            logger.info(f"✅ تم تدريب نموذج {model_name} بنجاح")
                        else:
                            failed_models.append(model_name)
                            logger.error(f"❌ فشل تدريب نموذج {model_name}")
                    except Exception as e:
                        logger.error(f"❌ خطأ في تدريب نموذج {model_name}: {str(e)}")
            
            # تقييم النتائج
            success_rate = trained_models_count / len(training_tasks) if len(training_tasks) > 0 else 0
            logger.info(f"📊 معدل نجاح التدريب: {success_rate:.2%} ({trained_models_count}/{len(training_tasks)})")
            
            if success_rate == 1.0:
                logger.info("✅ ✅ ✅ جميع النماذج تم تدريبها بنجاح! ✅ ✅ ✅")
            elif success_rate >= 0.8:
                logger.info("✅ معظم النماذج تم تدريبها بنجاح")
            elif success_rate > 0:
                logger.warning("⚠️ بعض النماذج تم تدريبها بنجاح")
            else:
                logger.error("❌ لم يتم تدريب أي نموذج بنجاح")
            
            # إنشاء استراتيجية أولية
            if trained_models_count > 0 and self.strategy_manager and self.performance_analyzer:
                if self.initial_backtest_trades:
                    # تحليل الأداء للحصول على القواعد والـ TP/SL الديناميكي
                    performance_analysis = self.performance_analyzer.generate_performance_report(self.initial_backtest_trades)
                    if performance_analysis:
                        strategy_created = self.strategy_manager.create_strategy_from_performance_analysis(
                            performance_analysis,
                            "initial_pattern_strategy"
                        )
                        if strategy_created:
                            self.strategy_manager.activate_strategy("initial_pattern_strategy")
                            self.strategy_manager.save_strategies()
                            logger.info("✅ تم إنشاء واستخدام استراتيجية مبنية على التحليل بنجاح")
                        else:
                            logger.error("❌ فشل في إنشاء استراتيجية من التحليل")
                            strategy_created_default = self.strategy_manager.create_initial_strategy()
                            if strategy_created_default:
                                logger.info("✅ تم إنشاء استراتيجية افتراضية كبديل")
                            else:
                                logger.error("❌ فشل في إنشاء استراتيجية افتراضية")
                    else:
                        logger.error("❌ فشل في تحليل الأداء من الصفقات العشوائية")
                        strategy_created_default = self.strategy_manager.create_initial_strategy()
                        if strategy_created_default:
                            logger.info("✅ تم إنشاء استراتيجية افتراضية كبديل")
                        else:
                            logger.error("❌ فشل في إنشاء استراتيجية افتراضية")
                else:
                    logger.error("❌ لا توجد صفقات لتحليل الأداء")
                    strategy_created_default = self.strategy_manager.create_initial_strategy()
                    if strategy_created_default:
                        logger.info("✅ تم إنشاء استراتيجية افتراضية كبديل")
                    else:
                        logger.error("❌ فشل في إنشاء استراتيجية افتراضية")
            elif trained_models_count > 0 and self.strategy_manager:
                strategy_created = self.strategy_manager.create_initial_strategy()
                if strategy_created:
                    logger.info("✅ تم إنشاء استراتيجية أولية بنجاح بعد تدريب النماذج")
                else:
                    logger.error("❌ فشل في إنشاء استراتيجية أولية")
            
            return trained_models_count > 0
        except Exception as e:
            logger.error(f"❌ خطأ في التدريب المتوازي: {str(e)}")
            return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت التدريب المتوازي: {end_time - start_time:.2f} ثانية")

    def train_all_models(self):
        """تدريب جميع النماذج"""
        return self.train_all_models_parallel_gpu()

    def run_live_trading(self):
        """بدء التداول الحي"""
        logger.info("🎮 جاري بدء التداول...")
        start_time = time.time()
        try:
            if not self.trading_engine:
                logger.error("❌ trading_engine غير مهيأ")
                return False
            
            # إرسال رسالة بدء التداول
            if self.telegram_bot:
                try:
                    self.telegram_bot.queue_message("🎮 *بدء التداول الحي*")
                except Exception as e:
                    logger.error(f"❌ خطأ في إرسال رسالة بدء التداول: {e}")
            
            # بدء التداول
            if hasattr(self.trading_engine, 'start_trading'):
                trading_success = self.trading_engine.start_trading()
            elif hasattr(self.trading_engine, 'run'):
                trading_success = self.trading_engine.run()
            else:
                logger.error("❌ لا توجد دالة مناسبة لبدء التداول في trading_engine")
                return False
            
            if trading_success:
                logger.info("✅ تم بدء التداول بنجاح")
                return True
            else:
                logger.error("❌ فشل في بدء التداول")
                return False
        except Exception as e:
            logger.error(f"❌ خطأ في بدء التداول: {str(e)}")
            return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت بدء التداول: {end_time - start_time:.2f} ثانية")

    def run_periodic_backtesting(self):
        """إجراء الاختبارات الخلفية الدورية باستخدام استراتيجية فعلية"""
        logger.info("🔬 جاري إجراء الاختبارات الخلفية الدورية باستخدام الاستراتيجية الحالية...")
        start_time = time.time()
        try:
            # جلب البيانات الحديثة
            historical_data = self.fetch_data()
            if historical_data is None:
                logger.error("❌ فشل في جلب البيانات الحديثة للاختبار الخلفي الدوري")
                return None
            
            # استخدام strategy_backtester
            if self.strategy_backtester and historical_data is not None:
                self.strategy_backtester.historical_data = historical_data
                backtest_results = self.strategy_backtester.run_backtest()
                if backtest_results:
                    # حفظ النتائج
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    os.makedirs("data/backtest_results", exist_ok=True)
                    filename = f"data/backtest_results/strategy_backtest_{timestamp}.json"
                    
                    try:
                        import copy
                        serializable_results = copy.deepcopy(backtest_results)
                        
                        def convert_for_json(obj):
                            if isinstance(obj, dict):
                                return {k: convert_for_json(v) for k, v in obj.items()}
                            elif isinstance(obj, list):
                                return [convert_for_json(item) for item in obj]
                            elif isinstance(obj, (pd.Timestamp, datetime)):
                                return obj.isoformat()
                            elif isinstance(obj, np.integer):
                                return int(obj)
                            elif isinstance(obj, np.floating):
                                return float(obj)
                            elif isinstance(obj, np.ndarray):
                                return obj.tolist()
                            elif isinstance(obj, (np.bool_, bool)):
                                return bool(obj)
                            elif pd.isna(obj):
                                return None
                            else:
                                try:
                                    json.dumps(obj)
                                    return obj
                                except (TypeError, ValueError):
                                    return str(obj) if obj is not None else None
                        
                        serializable_results = convert_for_json(serializable_results)
                        
                        with open(filename, 'w', encoding='utf-8') as f:
                            json.dump(serializable_results, f, indent=2, ensure_ascii=False, default=str)
                        logger.info(f"💾 تم حفظ نتائج الاختبار الخلفي الاستراتيجي في: {filename}")
                    except Exception as e:
                        logger.error(f"❌ خطأ في حفظ نتائج الاختبار الخلفي الاستراتيجي: {str(e)}")
                    
                    # إرسال رسالة نتائج الاختبار الخلفي
                    if self.telegram_bot:
                        try:
                            total_trades = backtest_results.get('total_trades', 0)
                            winning_trades = backtest_results.get('winning_trades', 0)
                            losing_trades = total_trades - winning_trades if total_trades > 0 else 0
                            starting_balance = backtest_results.get('starting_balance', 10000.0)
                            ending_balance = backtest_results.get('ending_balance',
                                                                  starting_balance + backtest_results.get('total_profit', 0.0))
                            execution_time_seconds = backtest_results.get('execution_time', 0)
                            duration = "حسب التنفيذ الفعلي"
                            period = f"{DATA_LOOKBACK_DAYS} Days (M1 Data)"
                            profit_factor = backtest_results.get('profit_factor', 0.0)
                            max_drawdown = abs(backtest_results.get('max_loss', 0.0)) if 'max_loss' in backtest_results else 0.0
                            new_strategy_version = "تحديث استراتيجي دوري"
                            
                            self.telegram_bot.send_backtest_results(
                                starting_balance=starting_balance,
                                ending_balance=ending_balance,
                                total_trades=total_trades,
                                profitable_trades=winning_trades,
                                losing_trades=losing_trades,
                                duration=duration,
                                period=period,
                                profit_factor=profit_factor,
                                max_drawdown=max_drawdown,
                                new_strategy_version=new_strategy_version,
                                execution_time_seconds=execution_time_seconds
                            )
                        except Exception as e:
                            logger.error(f"❌ خطأ في إرسال رسالة نتائج الاختبار الخلفي الدوري: {e}")
                    
                    logger.info("✅ تم إجراء الاختبارات الخلفية الدورية بنجاح")
                    return backtest_results.get('trades', [])
                else:
                    logger.error("❌ فشل في إجراء الاختبار الخلفي الاستراتيجي")
                    return None
            else:
                logger.error("❌ strategy_backtester غير مهيأ أو لا توجد بيانات")
                return None
        except Exception as e:
            logger.error(f"❌ خطأ في الاختبارات الخلفية الدورية: {str(e)}")
            return None
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت الاختبارات الخلفية الدورية: {end_time - start_time:.2f} ثانية")

    def train_models_from_backtest_trades(self, trades_list):
        """تدريب النماذج بناءً على بيانات الصفقات من الاختبار الخلفي الأخير"""
        logger.info("🤖 جاري التدريب الدوري للنماذج بناءً على بيانات الصفقات الأخيرة...")
        start_time = time.time()
        try:
            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب النماذج")
                return False
            
            # الحصول على البيانات التاريخية الأصلية
            historical_df = self.strategy_backtester.historical_data if self.strategy_backtester else None
            if historical_df is None or historical_df.empty:
                logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                return False
            
            success_count = 0
            total_models = 0
            
            # 1. PPO Model
            if self.ppo_model and hasattr(self.ppo_model, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    ppo_success = self.ppo_model.train_from_backtest_trades(trades_list, historical_df)
                    if ppo_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نموذج PPO بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نموذج PPO")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نموذج PPO من الصفقات: {e}")
            
            # 2. DRL Custom Model
            if self.drl_system and hasattr(self.drl_system, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    drl_success = self.drl_system.train_from_backtest_trades(trades_list, historical_df)
                    if drl_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نموذج DRL المخصص بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نموذج DRL المخصص")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نموذج DRL المخصص من الصفقات: {e}")
            
            # 3. LSTM Transformer
            if self.lstm_transformer_system and hasattr(self.lstm_transformer_system, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    lstm_success = self.lstm_transformer_system.train_from_backtest_trades(trades_list, historical_df)
                    if lstm_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نموذج LSTM Transformer بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نموذج LSTM Transformer")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نموذج LSTM Transformer من الصفقات: {e}")
            
            # 4. TFT Model
            if self.tft_system and hasattr(self.tft_system, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    tft_success = self.tft_system.train_from_backtest_trades(trades_list, historical_df)
                    if tft_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نموذج TFT بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نموذج TFT")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نموذج TFT من الصفقات: {e}")
            
            # 5. Neural ODE
            if self.neural_ode_system and hasattr(self.neural_ode_system, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    ode_success = self.neural_ode_system.train_from_backtest_trades(trades_list, historical_df)
                    if ode_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نموذج Neural ODE بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نموذج Neural ODE")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نموذج Neural ODE من الصفقات: {e}")
            
            # 6. XGBoost Classifier
            if self.xgboost_classifier and hasattr(self.xgboost_classifier, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    xgb_success = self.xgboost_classifier.train_from_backtest_trades(trades_list, historical_df)
                    if xgb_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نموذج XGBoost بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نموذج XGBoost")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نموذج XGBoost من الصفقات: {e}")
            
            # 7. GNN Model
            if self.gnn_system and hasattr(self.gnn_system, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    gnn_success = self.gnn_system.train_from_backtest_trades(trades_list, historical_df)
                    if gnn_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نموذج GNN بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نموذج GNN")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نموذج GNN من الصفقات: {e}")
            
            # 8. GAN System
            if self.gan_system and hasattr(self.gan_system, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    gan_success = self.gan_system.train_from_backtest_trades(trades_list, historical_df)
                    if gan_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نموذج GAN بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نموذج GAN")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نموذج GAN من الصفقات: {e}")
            
            # 9. Online Learning System
            if self.online_learning_system and hasattr(self.online_learning_system, 'train_from_backtest_trades'):
                total_models += 1
                try:
                    online_success = self.online_learning_system.train_from_backtest_trades(trades_list, historical_df)
                    if online_success:
                        success_count += 1
                        logger.info("✅ تم تحديث نظام التعلم المتواصل بنجاح من بيانات الصفقات")
                    else:
                        logger.error("❌ فشل في تحديث نظام التعلم المتواصل")
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث نظام التعلم المتواصل من الصفقات: {e}")
            
            # التقييم النهائي
            if total_models > 0:
                success_rate = success_count / total_models
                logger.info(f"📊 معدل نجاح التحديث الدوري: {success_rate:.2%} ({success_count}/{total_models})")
                if success_rate == 1.0:
                    logger.info("✅ ✅ ✅ جميع النماذج تم تحديثها بنجاح! ✅ ✅ ✅")
                elif success_rate >= 0.5:
                    logger.info("✅ معظم النماذج تم تحديثها بنجاح")
                else:
                    logger.warning("⚠️ عدد قليل من النماذج تم تحديثها بنجاح")
            else:
                logger.warning("⚠️ لم يتم العثور على نماذج قابلة للتدريب الدوري")
            
            return success_count > 0
        except Exception as e:
            logger.error(f"❌ خطأ في التدريب الدوري للنماذج: {str(e)}")
            return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت التدريب الدوري للنماذج: {end_time - start_time:.2f} ثانية")

    def update_strategy_from_analysis(self, trades_list):
        """تحديث الاستراتيجية بناءً على تحليل الصفقات الحقيقية"""
        logger.info("🔄 جاري تحديث الاستراتيجية بناءً على تحليل الصفقات الحقيقية...")
        try:
            if not trades_list or len(trades_list) == 0:
                logger.warning("⚠️ لا توجد صفقات لتحليلها وتحديث الاستراتيجية")
                return False
            
            # تحليل الأداء للحصول على القواعد الجديدة
            if self.performance_analyzer:
                performance_analysis = self.performance_analyzer.generate_performance_report(trades_list)
                if performance_analysis:
                    # إنشاء استراتيجية محدثة
                    strategy_updated = self.strategy_manager.create_strategy_from_performance_analysis(
                        performance_analysis,
                        "updated_pattern_strategy"
                    )
                    if strategy_updated:
                        self.strategy_manager.activate_strategy("updated_pattern_strategy")
                        self.strategy_manager.save_strategies()
                        logger.info("✅ تم تحديث الاستراتيجية بنجاح من تحليل الصفقات الحقيقية")
                        
                        # إرسال إشعار عبر التليجرام
                        if self.telegram_bot:
                            try:
                                self.telegram_bot.send_strategy_update(
                                    version="updated_pattern_strategy",
                                    performance_summary=f"تحديث تلقائي من {len(trades_list)} صفقة حقيقية"
                                )
                            except Exception as e:
                                logger.error(f"❌ خطأ في إرسال إشعار تحديث الاستراتيجية: {e}")
                        
                        return True
                    else:
                        logger.error("❌ فشل في تحديث الاستراتيجية من التحليل")
                        return False
                else:
                    logger.error("❌ فشل في تحليل الأداء من الصفقات الحقيقية")
                    return False
            else:
                logger.error("❌ performance_analyzer غير مهيأ")
                return False
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث الاستراتيجية: {str(e)}")
            return False

    def run_periodic_cycle(self):
        """تشغيل دورة العمل الدورية"""
        logger.info(f"🔄 بدء دورة العمل الدورية كل {BACKTEST_INTERVAL_HOURS} ساعة...")
        try:
            while not SHUTDOWN_EVENT.is_set():
                logger.info("🕐 بدء دورة عمل دورية جديدة...")
                
                # إجراء الاختبار الخلفي الدوري
                trades_list = self.run_periodic_backtesting()
                
                if trades_list is not None and len(trades_list) > 0:
                    # تدريب النماذج على الصفقات الحقيقية
                    train_success = self.train_models_from_backtest_trades(trades_list)
                    
                    if train_success:
                        # تحديث الاستراتيجية
                        update_success = self.update_strategy_from_analysis(trades_list)
                        if update_success:
                            logger.info("✅ تم إجراء الاختبار الخلفي والتدريب وتحديث الاستراتيجية بنجاح")
                        else:
                            logger.warning("⚠️ تم إجراء الاختبار الخلفي والتدريب، لكن فشل تحديث الاستراتيجية")
                    else:
                        logger.warning("⚠️ تم إجراء الاختبار الخلفي، لكن فشل تدريب النماذج")
                    
                    # إرسال تقرير دوري
                    if self.telegram_bot:
                        try:
                            self.telegram_bot.queue_message("📊 *تقرير دوري: تم إجراء الاختبار الخلفي والتدريب وتحديث الاستراتيجية*")
                        except Exception as e:
                            logger.error(f"❌ خطأ في إرسال التقرير الدوري: {e}")
                
                # انتظار حتى الدورة التالية أو حتى تلقي إشارة الإيقاف
                logger.info(f"⏳ انتظار {BACKTEST_INTERVAL_HOURS} ساعة حتى الدورة التالية...")
                SHUTDOWN_EVENT.wait(timeout=BACKTEST_INTERVAL_HOURS * 3600)  # BACKTEST_INTERVAL_HOURS ساعة
                
        except KeyboardInterrupt:
            logger.info("⏹️ تم إيقاف الدورة الدورية بواسطة المستخدم")
        except Exception as e:
            logger.error(f"❌ خطأ في الدورة الدورية: {str(e)}")

def signal_handler(signum, frame):
    """معالج إشارات الإيقاف"""
    logger.info(f"🛑 تم استقبال إشارة الإيقاف: {signum}")
    SHUTDOWN_EVENT.set()

# إنشاء حدث إيقاف عالمي
SHUTDOWN_EVENT = threading.Event()

def main():
    """الدالة الرئيسية"""
    # تسجيل معالجات إشارات الإيقاف
    signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler) # Termination signal
    
    # تحليل الوسائط
    parser = argparse.ArgumentParser(description='نظام التداول الذكي المتقدم')
    parser.add_argument('--all', action='store_true', help='تشغيل جميع العمليات')
    parser.add_argument('--setup', action='store_true', help='إعداد المشروع فقط')
    parser.add_argument('--fetch', action='store_true', help='جلب البيانات فقط')
    parser.add_argument('--backtest', action='store_true', help='الاختبار الخلفي فقط')
    parser.add_argument('--process', action='store_true', help='معالجة البيانات فقط')
    parser.add_argument('--train', action='store_true', help='تدريب النماذج فقط')
    parser.add_argument('--trade', action='store_true', help='التداول فقط')
    args = parser.parse_args()
    
    # If no arguments are provided, run all by default
    if not any(vars(args).values()):
        args.all = True
    
    # إنشاء كائن النظام
    system = TradingAISystem()
    
    try:
        # إعداد النظام (الاتصال بـ MT5 و Telegram)
        success = system.setup_project()
        if not success:
            logger.error("❌ فشل في إعداد النظام")
            sys.exit(1)
        
        data = None
        if args.all or args.fetch:
            data = system.fetch_data()
            if data is None:
                logger.error("❌ فشل في جلب البيانات")
                sys.exit(1)
        
        if args.all or args.process:
            if data is not None:
                processed_data = system.process_data(data)
            else:
                logger.warning("⚠️ لم يتم جلب/معالجة البيانات للتنفيذ")
        
        if args.all or args.backtest:
            if data is not None:
                backtest_success = system.run_initial_backtesting(data)
                if not backtest_success:
                    logger.error("❌ فشل في الاختبار الخلفي العشوائي")
                    sys.exit(1)
            else:
                logger.warning("⚠️ لا توجد بيانات لإجراء الاختبار الخلفي")
        
        if args.all or args.train:
            train_success = system.train_all_models()
            if not train_success:
                logger.error("❌ فشل في تدريب النماذج")
                sys.exit(1)
        
        if args.all or args.trade:
            # بدء التداول الحي في خيط منفصل
            import threading
            trading_thread = threading.Thread(target=system.run_live_trading, daemon=True)
            trading_thread.start()
            logger.info("🎮 تم بدء التداول الحي في خيط منفصل")
            
            # بدء الدورة الدورية في خيط منفصل
            cycle_thread = threading.Thread(target=system.run_periodic_cycle, daemon=True)
            cycle_thread.start()
            logger.info("🔄 تم بدء الدورة الدورية في خيط منفصل")
            
            # الانتظار إلى الأبد أو حتى مقاطعة المستخدم
            try:
                while not SHUTDOWN_EVENT.is_set():
                    time.sleep(1)
            except KeyboardInterrupt:
                logger.info("⏹️ تم إيقاف التشغيل بواسطة المستخدم")
                SHUTDOWN_EVENT.set()
                sys.exit(0)
        
        if args.all:
            logger.info("🎉 جميع العمليات المطلوبة اكتملت بنجاح")
        else:
            logger.info("✅ العمليات المحددة اكتملت بنجاح")
            
    except KeyboardInterrupt:
        logger.info("⏹️ تم إيقاف التشغيل بواسطة المستخدم")
        SHUTDOWN_EVENT.set()
        sys.exit(0)
    except Exception as e:
        logger.error(f"❌ خطأ غير متوقع في الدالة الرئيسية: {str(e)}")
        SHUTDOWN_EVENT.set()
        sys.exit(1)

if __name__ == "__main__":
    main()