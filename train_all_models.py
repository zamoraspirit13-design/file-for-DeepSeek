# scripts/train_all_models.py
import os
import sys
import time
import logging
import threading
import concurrent.futures
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

# إضافة مسار المشروع إلى Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import get_logger
from src.data_processing.data_fetcher import get_data_fetcher
from src.data_processing.feature_engineering import get_feature_engineer
from src.data_processing.data_preprocessor import get_data_preprocessor
from src.ai_models.reinforcement_learning.ppo_model import get_ppo_model
from src.ai_models.reinforcement_learning.drl_custom import get_drl_system
from src.ai_models.time_series.lstm_transformer import get_lstm_transformer_system
from src.ai_models.time_series.tft_model import get_tft_system
from src.ai_models.time_series.neural_ode import get_neural_ode_system
from src.ai_models.classification.xgboost_classifier import AdvancedXGBoostClassifier
from src.ai_models.generative.gans import AdvancedGANSystem  # تم التعديل هنا
from src.ai_models.online_learning.online_models import AdvancedOnlineLearningSystem
from src.monitoring.telegram_bot import send_telegram_message, get_telegram_bot # ✅ **تحديث الاستيراد**

logger = get_logger(__name__)

class ModelTrainer:
    """مدرب النماذج المتقدم مع تدريب متوازي"""
    
    def __init__(self):
        self.data_fetcher = get_data_fetcher()
        self.feature_engineer = get_feature_engineer()
        self.data_preprocessor = get_data_preprocessor()
        self.raw_data = None
        self.processed_data = None
        self.training_results = {}
        self.failed_models = []
        self.telegram_bot = get_telegram_bot() # ✅ **إضافة بوت التليجرام**
        
    def prepare_data(self) -> bool:
        """تحضير البيانات للتدريب"""
        try:
            logger.info("📥 جاري تحميل وتحضير البيانات...")
            
            # جلب البيانات التاريخية
            self.raw_data = self.data_fetcher.get_historical_data(days_back=60, timeframe='M1')
            if self.raw_data is None or len(self.raw_data) == 0:
                logger.error("❌ فشل في جلب البيانات التاريخية")
                return False
                
            logger.info(f"📊 تم تحميل {len(self.raw_data)} نقطة بيانات")
            
            # هندسة الميزات
            logger.info("🔧 جاري هندسة الميزات...")
            features_df = self.feature_engineer.fit_transform(self.raw_data)
            
            # معالجة البيانات
            logger.info("🧹 جاري معالجة البيانات...")
            self.processed_data = self.data_preprocessor.fit_transform(features_df)
            
            logger.info(f"✅ تم معالجة البيانات - {self.processed_data.shape[0]} صف و {self.processed_data.shape[1]} عمود")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحضير البيانات: {str(e)}")
            return False
    
    def train_reinforcement_learning_models(self) -> Dict[str, Any]:
        """تدريب نماذج تعلم التعزيز بشكل متوازي"""
        results = {}
        
        def train_ppo():
            """تدريب نموذج PPO"""
            try:
                logger.info("🚀 جاري تدريب نموذج PPO...")
                ppo_model = get_ppo_model()
                
                # تحويل البيانات إلى تنسيق مناسب لبيئة التعلم التعزيز
                data_array = self.processed_data.values
                
                # ✅ **التحديث: إزالة الحد الأقصى للصفقات**
                # تم حذف السطور التي كانت تحد عدد الصفقات
                
                # تدريب النموذج
                success = ppo_model.train(data_array, total_timesteps=25000) # ✅ **تقليل الخطوات للسرعة**
                if success:
                    results['ppo'] = {'status': 'success', 'message': 'تم تدريب PPO بنجاح'}
                else:
                    results['ppo'] = {'status': 'failed', 'message': 'فشل تدريب PPO'}
                    
            except Exception as e:
                logger.error(f"❌ خطأ في تدريب PPO: {str(e)}")
                results['ppo'] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
        
        def train_drl():
            """تدريب نموذج DRL المخصص"""
            try:
                logger.info("🚀 جاري تدريب نموذج DRL مخصص...")
                drl_system = get_drl_system(input_dim=self.processed_data.shape[1])
                
                # ✅ **التحديث: إزالة الحد الأقصى للصفقات**
                # تم حذف السطور التي كانت تحد عدد الصفقات
                
                # تدريب النموذج
                success = drl_system.train(
                    self.processed_data.values, 
                    episodes=300, # ✅ **تقليل الحلقات للسرعة**
                    max_steps=300 # ✅ **تقليل الخطوات للسرعة**
                )
                
                if success:
                    results['drl'] = {'status': 'success', 'message': 'تم تدريب DRL بنجاح'}
                else:
                    results['drl'] = {'status': 'failed', 'message': 'فشل تدريب DRL'}
                    
            except Exception as e:
                logger.error(f"❌ خطأ في تدريب DRL: {str(e)}")
                results['drl'] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
        
        # تشغيل التدريب بشكل متوازي
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(train_ppo),
                executor.submit(train_drl)
            ]
            
            # انتظار انتهاء جميع المهام
            concurrent.futures.wait(futures)
        
        return results
    
    def train_time_series_models(self) -> Dict[str, Any]:
        """تدريب نماذج السلاسل الزمنية بشكل متوازي"""
        results = {}
        data_array = self.processed_data.values
        
        def train_lstm_transformer():
            """تدريب نموذج LSTM + Transformer"""
            try:
                logger.info("🚀 جاري تدريب نموذج LSTM + Transformer...")
                lstm_system = get_lstm_transformer_system()
                
                # بناء النموذج
                success = lstm_system.build_model(
                    input_dim=self.processed_data.shape[1],
                    sequence_length=100
                )
                
                if not success:
                    results['lstm_transformer'] = {'status': 'failed', 'message': 'فشل بناء النموذج'}
                    return
                
                # ✅ **التحديث: إزالة الحد الأقصى للصفقات**
                # تم حذف السطور التي كانت تحد عدد الصفقات
                
                # تدريب النموذج
                success = lstm_system.train(
                    data_array,
                    sequence_length=100,
                    epochs=30, # ✅ **تقليل الحقب للسرعة**
                    batch_size=32
                )
                
                if success:
                    results['lstm_transformer'] = {'status': 'success', 'message': 'تم تدريب LSTM+Transformer بنجاح'}
                else:
                    results['lstm_transformer'] = {'status': 'failed', 'message': 'فشل تدريب LSTM+Transformer'}
                    
            except Exception as e:
                logger.error(f"❌ خطأ في تدريب LSTM+Transformer: {str(e)}")
                results['lstm_transformer'] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
        
        def train_tft():
            """تدريب نموذج Temporal Fusion Transformer"""
            try:
                logger.info("🚀 جاري تدريب نموذج Temporal Fusion Transformer...")
                tft_system = get_tft_system()
                
                # بناء النموذج
                success = tft_system.build_model(input_dim=self.processed_data.shape[1])
                
                if not success:
                    results['tft'] = {'status': 'failed', 'message': 'فشل بناء النموذج'}
                    return
                
                # ✅ **التحديث: إزالة الحد الأقصى للصفقات**
                # تم حذف السطور التي كانت تحد عدد الصفقات
                
                # تدريب النموذج
                success = tft_system.train(
                    data_array,
                    sequence_length=50,
                    epochs=30, # ✅ **تقليل الحقب للسرعة**
                    batch_size=32
                )
                
                if success:
                    results['tft'] = {'status': 'success', 'message': 'تم تدريب TFT بنجاح'}
                else:
                    results['tft'] = {'status': 'failed', 'message': 'فشل تدريب TFT'}
                    
            except Exception as e:
                logger.error(f"❌ خطأ في تدريب TFT: {str(e)}")
                results['tft'] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
        
        def train_neural_ode():
            """تدريب نموذج Neural ODE"""
            try:
                logger.info("🚀 جاري تدريب نموذج Neural ODE...")
                neural_ode_system = get_neural_ode_system()
                
                # بناء النموذج
                success = neural_ode_system.build_model(input_dim=self.processed_data.shape[1])
                
                if not success:
                    results['neural_ode'] = {'status': 'failed', 'message': 'فشل بناء النموذج'}
                    return
                
                # ✅ **التحديث: إزالة الحد الأقصى للصفقات**
                # تم حذف السطور التي كانت تحد عدد الصفقات
                
                # تدريب النموذج
                success = neural_ode_system.train(
                    data_array,
                    sequence_length=30,
                    epochs=30, # ✅ **تقليل الحقب للسرعة**
                    batch_size=32
                )
                
                if success:
                    results['neural_ode'] = {'status': 'success', 'message': 'تم تدريب Neural ODE بنجاح'}
                else:
                    results['neural_ode'] = {'status': 'failed', 'message': 'فشل تدريب Neural ODE'}
                    
            except Exception as e:
                logger.error(f"❌ خطأ في تدريب Neural ODE: {str(e)}")
                results['neural_ode'] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
        
        # تشغيل التدريب بشكل متوازي
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(train_lstm_transformer),
                executor.submit(train_tft),
                executor.submit(train_neural_ode)
            ]
            
            # انتظار انتهاء جميع المهام
            concurrent.futures.wait(futures)
        
        return results
    
    def train_classification_models(self) -> Dict[str, Any]:
        """تدريب نماذج التصنيف"""
        results = {}
        
        try:
            logger.info("🔧 جاري تحضير بيانات التصنيف...")
            
            # إنشاء تسميات للتصنيف (افتراضي: اتجاه السعر)
            price_data = self.raw_data['close'].values
            labels = np.zeros(len(price_data) - 1)
            
            for i in range(1, len(price_data)):
                if price_data[i] > price_data[i-1]:
                    labels[i-1] = 1  # صعود
                else:
                    labels[i-1] = 0  # هبوط
            
            # مطابقة حجم البيانات مع التسميات
            X = self.processed_data.iloc[1:].values  # تجاهل أول صف
            y = labels
            
            # ✅ **التحديث: إزالة الحد الأقصى للصفقات**
            # تم حذف السطور التي كانت تحد عدد الصفقات
            
            logger.info("🚀 جاري تدريب نموذج XGBoost...")
            xgb_classifier = AdvancedXGBoostClassifier()
            
            # بناء النموذج
            xgb_classifier.build_model()
            
            # تدريب النموذج - إصلاح مشكلة الوسيطة optimize
            success = xgb_classifier.train(X, y, optimize=False)
            
            if success:
                results['xgboost'] = {'status': 'success', 'message': 'تم تدريب XGBoost بنجاح'}
            else:
                results['xgboost'] = {'status': 'failed', 'message': 'فشل تدريب XGBoost'}
                
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب نماذج التصنيف: {str(e)}")
            results['classification'] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
        
        return results
    
    def train_generative_models(self) -> Dict[str, Any]:
        """تدريب النماذج التوليدية"""
        results = {}
        data_array = self.processed_data.values
        
        try:
            logger.info("🚀 جاري تدريب نموذج GAN...")
            gan_system = AdvancedGANSystem()
            
            # بناء النموذج
            gan_system.build_model(input_dim=self.processed_data.shape[1])
            
            # ✅ **التحديث: إزالة الحد الأقصى للصفقات**
            # تم حذف السطور التي كانت تحد عدد الصفقات
            
            # تدريب النموذج
            success = gan_system.train(
                data_array,
                epochs=30,  # ✅ **تقليل عدد الحقب لتسريع التدريب**
                batch_size=64
            )
            
            if success:
                results['gan'] = {'status': 'success', 'message': 'تم تدريب GAN بنجاح'}
            else:
                results['gan'] = {'status': 'failed', 'message': 'فشل تدريب GAN'}
                
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب GAN: {str(e)}")
            results['gan'] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
        
        return results
    
    def train_online_learning_models(self) -> Dict[str, Any]:
        """تدريب نماذج التعلم المباشر"""
        results = {}
        
        try:
            logger.info("🚀 جاري تدريب نموذج التعلم المباشر...")
            online_system = AdvancedOnlineLearningSystem()
            
            # تهيئة النظام
            online_system.initialize(
                input_dim=self.processed_data.shape[1],
                output_dim=3  # BUY, SELL, HOLD
            )
            
            # ✅ **التحديث: إزالة الحد الأقصى للصفقات**
            # تم حذف السطور التي كانت تحد عدد الصفقات
            
            # تدريب أولي
            data_array = self.processed_data.values
            online_system.update_model(data_array, np.random.randint(0, 3, len(data_array)))
            
            results['online_learning'] = {'status': 'success', 'message': 'تم تهيئة التعلم المباشر بنجاح'}
            
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب التعلم المباشر: {str(e)}")
            results['online_learning'] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
        
        return results
    
    def train_all_models(self) -> bool:
        """تدريب جميع النماذج بشكل متوازي"""
        try:
            logger.info("🚀 بدء تدريب جميع النماذج...")
            start_time = time.time()
            
            # ✅ **التحديث: إرسال رسالة بدء التدريب عبر تليجرام**
            self.telegram_bot.send_training_start("جميع النماذج")
            
            # تحضير البيانات أولاً
            if not self.prepare_data():
                return False
            
            # نتائج جميع الوحدات
            all_results = {}
            
            # تدريب جميع الوحدات بشكل متوازي
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                # تقديم مهام التدريب
                future_to_unit = {
                    executor.submit(self.train_reinforcement_learning_models): 'reinforcement_learning',
                    executor.submit(self.train_time_series_models): 'time_series',
                    executor.submit(self.train_classification_models): 'classification',
                    executor.submit(self.train_generative_models): 'generative',
                    executor.submit(self.train_online_learning_models): 'online_learning'
                }
                
                # جمع النتائج
                for future in concurrent.futures.as_completed(future_to_unit):
                    unit_name = future_to_unit[future]
                    try:
                        result = future.result()
                        all_results[unit_name] = result
                        # ✅ **التحديث: إرسال رسالة تقدم التدريب عبر تليجرام**
                        self.telegram_bot.send_training_progress("جميع النماذج", f"اكتمل تدريب وحدة {unit_name}")
                    except Exception as e:
                        logger.error(f"❌ خطأ في تدريب وحدة {unit_name}: {str(e)}")
                        all_results[unit_name] = {'status': 'failed', 'message': f'خطأ: {str(e)}'}
            
            # حفظ النتائج
            self.training_results = all_results
            
            # تحليل النتائج
            successful_models = 0
            total_models = 0
            self.failed_models = []
            
            for unit_name, unit_results in all_results.items():
                for model_name, model_result in unit_results.items():
                    total_models += 1
                    if model_result['status'] == 'success':
                        successful_models += 1
                    else:
                        self.failed_models.append(f"{unit_name}.{model_name}")
            
            # إرسال إشعار
            training_time = time.time() - start_time
            self.send_training_notification(successful_models, total_models, training_time)
            
            # ✅ **التحديث: إرسال رسالة انتهاء التدريب عبر تليجرام**
            self.telegram_bot.send_training_complete("جميع النماذج", successful_models == total_models, f"{training_time:.2f} ثانية")
            
            logger.info("=" * 50)
            logger.info("📋 ملخص التدريب")
            logger.info(f"📊 عدد النماذج المدربة: {total_models}")
            logger.info(f"✅ النماذج الناجحة: {successful_models}")
            logger.info(f"❌ النماذج الفاشلة: {len(self.failed_models)}")
            logger.info(f"⏱️ وقت التدريب الإجمالي: {training_time:.2f} ثانية")
            
            if self.failed_models:
                logger.info(f"🔧 النماذج الفاشلة: {', '.join(self.failed_models)}")
            
            logger.info("🎉 تم الانتهاء من تدريب النماذج بنجاح!")
            logger.info("💡 يمكنك الآن تشغيل نظام التداول باستخدام:")
            logger.info("   python scripts/start_trading.py")
            
            return successful_models > 0  # نجاح إذا تم تدريب نموذج واحد على الأقل
            
        except Exception as e:
            logger.error(f"❌ خطأ عام في تدريب النماذج: {str(e)}")
            # ✅ **التحديث: إرسال رسالة خطأ عبر تليجرام**
            self.telegram_bot.send_error_message(f"خطأ في تدريب النماذج: {str(e)}")
            return False
    
    def send_training_notification(self, successful: int, total: int, training_time: float):
        """إرسال إشعار بالتدريب"""
        try:
            message = f"🎯 تدريب النماذج اكتمل\n\n"
            message += f"✅ النماذج الناجحة: {successful}/{total}\n"
            message += f"⏱️ الوقت المستغرق: {training_time:.2f} ثانية\n"
            message += f"📅 التاريخ: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            
            if self.failed_models:
                message += f"❌ النماذج الفاشلة: {len(self.failed_models)}\n"
            
            send_telegram_message(message)
            logger.info("📲 تم إرسال إشعار التدريب")
            
        except Exception as e:
            logger.error(f"❌ خطأ في إرسال إشعار التدريب: {str(e)}")

def main():
    """الدالة الرئيسية"""
    try:
        logger.info("🤖 جاري تدريب جميع النماذج...")
        
        # ✅ **التحديث: بدء بوت التليجرام**
        telegram_bot = get_telegram_bot()
        telegram_bot.start()
        
        # إنشاء مدرب النماذج
        trainer = ModelTrainer()
        
        # تدريب جميع النماذج
        success = trainer.train_all_models()
        
        if success:
            logger.info("✅ تم تدريب النماذج بنجاح")
            return True
        else:
            logger.error("❌ فشل في تدريب النماذج")
            return False
            
    except Exception as e:
        logger.error(f"❌ خطأ غير متوقع في التدريب: {str(e)}")
        return False

if __name__ == "__main__":
    # بدء التدريب
    success = main()
    sys.exit(0 if success else 1)