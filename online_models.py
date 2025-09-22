# src/ai_models/online_learning/online_models.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
from datetime import datetime
from typing import Dict, Any, List
from sklearn.preprocessing import StandardScaler
from src.utils.logger import get_logger

logger = get_logger(__name__)

# إعدادات المسارات والتكوينات
MODEL_SAVE_PATH = "data/trained_models"
ONLINE_LEARNING_CONFIG = {
    'learning_rate': 0.001,
    'batch_size': 32,
    'hidden_dim': 64,
    'num_layers': 1
}

class OnlineModelTrainer:
    """مدرب النموذج المتواصل"""
    def __init__(self, model, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.get('learning_rate', 0.001))
        self.lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        self.loss_history = []

    def update_model(self, X: np.ndarray, y: np.ndarray) -> float:
        """تحديث النموذج بالمعلومات الجديدة"""
        try:
            # تحويل البيانات إلى تنسورات
            x_tensor = torch.FloatTensor(X)
            y_tensor = torch.FloatTensor(y)
            
            # تصفير التدرجات
            self.optimizer.zero_grad()
            
            # تمرير الأمام
            output = self.model(x_tensor)
            
            # حساب الخسارة
            loss = self.criterion(output, y_tensor)
            
            # انتشار الخلفية
            loss.backward()
            
            # قص التدرجات
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # تحديث الأوزان
            self.optimizer.step()
            
            # تحديث معدل التعلم
            self.lr_scheduler.step(loss.item())
                
            # حفظ الخسارة
            self.loss_history.append(loss.item())
            
            return loss.item()
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث النموذج المتواصل: {str(e)}")
            return float('inf')

    def save_model(self, model_path: str):
        """حفظ النموذج"""
        try:
            torch.save(self.model.state_dict(), model_path)
            logger.info(f"✅ تم حفظ النموذج في: {model_path}")
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ النموذج المتواصل: {str(e)}")

    def load_model(self, model_path: str) -> bool:
        """تحميل النموذج"""
        try:
            if os.path.exists(model_path):
                self.model.load_state_dict(torch.load(model_path))
                logger.info(f"✅ تم تحميل النموذج من: {model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف النموذج غير موجود: {model_path}")
                return False
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل النموذج المتواصل: {str(e)}")
            return False

class OnlineLinearModel(nn.Module):
    """نموذج خطي للتعلم المتواصل"""
    def __init__(self, input_dim: int, output_dim: int):
        super(OnlineLinearModel, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        return self.linear(x)

class OnlineLSTMModel(nn.Module):
    """نموذج LSTM للتعلم المتواصل - ✅ مُصحح"""
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 1):
        super(OnlineLSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # ✅ إضافة السطر المفقود الذي كان يسبب الخطأ
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # تمرير البيانات عبر الطبقة المدخلة أولاً
        x = self.input_layer(x)
        
        # إذا كانت البيانات ثنائية الأبعاد، نحتاج لتحويلها إلى ثلاثية الأبعاد لـ LSTM
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [batch_size, 1, hidden_dim]
            
        # تمرير البيانات عبر LSTM
        lstm_out, _ = self.lstm(x)
        
        # تطبيق dropout
        lstm_out = self.dropout(lstm_out)
        
        # تمرير البيانات عبر الطبقة النهائية
        output = self.output_layer(lstm_out[:, -1, :])  # أخذ آخر حالة إخراج
        return output

class EnsembleOnlineModel:
    """نموذج التعلم المتواصل المتقدم بالتجسيد"""
    def __init__(self, input_dim: int, config: Dict[str, Any]):
        self.input_dim = input_dim
        self.config = config
        self.models = {}
        self.weights = {}
        self.performance_history = {}
        
        # إنشاء النماذج المتعددة
        self._create_models()

    def _create_models(self):
        """إنشاء النماذج المتعددة"""
        # نموذج خطي
        linear_model = OnlineLinearModel(self.input_dim, output_dim=1)
        self.models['linear'] = linear_model
        
        # نموذج LSTM - ✅ الآن مع تعريف صحيح لـ input_layer
        lstm_model = OnlineLSTMModel(self.input_dim, 
                                   hidden_dim=self.config.get('hidden_dim', 64),
                                   output_dim=1,
                                   num_layers=self.config.get('num_layers', 1))
        self.models['lstm'] = lstm_model
        
        # تهيئة الأوزان
        for model_name in self.models.keys():
            self.weights[model_name] = 1.0 / len(self.models)

    def update_models(self, X: np.ndarray, y: np.ndarray):
        """تحديث جميع النماذج"""
        try:
            # ✅ التأكد من توافق الأبعاد
            # التأكد من أن X هو مصفوفة ثنائية الأبعاد [batch_size, features]
            if X.ndim == 1:
                X = X.reshape(1, -1)
            elif X.ndim > 2:
                X = X.reshape(X.shape[0], -1)
                
            # التأكد من أن y هو مصفوفة ثنائية الأبعاد [batch_size, output_dim]
            if y.ndim == 1:
                y = y.reshape(-1, 1)
            elif y.ndim > 2:
                y = y.reshape(y.shape[0], -1)

            model_losses = {}
            
            # تحديث كل نموذج
            for model_name, model in self.models.items():
                try:
                    if model_name in ['linear', 'lstm']:
                        # نماذج PyTorch
                        trainer = OnlineModelTrainer(model, self.config)
                        loss = trainer.update_model(X, y)
                        model_losses[model_name] = loss
                    else:
                        # نماذج scikit-learn (إن وجدت)
                        pass
                except Exception as e:
                    logger.error(f"❌ خطأ في تحديث النموذج {model_name}: {str(e)}")
                    model_losses[model_name] = float('inf')
            
            # تحديث الأوزان بناءً على الأداء
            total_loss = sum(model_losses.values())
            if total_loss > 0:
                for model_name, loss in model_losses.items():
                    # الأوزان العكسية للخسارة (أداء أفضل = وزن أعلى)
                    self.weights[model_name] = 1.0 / (loss + 1e-8)
            else:
                # إذا كانت جميع الخسائر صفر، نعطي أوزاناً متساوية
                for model_name in self.weights.keys():
                    self.weights[model_name] = 1.0 / len(self.weights)
            
            # حفظ تاريخ الأداء
            self.performance_history[datetime.now().isoformat()] = self.weights.copy()
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث أوزان النماذج: {str(e)}")

class AdvancedOnlineLearningSystem:
    """نظام التعلم المتواصل المتقدم"""
    def __init__(self, input_dim: int, model_name: str = "advanced_online_learning"):
        self.input_dim = input_dim
        self.model_name = model_name
        self.ensemble_model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_history = []
        self.performance_metrics = {}
        
        # إنشاء مجلد الحفظ
        save_dir = os.path.join(MODEL_SAVE_PATH, "online_learning")
        os.makedirs(save_dir, exist_ok=True)
        
        # تهيئة النموذج
        self.initialize_model()

    def initialize_model(self):
        """تهيئة النموذج"""
        try:
            self.ensemble_model = EnsembleOnlineModel(self.input_dim, ONLINE_LEARNING_CONFIG)
            logger.info("✅ تم تهيئة نظام التعلم المتواصل المتقدم")
        except Exception as e:
            logger.error(f"❌ خطأ في تهيئة نظام التعلم المتواصل: {str(e)}")

    def update_system(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """تحديث النظام بالمعلومات الجديدة"""
        try:
            # تطبيع البيانات
            if not self.is_trained:
                X_scaled = self.scaler.fit_transform(X)
                self.is_trained = True
            else:
                X_scaled = self.scaler.transform(X)
            
            # تحديث النماذج
            if self.ensemble_model:
                self.ensemble_model.update_models(X_scaled, y)
                
            # تسجيل التحديث
            update_info = {
                'timestamp': datetime.now().isoformat(),
                'samples_count': len(X),
                'models_updated': list(self.ensemble_model.models.keys()) if self.ensemble_model else []
            }
            
            self.training_history.append(update_info)
            
            return update_info
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث نظام التعلم المتواصل: {str(e)}")
            return {}

    def predict(self, X: np.ndarray) -> Dict[str, Any]:
        """التنبؤ بالنتائج"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ النظام لم يتم تدريبه بعد")
                return {'signal': 'HOLD', 'confidence': 0.0}
                
            # تطبيع البيانات
            X_scaled = self.scaler.transform(X)
            
            predictions = {}
            
            # الحصول على التنبؤات من كل نموذج
            for model_name, model in self.ensemble_model.models.items():
                try:
                    if model_name in ['linear', 'lstm']:
                        model.eval()
                        with torch.no_grad():
                            x_tensor = torch.FloatTensor(X_scaled)
                            pred = model(x_tensor).numpy()
                            predictions[model_name] = pred
                except Exception as e:
                    logger.error(f"❌ خطأ في التنبؤ من النموذج {model_name}: {str(e)}")
                    predictions[model_name] = np.zeros(len(X))
            
            # دمج التنبؤات بناءً على الأوزان
            final_prediction = np.zeros(len(X))
            total_weight = sum(self.ensemble_model.weights.values())
            
            for model_name, pred in predictions.items():
                weight = self.ensemble_model.weights.get(model_name, 0)
                final_prediction += (weight / total_weight) * pred.flatten()
                
            # تحديد الإشارة بناءً على التنبؤ
            signal = 'BUY' if final_prediction > 0.5 else 'SELL' if final_prediction < -0.5 else 'HOLD'
            confidence = np.abs(final_prediction).mean() # متوسط الثقة
            
            return {
                'signal': signal,
                'confidence': float(confidence),
                'raw_prediction': float(final_prediction.mean()) # التنبؤ الخام
            }
            
        except Exception as e:
            logger.error(f"❌ خطأ في التنبؤ من نظام التعلم المتواصل: {str(e)}")
            return {'signal': 'HOLD', 'confidence': 0.0}

    def save_system(self, system_name: str = "advanced_online_learning_system"):
        """حفظ النظام بالكامل"""
        try:
            save_dir = os.path.join(MODEL_SAVE_PATH, "online_learning")
            os.makedirs(save_dir, exist_ok=True)
            
            # حفظ معلومات النظام
            system_info = {
                'input_dim': self.input_dim,
                'model_name': self.model_name,
                'training_history': self.training_history,
                'performance_metrics': self.performance_metrics,
                'ensemble_weights': self.ensemble_model.weights if self.ensemble_model else {}
            }
            
            info_path = os.path.join(save_dir, f"{system_name}_info.json")
            with open(info_path, 'w') as f:
                json.dump(system_info, f, indent=2)
                
            # حفظ النماذج الفردية
            if self.ensemble_model:
                for model_name, model in self.ensemble_model.models.items():
                    if model_name in ['linear', 'lstm']:
                        model_path = os.path.join(save_dir, f"{system_name}_{model_name}.pth")
                        trainer = OnlineModelTrainer(model, ONLINE_LEARNING_CONFIG)
                        trainer.save_model(model_path)
            
            # حفظ المقياس
            scaler_path = os.path.join(save_dir, f"{system_name}_scaler.pkl")
            import joblib
            joblib.dump(self.scaler, scaler_path)
            
            logger.info(f"✅ تم حفظ نظام التعلم المتواصل: {system_name}")
            
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ نظام التعلم المتواصل: {str(e)}")

    def load_system(self, system_name: str = "advanced_online_learning_system"):
        """تحميل النظام بالكامل"""
        try:
            save_dir = os.path.join(MODEL_SAVE_PATH, "online_learning")
            
            # تحميل معلومات النظام
            info_path = os.path.join(save_dir, f"{system_name}_info.json")
            if os.path.exists(info_path):
                with open(info_path, 'r') as f:
                    system_info = json.load(f)
                    
                self.input_dim = system_info.get('input_dim', self.input_dim)
                self.training_history = system_info.get('training_history', [])
                self.performance_metrics = system_info.get('performance_metrics', {})
                
                # تهيئة النموذج إذا لزم الأمر
                if self.ensemble_model is None:
                    self.initialize_model()
                    
                if self.ensemble_model:
                    # تحميل أوزان التجميع
                    if 'ensemble_weights' in system_info:
                        self.ensemble_model.weights = system_info['ensemble_weights']
                        logger.info("✅ تم تحميل أوزان التجميع")
            
            # تحميل النماذج الفردية
            if self.ensemble_model is not None:
                for model_name, model in self.ensemble_model.models.items():
                    if model_name in ['linear', 'lstm']:
                        model_path = os.path.join(save_dir, f"{system_name}_{model_name}.pth")
                        if os.path.exists(model_path):
                            trainer = OnlineModelTrainer(model, ONLINE_LEARNING_CONFIG)
                            trainer.load_model(model_path)
            
            # تحميل المقياس
            scaler_path = os.path.join(save_dir, f"{system_name}_scaler.pkl")
            if os.path.exists(scaler_path):
                import joblib
                self.scaler = joblib.load(scaler_path)
                self.is_trained = True
                logger.info("✅ تم تحميل المقياس")
                
            logger.info(f"✅ تم تحميل نظام التعلم المتواصل: {system_name}")
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نظام التعلم المتواصل: {str(e)}")

    def get_system_performance(self) -> Dict[str, Any]:
        """الحصول على أداء النظام"""
        try:
            weights = self.ensemble_model.weights if self.ensemble_model else {}
            history = self.training_history
            
            performance_info = {
                'model_weights': weights,
                'recent_updates': len(history),
                'prediction_history_size': len(self.training_history),
                'system_status': 'initialized' if self.is_trained else 'not_initialized'
            }
            
            return performance_info
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على أداء النظام: {str(e)}")
            return {}

    # ✅ **إضافة دالة train_from_backtest_trades**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df) -> bool:
        """
        تدريب نظام التعلم المتواصل على بيانات الصفقات من الاختبار الخلفي.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لنظام التعلم المتواصل على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب نظام التعلم المتواصل")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            # 1. استخراج الميزات (Features) والأهداف (Targets) من الصفقات والبيانات التاريخية
            features_list = []
            labels_list = []

            for trade in trades_list:
                try:
                    entry_time_str = trade.get('entry_time')
                    if not entry_time_str:
                        continue
                    
                    # تحويل entry_time من سلسلة نصية إلى datetime
                    entry_time = datetime.fromisoformat(entry_time_str.replace('Z', '+00:00')) if isinstance(entry_time_str, str) else entry_time_str

                    # العثور على الصف في historical_df المطابق لـ entry_time
                    if entry_time in historical_df.index:
                        row = historical_df.loc[entry_time]
                    else:
                         # البحث عن أقرب وقت
                         try:
                             nearest_index_pos = historical_df.index.get_indexer([entry_time], method='nearest')[0]
                             closest_time = historical_df.index[nearest_index_pos]
                             row = historical_df.loc[closest_time]
                         except Exception:
                             logger.debug(f"⚠️ لم يتم العثور على بيانات لوقت الدخول: {entry_time}")
                             continue

                    # استخراج المؤشرات كميزات (استخدام الأعمدة الرقمية)
                    feature_columns = historical_df.select_dtypes(include=[np.number]).columns
                    features = row[feature_columns].values
                    
                    features_list.append(features)

                    # تحديد النتيجة: 1 للربح، 0 للخسارة
                    profit = trade.get('profit', 0)
                    is_won = trade.get('is_won')
                    if is_won is not None:
                        # استخدام is_won مباشرة إذا كانت موجودة (boolean أو رقم)
                        label = int(is_won) if isinstance(is_won, (bool, int, np.bool_)) else (1 if is_won else 0)
                    else:
                        # اشتقاق النتيجة من profit
                        label = 1 if profit > 0 else 0
                    labels_list.append(label)
                except Exception as e:
                     logger.warning(f"⚠️ خطأ في معالجة صفقة للتدريب: {e}")
                     continue # تجاهل الصفقات المعطوبة

            if not features_list or not labels_list:
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لنظام التعلم المتواصل")
                 return False

            X = np.array(features_list)
            y = np.array(labels_list)

            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب نظام التعلم المتواصل من الصفقات")

            # 2. استدعاء دالة التحديث الأساسية
            update_info = self.update_system(X, y)
            
            if update_info:
                logger.info("✅ تم تحديث نظام التعلم المتواصل بنجاح من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت تحديث نظام التعلم المتواصل: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تحديث نظام التعلم المتواصل")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تحديث نظام التعلم المتواصل: {end_time - start_time:.2f} ثانية")
                return False

        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لنظام التعلم المتواصل: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت train_from_backtest_trades لنظام التعلم المتواصل: {end_time - start_time:.2f} ثانية")

# إنشاء نسخة عامة للاستخدام
online_trading_predictor = AdvancedOnlineLearningSystem(input_dim=300, model_name="main_online_trading_predictor")

def get_online_trading_predictor(input_dim: int = 300) -> AdvancedOnlineLearningSystem:
    """الحصول على نسخة من متنبئ التداول المتواصل"""
    global online_trading_predictor
    if online_trading_predictor.input_dim != input_dim:
        online_trading_predictor = AdvancedOnlineLearningSystem(input_dim, "main_online_trading_predictor")
    return online_trading_predictor