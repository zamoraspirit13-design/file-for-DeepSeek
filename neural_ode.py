# src/ai_models/time_series/neural_ode.py
# -*- coding: utf-8 -*-

"""
نموذج Neural ODE المتقدم
Advanced Neural Ordinary Differential Equation Model
مسؤول عن تدريب واستخدام نموذج Neural ODE متقدم لتحليل السلاسل الزمنية
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchdiffeq import odeint_adjoint as odeint
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
import os
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
import pandas as pd # ✅ **إضافة استيراد pandas**
import time # ✅ **إضافة استيراد time**
warnings.filterwarnings('ignore')

from config.model_config import NEURAL_ODE_CONFIG, MODEL_SAVE_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ODEFunc(nn.Module):
    """دالة المعادلة التفاضلية العادية"""
    
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super(ODEFunc, self).__init__()
        
        # ✅ **تقليل حجم الطبقات المخفية لتقليل وقت التدريب**
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),  # تقليل الحجم
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, input_dim)
        )
        
        # تهيئة الأوزان
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.constant_(m.bias, val=0)
    
    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """التقدم للأمام"""
        return self.net(x)

class NeuralODEModel(nn.Module):
    """نموذج Neural ODE المتقدم"""
    
    def __init__(self, config: Dict[str, Any]):
        super(NeuralODEModel, self).__init__()
        
        self.config = config
        self.input_dim = config['input_dim']
        self.hidden_dim = min(config['hidden_dim'], 128)  # ✅ **تقليل حجم الطبقات**
        self.output_dim = config['output_dim']
        self.tol = config['tol']
        self.device = torch.device(config['device'])
        
        # طبقة تحويل المدخلات
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        
        # دالة ODE
        self.ode_func = ODEFunc(self.hidden_dim, self.hidden_dim, dropout=0.1)
        
        # طبقة الإخراج
        self.output_layer = nn.Linear(self.hidden_dim, self.output_dim)
        
        # تهيئة الأوزان
        self._initialize_weights()
        
    def _initialize_weights(self):
        """تهيئة الأوزان"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, x: torch.Tensor, integration_time: Optional[torch.Tensor] = None) -> torch.Tensor:
        """التقدم للأمام"""
        batch_size, seq_len, input_dim = x.shape
        
        # تحويل المدخلات
        x_projected = self.input_projection(x)  # [batch, seq, hidden]
        
        # استخدام آخر خطوة زمنية كحالة ابتدائية
        initial_state = x_projected[:, -1, :]  # [batch, hidden]
        
        # تحديد أوقات التكامل
        if integration_time is None:
            integration_time = torch.tensor([0, 1], dtype=torch.float32).to(self.device)
        
        # حل ODE
        ode_solution = odeint(
            self.ode_func, 
            initial_state, 
            integration_time,
            method='dopri5',
            rtol=self.tol,
            atol=self.tol
        )
        
        # استخدام الحل النهائي
        final_state = ode_solution[-1]  # [batch, hidden]
        
        # طبقة الإخراج
        output = self.output_layer(final_state)
        
        return output

class NeuralODETrainer:
    """مدرب نموذج Neural ODE"""
    
    def __init__(self, model: NeuralODEModel, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.device = torch.device(config['device'])
        self.model.to(self.device)
        
        # التأكد من وجود 'learning_rate' في التكوين
        learning_rate = config.get('learning_rate') or config.get('lr') or 0.001
        
        # المحسن
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate * 0.1,  # ✅ **تقليل معدل التعلم**
            weight_decay=1e-4  # ✅ **تقليل تقييد الوزن**
        )
        
        # دالة الخسارة
        self.criterion = nn.MSELoss()
        
        # جداول التعلم - إزالة verbose
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5  # ✅ **تقليل الصبر**
        )
        
        # إحصائيات التدريب
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        
        # إنشاء مجلد الحفظ
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
        
    def train_epoch(self, train_loader: DataLoader) -> float:
        """تدريب حقبة واحدة"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # إعادة تعيين التدرجات
            self.optimizer.zero_grad()
            
            # التنبؤ
            output = self.model(data)
            
            # حساب الخسارة
            loss = self.criterion(output, target)
            
            # انتشار الخلفية
            loss.backward()
            
            # قص التدرجات
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # تحديث الأوزان
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # طباعة التقدم
            if batch_idx % 100 == 0:
                logger.debug(f"  دفعة {batch_idx}/{len(train_loader)}, خسارة: {loss.item():.6f}")
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        """التحقق من الصحة"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # التنبؤ
                output = self.model(data)
                
                # حساب الخسارة
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        
        # تحديث جدول التعلم
        self.scheduler.step(avg_loss)
        
        return avg_loss
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 20) -> Dict[str, Any]:
        """التدريب الكامل - مع تقليل وقت التدريب"""
        try:
            logger.info("🚀 بدء تدريب نموذج Neural ODE...")
            
            start_time = datetime.now()
            
            # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
            epochs = min(epochs, 20)  # الحد الأقصى 20 حقبة بدلاً من 100
            
            for epoch in range(epochs):
                # تدريب الحقبة
                train_loss = self.train_epoch(train_loader)
                
                # التحقق من الصحة
                val_loss = self.validate(val_loader)
                
                # طباعة التقدم
                if (epoch + 1) % 5 == 0:  # تقليل تكرار الطباعة
                    logger.info(f"الحقبة {epoch+1}/{epochs} - تدريب: {train_loss:.6f}, تحقق: {val_loss:.6f}")
                
                # حفظ أفضل نموذج
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    # ✅ **تصحيح مسار الحفظ**
                    self.save_model("best_neural_ode")
            
            end_time = datetime.now()
            training_time = end_time - start_time
            
            # حفظ النموذج النهائي
            # ✅ **تصحيح مسار الحفظ**
            self.save_model("final_neural_ode")
            
            training_results = {
                'epochs': epochs,
                'final_train_loss': self.train_losses[-1],
                'final_val_loss': self.val_losses[-1],
                'best_val_loss': self.best_val_loss,
                'training_time': str(training_time),
                'train_losses': self.train_losses,
                'val_losses': self.val_losses
            }
            
            logger.info(f"✅ تم الانتهاء من التدريب في {training_time}")
            logger.info(f"   أفضل خسارة تحقق: {self.best_val_loss:.6f}")
            
            return training_results
            
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب نموذج Neural ODE: {str(e)}")
            return {}
    
    def save_model(self, model_name: str = "neural_ode_model"):
        """حفظ النموذج"""
        try:
            # ✅ **الحل: التأكد من أن model_name لا يحتوي على المسار الكامل**
            if not model_name.endswith('.pth'):
                filename = f"{model_name}.pth"
            else:
                filename = os.path.basename(model_name)
            
            # ✅ **الحل: التأكد من أن المسار النهائي هو داخل MODEL_SAVE_PATH**
            model_path = os.path.join(MODEL_SAVE_PATH, filename)
            
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'config': self.config,
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss
            }, model_path)
            
            logger.info(f"💾 تم حفظ نموذج Neural ODE في: {model_path}")
            
        except Exception as e:
            # ✅ **الحل: طباعة التتبع الكامل للخطأ**
            logger.error(f"❌ خطأ في حفظ نموذج Neural ODE: {str(e)}", exc_info=True)
    
    def load_model(self, model_path: str) -> bool:
        """تحميل النموذج"""
        try:
             # ✅ **الحل: التأكد من أن المسار النهائي هو داخل MODEL_SAVE_PATH**
            final_model_path = os.path.join(MODEL_SAVE_PATH, os.path.basename(model_path))

            if os.path.exists(final_model_path):
                checkpoint = torch.load(final_model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.train_losses = checkpoint.get('train_losses', [])
                self.val_losses = checkpoint.get('val_losses', [])
                self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
                
                logger.info(f"✅ تم تحميل نموذج Neural ODE من: {final_model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف النموذج غير موجود: {final_model_path}")
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج Neural ODE: {str(e)}")
            return False

class AdvancedNeuralODESystem:
    """نظام Neural ODE المتقدم للتنبؤ بالسلاسل الزمنية"""
    
    def __init__(self, model_name: str = "advanced_neural_ode"):
        self.model_name = model_name
        self.model = None
        self.trainer = None
        self.is_trained = False
        self.training_results = {}
        
    def build_model(self, input_dim: int) -> NeuralODEModel:
        """بناء النموذج"""
        try:
            # تحديث التكوين
            config = NEURAL_ODE_CONFIG.copy()
            config['input_dim'] = input_dim
            
            # التأكد من وجود 'learning_rate' في التكوين
            if 'learning_rate' not in config and 'lr' in config:
                config['learning_rate'] = config['lr']
            elif 'learning_rate' not in config:
                config['learning_rate'] = 0.001 # قيمة افتراضية
            
            # ✅ **تقليل تعقيد النموذج لتقليل وقت التدريب**
            config['hidden_dim'] = min(config.get('hidden_dim', 128), 128)
            
            # إنشاء النموذج
            model = NeuralODEModel(config)
            self.model = model
            
            # إنشاء المدرب
            trainer = NeuralODETrainer(model, config)
            self.trainer = trainer
            
            logger.info("✅ تم بناء نموذج Neural ODE بنجاح")
            return model
            
        except Exception as e:
            logger.error(f"❌ خطأ في بناء نموذج Neural ODE: {str(e)}")
            return None
    
    def prepare_data(self, data: np.ndarray, sequence_length: int = 20, target_column: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
        """تحضير البيانات للتدريب"""
        try:
            sequences = []
            targets = []
            
            # ✅ **تقليل طول التسلسل لتقليل وقت التدريب**
            sequence_length = min(sequence_length, 20)
            
            for i in range(sequence_length, len(data)):
                seq = data[i-sequence_length:i]
                target = data[i, target_column]  # عمود الإغلاق كهدف افتراضياً
                sequences.append(seq)
                targets.append(target)
            
            sequences = np.array(sequences, dtype=np.float32)
            targets = np.array(targets, dtype=np.float32)
            
            # تحويل إلى tensors
            X = torch.FloatTensor(sequences)
            y = torch.FloatTensor(targets).unsqueeze(1)  # [batch, 1]
            
            return X, y
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحضير البيانات: {str(e)}")
            return None, None
    
    def create_dataloader(self, X: torch.Tensor, y: torch.Tensor, batch_size: int = 64, shuffle: bool = True) -> DataLoader:
        """إنشاء DataLoader"""
        try:
            # ✅ **زيادة حجم الدُفعات لتقليل وقت التدريب**
            batch_size = min(batch_size, 64)
            
            dataset = TensorDataset(X, y)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=False)
            return dataloader
            
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء DataLoader: {str(e)}")
            return None
    
    def train(self, data: np.ndarray, sequence_length: int = 20, epochs: int = 20, batch_size: int = 64) -> bool:
        """تدريب النموذج"""
        try:
            logger.info("🚀 بدء تدريب نظام Neural ODE المتقدم...")
            
            # ✅ **تقليل معلمات التدريب لتقليل وقت التدريب**
            sequence_length = min(sequence_length, 20)
            epochs = min(epochs, 20)
            batch_size = min(batch_size, 64)
            
            # تحضير البيانات
            X, y = self.prepare_data(data, sequence_length)
            if X is None or y is None:
                return False
            
            # تقسيم البيانات إلى تدريب وتحقق
            split_idx = int(0.8 * len(X))
            if split_idx == 0:
                split_idx = 1
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # إنشاء DataLoaders
            train_loader = self.create_dataloader(X_train, y_train, batch_size)
            val_loader = self.create_dataloader(X_val, y_val, batch_size, shuffle=False)
            
            if train_loader is None or val_loader is None:
                return False
            
            # بناء النموذج إذا لم يكن موجوداً
            if self.model is None:
                input_dim = data.shape[1]
                self.build_model(input_dim)
                if self.model is None:
                    return False
            
            # التدريب
            training_results = self.trainer.train(train_loader, val_loader, epochs)
            
            if training_results:
                self.training_results = training_results
                self.is_trained = True
                logger.info("✅ تم الانتهاء من تدريب نظام Neural ODE المتقدم")
                return True
            else:
                return False
                
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب نظام Neural ODE: {str(e)}")
             return False
    
    def predict(self, data: np.ndarray, sequence_length: int = 20) -> np.ndarray:
        """التنبؤ"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النظام غير مدرب")
                return np.array([])
            
            self.model.eval()
            
            # ✅ **تقليل طول التسلسل**
            sequence_length = min(sequence_length, 20)
            
            # تحضير البيانات
            X, _ = self.prepare_data(data, sequence_length)
            if X is None:
                return np.array([])
            
            # التنبؤ
            with torch.no_grad():
                X = X.to(self.trainer.device)
                predictions = self.model(X)
                predictions = predictions.cpu().numpy().flatten()
            
            return predictions
            
        except Exception as e:
             logger.error(f"❌ خطأ في التنبؤ بنظام Neural ODE: {str(e)}")
             return np.array([])
    
    def evaluate(self, data: np.ndarray, sequence_length: int = 20) -> Dict[str, float]:
        """تقييم النموذج"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النظام غير مدرب")
                return {}
            
            # ✅ **تقليل طول التسلسل**
            sequence_length = min(sequence_length, 20)
            
            # تحضير البيانات
            X, y_true = self.prepare_data(data, sequence_length)
            if X is None or y_true is None:
                return {}
            
            # التنبؤ
            y_pred = self.predict(data, sequence_length)
            if len(y_pred) == 0:
                return {}
            
            # حساب المقاييس
            mse = mean_squared_error(y_true.cpu().numpy().flatten(), y_pred)
            mae = mean_absolute_error(y_true.cpu().numpy().flatten(), y_pred)
            rmse = np.sqrt(mse)
            
            evaluation_results = {
                'mse': mse,
                'mae': mae,
                'rmse': rmse
            }
            
            logger.info(f"📊 نتائج التقييم - MSE: {mse:.6f}, MAE: {mae:.6f}, RMSE: {rmse:.6f}")
            return evaluation_results
            
        except Exception as e:
             logger.error(f"❌ خطأ في تقييم نظام Neural ODE: {str(e)}")
             return {}

    # ✅ **إضافة دالة train_from_backtest_trades مع تحسين الأداء**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب نظام Neural ODE على بيانات الصفقات من الاختبار الخلفي الأخير - مع تحسين الأداء.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لنظام Neural ODE على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب نظام Neural ODE")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            # 1. استخراج الميزات (Features) والأهداف (Targets) من الصفقات والبيانات التاريخية
            features_list = []
            labels_list = []

            # ✅ **أخذ عينة من البيانات لتقليل وقت التدريب**
            max_samples = min(len(trades_list), 3000)  # الحد الأقصى 3000 صفقة
            sampled_trades = trades_list[:max_samples] if len(trades_list) <= max_samples else np.random.choice(trades_list, max_samples, replace=False).tolist()

            for trade in sampled_trades:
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
                             logger.debug(f"🔍 استخدام أقرب وقت {closest_time} بدلاً من {entry_time}")
                         except Exception as e:
                             logger.warning(f"⚠️ لم يتم العثور على بيانات تاريخية قريبة لـ {entry_time}: {e}")
                             continue

                    # استخراج المؤشرات كميزات (استخدام الأعمدة الرقمية)
                    feature_columns = historical_df.select_dtypes(include=[np.number]).columns
                    features = row[feature_columns].values
                    
                    # ✅ **تقليل عدد الميزات لتقليل وقت التدريب**
                    max_features = min(len(features), 100)  # الحد الأقصى 100 ميزة
                    if len(features) > max_features:
                        features = features[:max_features]
                    elif len(features) < max_features:
                        padding_length = max_features - len(features)
                        features = np.pad(features, (0, padding_length), mode='constant', constant_values=0)
                    
                    features_list.append(features)

                    # تحديد الهدف: قيمة الربح/الخسارة الفعلية
                    profit = trade.get('profit', 0.0)  # التأكد من أنها float
                    labels_list.append(profit)
                except Exception as e:
                     logger.warning(f"⚠️ خطأ في معالجة صفقة للتدريب: {e}")
                     continue

            if not features_list or not labels_list:
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لـ Neural ODE")
                 return False

            X = np.array(features_list)
            y = np.array(labels_list)

            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب Neural ODE من الصفقات")

            # 2. تحضير البيانات للتسلسل الزمني
            # ✅ **تقليل طول التسلسل لتقليل وقت التدريب**
            sequence_length = min(self.model.config.get('sequence_length', 20) if self.model and hasattr(self.model, 'config') else 20, 20)
            
            # تحضير البيانات كتسلسلات
            sequences = []
            targets = []
            
            # ✅ **أخذ عينة من التسلسلات لتقليل وقت التدريب**
            max_sequences = min(len(X), 5000)  # الحد الأقصى 5000 تسلسل
            for i in range(sequence_length, min(len(X), max_sequences + sequence_length)):
                seq = X[i-sequence_length:i]
                target = y[i]  # الهدف هو النتيجة في الوقت i
                sequences.append(seq)
                targets.append(target)
            
            if not sequences or not targets:
                 logger.error("❌ فشل في تحضير تسلسلات البيانات لتدريب Neural ODE")
                 return False

            sequences = np.array(sequences, dtype=np.float32)
            targets = np.array(targets, dtype=np.float32)

            # تحويل إلى tensors
            X_seq = torch.FloatTensor(sequences)
            y_seq = torch.FloatTensor(targets).unsqueeze(1)  # [batch, 1]

            # 3. إنشاء DataLoader مع حجم دُفعات أكبر
            # ✅ **زيادة حجم الدُفعات لتقليل وقت التدريب**
            batch_size = min(NEURAL_ODE_CONFIG.get('batch_size', 64), 64)  # استخدام حجم الدُفعات الأصلي أو 64 الأقصى
            
            dataset = TensorDataset(X_seq, y_seq)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=False)

            # 4. بناء النموذج إذا لم يكن موجوداً
            if self.model is None:
                input_dim = X.shape[1] # عدد الميزات
                self.build_model(input_dim)
                if self.model is None:
                    logger.error("❌ فشل في بناء نموذج Neural ODE لتدريبه")
                    return False

            # 5. تدريب النموذج
            # نحتاج إلى تقسيم البيانات إلى تدريب وتحقق
            split_idx = int(0.8 * len(sequences))
            if split_idx == 0:
                split_idx = 1
            X_train_seq, X_val_seq = X_seq[:split_idx], X_seq[split_idx:]
            y_train_seq, y_val_seq = y_seq[:split_idx], y_seq[split_idx:]

            train_dataset = TensorDataset(X_train_seq, y_train_seq)
            val_dataset = TensorDataset(X_val_seq, y_val_seq)

            # ✅ **زيادة حجم الدُفعات لتقليل وقت التدريب**
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=False)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=False)

            # التأكد من أن trainer مهيأ
            if self.trainer is None:
                config = self.model.config if self.model and hasattr(self.model, 'config') else NEURAL_ODE_CONFIG.copy()
                # ✅ **تقليل عدد الحقب**
                config['num_epochs'] = min(config.get('num_epochs', 20), 20)
                self.trainer = NeuralODETrainer(self.model, config)

            # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
            training_results = self.trainer.train(train_loader, val_loader, epochs=5)

            if training_results:
                self.is_trained = True
                self.training_results = training_results
                
                # ✅ **تصحيح مسار الحفظ لتجنب التكرار**
                model_save_path = f"{self.model_name}_trained_from_trades" # Just the base name
                self.trainer.save_model(model_save_path)
                
                logger.info("✅ تم تدريب نظام Neural ODE بنجاح من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب Neural ODE الدوري: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تدريب نظام Neural ODE من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب Neural ODE الدوري: {end_time - start_time:.2f} ثانية")
                return False

        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لنظام Neural ODE: {str(e)}", exc_info=True)
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت train_from_backtest_trades لنظام Neural ODE: {end_time - start_time:.2f} ثانية")

# إنشاء نسخة عامة للاستخدام
neural_ode_system = AdvancedNeuralODESystem()

def get_neural_ode_system() -> AdvancedNeuralODESystem:
    """الحصول على نسخة من نظام Neural ODE"""
    return neural_ode_system