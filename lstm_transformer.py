# -*- coding: utf-8 -*-

"""
نموذج LSTM + Transformer الهجين المتقدم
Advanced Hybrid LSTM + Transformer Model
مسؤول عن تدريب واستخدام نموذج LSTM + Transformer هجين متقدم لتحليل السلاسل الزمنية
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
import os
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
import pandas as pd
import time # ✅ **إضافة استيراد time**
warnings.filterwarnings('ignore')

from config.model_config import LSTM_TRANSFORMER_CONFIG, MODEL_SAVE_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

class PositionalEncoding(nn.Module):
    """ترميز المواقع للنماذج الزمنية"""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class LSTMEncoder(nn.Module):
    """مشفر LSTM لمعالجة التسلسلات الزمنية"""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.1):
        super(LSTMEncoder, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """التقدم للأمام"""
        lstm_out, (hidden, cell) = self.lstm(x)
        lstm_out = self.dropout(lstm_out)
        return lstm_out, (hidden, cell)

class TransformerDecoder(nn.Module):
    """مُرمز Transformer لمعالجة الأنماط المعقدة"""
    
    def __init__(self, d_model: int, nhead: int, num_layers: int, dim_feedforward: int = 2048, dropout: float = 0.1):
        super(TransformerDecoder, self).__init__()
        
        # طبقة الترميز الموقعي
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # طبقة الترميز
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # طبقة الطبقة النهائية
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """التقدم للأمام"""
        # تطبيق الترميز الموقعي
        tgt = self.pos_encoder(tgt)
        
        # تطبيق مُرمز Transformer
        output = self.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)
        
        # الطبقة النهائية
        output = self.norm(output)
        output = self.dropout(output)
        
        return output

class LSTMTransformerModel(nn.Module):
    """نموذج LSTM + Transformer الهجين لتحليل السلاسل الزمنية"""
    
    def __init__(self, config: Dict[str, Any]):
        super(LSTMTransformerModel, self).__init__()
        
        self.config = config
        self.input_dim = config['input_dim']
        self.lstm_hidden_dim = config['lstm_hidden_dim']
        self.transformer_d_model = config['transformer_d_model']
        self.sequence_length = config['sequence_length']
        self.output_dim = config['output_dim']
        self.device = torch.device(config['device'])
        
        # طبقة تحويل المدخلات
        self.input_projection = nn.Linear(self.input_dim, self.transformer_d_model)
        
        # مشفر LSTM
        self.lstm_encoder = LSTMEncoder(
            input_dim=self.transformer_d_model,  # ✅ تم التصحيح من input_size إلى input_dim
            hidden_dim=self.lstm_hidden_dim,
            num_layers=config['lstm_layers'],
            dropout=config['dropout']
        )
        
        # طبقة تحويل خرج LSTM ل맞ام أبعاد Transformer
        self.lstm_to_transformer = nn.Linear(self.lstm_hidden_dim, self.transformer_d_model)
        
        # مُرمز Transformer
        self.transformer_decoder = TransformerDecoder(
            d_model=self.transformer_d_model,
            nhead=config['transformer_nhead'],
            num_layers=config['transformer_num_layers'],
            dim_feedforward=config['transformer_dim_feedforward'],
            dropout=config['dropout']
        )
        
        # طبقة الإخراج
        self.output_layer = nn.Linear(self.transformer_d_model, self.output_dim)
        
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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """التقدم للأمام"""
        # ✅ **التصحيح الأساسي: التأكد من أن البيانات على الجهاز الصحيح**
        x = x.to(self.device)
        
        batch_size, seq_len, input_dim = x.shape
        
        # تحويل المدخلات
        x_projected = self.input_projection(x)  # [batch, seq, d_model]
        
        # مشفر LSTM
        lstm_out, (hidden, cell) = self.lstm_encoder(x_projected)
        
        # تحويل خرج LSTM ل맞ام أبعاد Transformer
        lstm_out_transformed = self.lstm_to_transformer(lstm_out)  # [batch, seq, d_model]
        
        # مُرمز Transformer
        # استخدام lstm_out_transformed كـ memory و x_projected كـ target
        transformer_out = self.transformer_decoder(x_projected, lstm_out_transformed)
        
        # طبقة الإخراج (نستخدم آخر خطوة زمنية)
        output = self.output_layer(transformer_out[:, -1, :])
        
        return output

class LSTMTransformerTrainer:
    """مدرب نموذج LSTM + Transformer الهجين"""
    
    def __init__(self, model: LSTMTransformerModel, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.device = torch.device(config['device'])
        self.model.to(self.device)
        
        # التأكد من وجود 'learning_rate' في التكوين
        learning_rate = config.get('learning_rate') or config.get('lr') or 0.001
        
        # المحسن
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )
        
        # دالة الخسارة
        self.criterion = nn.MSELoss()
        
        # جداول التعلم - إزالة verbose
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10
            # verbose=True <-- إزالة هذا السطر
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
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 100) -> Dict[str, Any]:
        """التدريب الكامل"""
        try:
            logger.info("🚀 بدء تدريب نموذج LSTM + Transformer الهجين...")
            
            start_time = datetime.now()
            
            for epoch in range(epochs):
                # تدريب الحقبة
                train_loss = self.train_epoch(train_loader)
                
                # التحقق من الصحة
                val_loss = self.validate(val_loader)
                
                # طباعة التقدم
                if (epoch + 1) % 10 == 0:
                    logger.info(f"الحقبة {epoch+1}/{epochs} - تدريب: {train_loss:.6f}, تحقق: {val_loss:.6f}")
                
                # حفظ أفضل نموذج
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_model("best_lstm_transformer")
            
            end_time = datetime.now()
            training_time = end_time - start_time
            
            # حفظ النموذج النهائي
            self.save_model("final_lstm_transformer")
            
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
            logger.error(f"❌ خطأ في تدريب نموذج LSTM + Transformer: {str(e)}")
            return {}
    
    def save_model(self, model_name: str = "lstm_transformer"):
        """حفظ النموذج"""
        try:
            # ✅ **الحل: تصحيح مسار الحفظ لتجنب التكرار**
            model_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_model.pth")
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'config': self.config,
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss
            }, model_path)
            
            logger.info(f"💾 تم حفظ نموذج LSTM + Transformer في: {model_path}")
            
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ نموذج LSTM + Transformer: {str(e)}")
    
    def load_model(self, model_path: str) -> bool:
        """تحميل النموذج"""
        try:
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.train_losses = checkpoint.get('train_losses', [])
                self.val_losses = checkpoint.get('val_losses', [])
                self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
                
                logger.info(f"✅ تم تحميل نموذج LSTM + Transformer من: {model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف النموذج غير موجود: {model_path}")
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج LSTM + Transformer: {str(e)}")
            return False

class AdvancedLSTMTransformerSystem:
    """نظام LSTM + Transformer المتقدم للتنبؤ بالسلاسل الزمنية"""
    
    def __init__(self, model_name: str = "advanced_lstm_transformer"):
        self.model_name = model_name
        self.model = None
        self.trainer = None
        self.is_trained = False
        self.training_results = {}
        
    def build_model(self, input_dim: int, sequence_length: int = 100) -> LSTMTransformerModel:
        """بناء النموذج"""
        try:
            # تحديث التكوين
            config = LSTM_TRANSFORMER_CONFIG.copy()
            config['input_dim'] = input_dim
            config['sequence_length'] = sequence_length
            
            # التأكد من وجود learning_rate في التكوين
            if 'learning_rate' not in config and 'lr' in config:
                config['learning_rate'] = config['lr']
            elif 'learning_rate' not in config:
                config['learning_rate'] = 0.001 # قيمة افتراضية
            
            # إنشاء النموذج
            model = LSTMTransformerModel(config)
            self.model = model
            
            # إنشاء المدرب
            trainer = LSTMTransformerTrainer(model, config)
            self.trainer = trainer
            
            logger.info("✅ تم بناء نموذج LSTM + Transformer الهجين بنجاح")
            return model
            
        except Exception as e:
            logger.error(f"❌ خطأ في بناء نموذج LSTM + Transformer: {str(e)}")
            return None
    
    def prepare_data(self, data: np.ndarray, sequence_length: int = 100, target_column: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
        """تحضير البيانات للتدريب"""
        try:
            sequences = []
            targets = []
            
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
    
    def create_dataloader(self, X: torch.Tensor, y: torch.Tensor, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
        """إنشاء DataLoader"""
        try:
            dataset = TensorDataset(X, y)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
            return dataloader
            
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء DataLoader: {str(e)}")
            return None
    
    def train(self, data: np.ndarray, sequence_length: int = 100, epochs: int = 100, batch_size: int = 32) -> bool:
        """تدريب النموذج"""
        try:
            logger.info("🚀 بدء تدريب نظام LSTM + Transformer المتقدم...")
            
            # تحضير البيانات
            X, y = self.prepare_data(data, sequence_length)
            if X is None or y is None:
                return False
            
            # تقسيم البيانات إلى تدريب وتحقق
            split_idx = int(0.8 * len(X))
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
                self.build_model(input_dim, sequence_length)
                if self.model is None:
                    return False
            
            # التدريب
            training_results = self.trainer.train(train_loader, val_loader, epochs)
            
            if training_results:
                self.training_results = training_results
                self.is_trained = True
                logger.info("✅ تم الانتهاء من تدريب نظام LSTM + Transformer المتقدم")
                return True
            else:
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب نظام LSTM + Transformer: {str(e)}")
            return False
    
    def predict(self, data: np.ndarray, sequence_length: int = 100) -> np.ndarray:
        """التنبؤ"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النظام غير مدرب")
                return np.array([])
            
            self.model.eval()
            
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
            logger.error(f"❌ خطأ في التنبؤ بنظام LSTM + Transformer: {str(e)}")
            return np.array([])
    
    def evaluate(self, data: np.ndarray, sequence_length: int = 100) -> Dict[str, float]:
        """تقييم النموذج"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النظام غير مدرب")
                return {}
            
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
            
            logger.info(f"📊 نتائج التقييم:")
            logger.info(f"   MSE: {mse:.6f}")
            logger.info(f"   MAE: {mae:.6f}")
            logger.info(f"   RMSE: {rmse:.6f}")
            
            return evaluation_results
            
        except Exception as e:
            logger.error(f"❌ خطأ في تقييم نظام LSTM + Transformer: {str(e)}")
            return {}

    # ✅ **إضافة دالة train_from_backtest_trades**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب نظام LSTM + Transformer المتقدم على بيانات الصفقات من الاختبار الخلفي الأخير.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لنظام LSTM + Transformer المتقدم على بيانات الصفقات...")
            start_time = time.time() # ✅ **إضافة قياس الوقت**

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب نظام LSTM + Transformer المتقدم")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            # 1. استخراج الميزات (Features) والأهداف (Targets) من الصفقات والبيانات التاريخية
            features_list = []
            labels_list = []

            # ✅ التصحيح الأساسي: اسم المتغير ونقطة النهاية
            for trade in trades_list:  # ✅ تم تصحيح trades_ إلى trades_list وتمت إضافة :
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

                    # تحديد الهدف: 1 للربح، 0 للخسارة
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
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لـ LSTM + Transformer")
                 return False

            X = np.array(features_list)
            y = np.array(labels_list)

            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب LSTM + Transformer من الصفقات")

            # 2. تحضير البيانات للتسلسل الزمني
            sequence_length = self.model.config.get('sequence_length', 50) if self.model and hasattr(self.model, 'config') else 50
            
            # تحضير البيانات كتسلسلات
            sequences = []
            targets = []
            
            for i in range(sequence_length, len(X)):
                seq = X[i-sequence_length:i]
                target = y[i]  # الهدف هو النتيجة في الوقت i
                sequences.append(seq)
                targets.append(target)
            
            if not sequences or not targets:
                 logger.error("❌ فشل في تحضير تسلسلات البيانات لتدريب LSTM + Transformer")
                 return False

            sequences = np.array(sequences, dtype=np.float32)
            targets = np.array(targets, dtype=np.float32)

            # تحويل إلى tensors
            X_seq = torch.FloatTensor(sequences)
            y_seq = torch.FloatTensor(targets).unsqueeze(1)  # [batch, 1]

            # 3. إنشاء DataLoader
            dataset = TensorDataset(X_seq, y_seq)
            dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

            # 4. بناء النموذج إذا لم يكن موجوداً
            if self.model is None:
                input_dim = X.shape[1] # عدد الميزات
                self.build_model(input_dim, sequence_length)
                if self.model is None:
                    logger.error("❌ فشل في بناء نموذج LSTM + Transformer لتدريبه")
                    return False

            # 5. تدريب النموذج
            # نحتاج إلى تقسيم البيانات إلى تدريب وتحقق
            split_idx = int(0.8 * len(sequences))
            X_train_seq, X_val_seq = X_seq[:split_idx], X_seq[split_idx:]
            y_train_seq, y_val_seq = y_seq[:split_idx], y_seq[split_idx:]

            train_dataset = TensorDataset(X_train_seq, y_train_seq)
            val_dataset = TensorDataset(X_val_seq, y_val_seq)

            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

            # التأكد من أن trainer مهيأ
            if self.trainer is None:
                config = self.model.config if self.model and hasattr(self.model, 'config') else LSTM_TRANSFORMER_CONFIG
                self.trainer = LSTMTransformerTrainer(self.model, config)

            # تدريب النموذج
            training_results = self.trainer.train(train_loader, val_loader, epochs=5) # Reduced epochs for example

            if training_results:
                self.is_trained = True
                self.training_results = training_results
                
                # ✅ **الحل: تصحيح مسار الحفظ لتجنب التكرار**
                self.trainer.save_model(f"{self.model_name}_trained_from_trades")
                
                logger.info("✅ تم تدريب نظام LSTM + Transformer المتقدم بنجاح من بيانات الصفقات")
                end_time = time.time() # ✅ **قياس الوقت النهائي**
                logger.info(f"⏱️ وقت تدريب LSTM + Transformer الدوري: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تدريب نظام LSTM + Transformer المتقدم من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب LSTM + Transformer الدوري: {end_time - start_time:.2f} ثانية")
                return False

        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لنظام LSTM + Transformer المتقدم: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت train_from_backtest_trades لنظام LSTM + Transformer المتقدم: {end_time - start_time:.2f} ثانية")

# إنشاء نسخة عامة للاستخدام
lstm_transformer_system = AdvancedLSTMTransformerSystem()

def get_lstm_transformer_system() -> AdvancedLSTMTransformerSystem:
    """الحصول على نسخة من نظام LSTM + Transformer"""
    return lstm_transformer_system