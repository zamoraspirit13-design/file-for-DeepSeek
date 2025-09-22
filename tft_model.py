# -*- coding: utf-8 -*-

"""
نموذج Temporal Fusion Transformer المتقدم
Advanced Temporal Fusion Transformer Model
مسؤول عن تدريب واستخدام نموذج Temporal Fusion Transformer متقدم لتحليل السلاسل الزمنية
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
import time
warnings.filterwarnings('ignore')

from config.model_config import TFT_CONFIG, MODEL_SAVE_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

class TFTAttention(nn.Module):
    """طبقة انتباه Temporal Fusion Transformer"""
    
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super(TFTAttention, self).__init__()
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # طبقات الخطية للـ Query, Key, Value
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # طبقة خطيّة للإخراج
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([self.d_k]))
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """التقدم للأمام"""
        batch_size = query.shape[0]
        
        # تطبيق التحويلات الخطية
        Q = self.w_q(query)
        K = self.w_k(key)
        V = self.w_v(value)
        
        # إعادة تشكيل للرؤوس المتعددة
        Q = Q.view(batch_size, -1, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        K = K.view(batch_size, -1, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        V = V.view(batch_size, -1, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        
        # حساب الانتباه
        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / self.scale.to(Q.device)
        
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
        
        attention = torch.softmax(energy, dim=-1)
        attention = self.dropout(attention)
        
        # تطبيق الانتباه على القيم
        x = torch.matmul(attention, V)
        
        # إعادة تشكيل
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(batch_size, -1, self.d_model)
        
        # طبقة الإخراج
        x = self.w_o(x)
        
        return x

class TFTVariableSelection(nn.Module):
    """طبقة اختيار المتغيرات Temporal Fusion Transformer"""
    
    def __init__(self, input_sizes: Dict[str, int], hidden_size: int, dropout: float = 0.1):
        super(TFTVariableSelection, self).__init__()
        
        self.hidden_size = hidden_size
        self.input_sizes = input_sizes
        
        # شبكة اختيار المتغيرات
        self.flattened_grn = nn.Sequential(
            nn.Linear(sum(input_sizes.values()), hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )
        
        # شبكات GRN لكل متغير
        self.single_variable_grns = nn.ModuleDict()
        self.variable_selection_weights = nn.Linear(hidden_size, len(input_sizes))
        
        for name, size in input_sizes.items():
            self.single_variable_grns[name] = nn.Sequential(
                nn.Linear(size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU()
            )
    
    def forward(self, variables: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """التقدم للأمام"""
        # دمج جميع المتغيرات
        flat_inputs = []
        for name in self.input_sizes.keys():
            flat_inputs.append(variables[name])
        flat_inputs = torch.cat(flat_inputs, dim=-1)
        
        # حساب الأوزان
        sparse_weights = self.flattened_grn(flat_inputs)
        sparse_weights = self.variable_selection_weights(sparse_weights)
        sparse_weights = torch.softmax(sparse_weights, dim=-1)
        
        # تطبيق اختيار المتغيرات
        transformed_variables = []
        for i, (name, variable) in enumerate(variables.items()):
            transformed_variable = self.single_variable_grns[name](variable)
            transformed_variables.append(transformed_variable * sparse_weights[:, i:i+1])
        
        # دمج المتغيرات المختارة
        selected_variables = torch.stack(transformed_variables, dim=-1)
        selected_variables = torch.sum(selected_variables, dim=-1)
        
        return selected_variables, sparse_weights

class TFTGatedResidualNetwork(nn.Module):
    """شبكة Gated Residual Network"""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout: float = 0.1, context_size: Optional[int] = None):
        super(TFTGatedResidualNetwork, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # طبقة إدخال
        self.elu = nn.ELU()
        self.input_layer = nn.Linear(input_size, hidden_size)
        
        # طبقة سياق (اختيارية)
        if context_size is not None:
            self.context_layer = nn.Linear(context_size, hidden_size, bias=False)
        else:
            self.context_layer = None
        
        # طبقات مخفية
        self.hidden_layer = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        
        # طبقة الإخراج
        self.output_layer = nn.Linear(hidden_size, output_size)
        
        # بوابة
        if input_size != output_size:
            self.residual_layer = nn.Linear(input_size, output_size)
        else:
            self.residual_layer = None
        
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, output_size),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """التقدم للأمام"""
        # طبقة إدخال
        skip = x
        hidden = self.input_layer(x)
        
        # إضافة السياق إذا كان موجوداً
        if context is not None and self.context_layer is not None:
            hidden = hidden + self.context_layer(context)
        
        # تطبيق ELU
        hidden = self.elu(hidden)
        
        # طبقات مخفية
        hidden = self.hidden_layer(hidden)
        hidden = self.dropout(hidden)
        hidden = self.elu(hidden)
        
        # طبقة الإخراج
        gated_linear = self.output_layer(hidden)
        
        # بوابة
        gate = self.gate(hidden)
        output = gate * gated_linear
        
        # إضافة الباقي
        if self.residual_layer is not None:
            skip = self.residual_layer(skip)
        
        output = output + skip
        
        return output

class TemporalFusionTransformer(nn.Module):
    """نموذج Temporal Fusion Transformer المتقدم"""
    
    def __init__(self, config: Dict[str, Any]):
        super(TemporalFusionTransformer, self).__init__()
        
        self.config = config
        self.input_size = config['input_size']
        self.hidden_size = config['hidden_size']
        self.num_heads = config['num_heads']
        self.num_layers = config['num_layers']
        self.output_size = config['output_size']
        self.device = torch.device(config['device'])
        
        # طبقات معالجة المدخلات
        self.input_grn = TFTGatedResidualNetwork(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=self.hidden_size
        )
        
        # طبقة LSTM للتسلسل الزمني
        self.lstm = nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=config['dropout'] if self.num_layers > 1 else 0
        )
        
        # طبقة انتباه متعددة الرؤوس
        self.multihead_attention = TFTAttention(
            d_model=self.hidden_size,
            n_heads=self.num_heads,
            dropout=config['dropout']
        )
        
        # طبقة معالجة الانتباه
        self.attention_grn = TFTGatedResidualNetwork(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            output_size=self.hidden_size
        )
        
        # طبقة الإخراج النهائية
        self.output_grn = TFTGatedResidualNetwork(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            output_size=self.output_size
        )
        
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
        
        batch_size, seq_len, input_size = x.shape
        
        # معالجة المدخلات
        x_processed = self.input_grn(x)
        
        # معالجة LSTM
        lstm_out, _ = self.lstm(x_processed)
        
        # تطبيق انتباه متعدد الرؤوس
        attention_out = self.multihead_attention(lstm_out, lstm_out, lstm_out)
        
        # معالجة الانتباه
        attention_processed = self.attention_grn(attention_out)
        
        # استخدام آخر خطوة زمنية للإخراج
        output = self.output_grn(attention_processed[:, -1, :])
        
        return output

class TFTTrainer:
    """مدرب نموذج Temporal Fusion Transformer"""
    
    def __init__(self, model: TemporalFusionTransformer, config: Dict[str, Any]):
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
        
        # جداول التعلم
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10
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
            logger.info("🚀 بدء تدريب نموذج Temporal Fusion Transformer المتقدم...")
            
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
                    self.save_model("best_tft")
            
            end_time = datetime.now()
            training_time = end_time - start_time
            
            # حفظ النموذج النهائي
            # ✅ **تصحيح مسار الحفظ**
            self.save_model("final_tft")
            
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
            logger.error(f"❌ خطأ في تدريب نموذج TFT: {str(e)}")
            return {}
    
    def save_model(self, model_name: str = "tft_model"):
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
            
            logger.info(f"💾 تم حفظ نموذج TFT في: {model_path}")
            
        except Exception as e:
            # ✅ **الحل: طباعة التتبع الكامل للخطأ**
            logger.error(f"❌ خطأ في حفظ نموذج TFT: {str(e)}", exc_info=True)
    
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
                
                logger.info(f"✅ تم تحميل نموذج TFT من: {final_model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف النموذج غير موجود: {final_model_path}")
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج TFT: {str(e)}")
            return False

class AdvancedTFTSystem:
    """نظام Temporal Fusion Transformer المتقدم للتنبؤ بالسلاسل الزمنية"""
    
    def __init__(self, model_name: str = "advanced_tft"):
        self.model_name = model_name
        self.model = None
        self.trainer = None
        self.is_trained = False
        self.training_results = {}
        
    def build_model(self, input_size: int) -> TemporalFusionTransformer:
        """بناء النموذج"""
        try:
            # تحديث التكوين
            config = TFT_CONFIG.copy()
            config['input_size'] = input_size
            
            # التأكد من وجود 'learning_rate' في التكوين
            if 'learning_rate' not in config and 'lr' in config:
                config['learning_rate'] = config['lr']
            elif 'learning_rate' not in config:
                config['learning_rate'] = 0.001 # قيمة افتراضية
            
            # ✅ **تقليل تعقيد النموذج لتقليل وقت التدريب**
            config['hidden_size'] = min(config.get('hidden_size', 256), 128)  # تقليل من 256 إلى 128
            config['num_layers'] = min(config.get('num_layers', 2), 1)       # تقليل من 2 إلى 1
            config['num_heads'] = min(config.get('num_heads', 4), 2)         # تقليل من 4 إلى 2
            
            # إنشاء النموذج
            model = TemporalFusionTransformer(config)
            self.model = model
            
            # إنشاء المدرب
            trainer = TFTTrainer(model, config)
            self.trainer = trainer
            
            logger.info("✅ تم بناء نموذج Temporal Fusion Transformer بنجاح")
            return model
            
        except Exception as e:
            logger.error(f"❌ خطأ في بناء نموذج TFT: {str(e)}")
            return None
    
    def prepare_data(self, data: np.ndarray, sequence_length: int = 30, target_column: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
        """تحضير البيانات للتدريب"""
        try:
            sequences = []
            targets = []
            
            # ✅ **تقليل طول التسلسل لتقليل وقت التدريب**
            sequence_length = min(sequence_length, 30)
            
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
    
    def train(self, data: np.ndarray, sequence_length: int = 30, epochs: int = 20, batch_size: int = 64) -> bool:
        """تدريب النموذج"""
        try:
            logger.info("🚀 بدء تدريب نظام Temporal Fusion Transformer المتقدم...")
            
            # ✅ **تقليل معلمات التدريب لتقليل وقت التدريب**
            sequence_length = min(sequence_length, 30)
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
                logger.info("✅ تم الانتهاء من تدريب نظام TFT المتقدم")
                return True
            else:
                return False
                
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب نظام TFT: {str(e)}")
             return False
    
    def predict(self, data: np.ndarray, sequence_length: int = 30) -> np.ndarray:
        """التنبؤ"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النظام غير مدرب")
                return np.array([])
            
            self.model.eval()
            
            # ✅ **تقليل طول التسلسل**
            sequence_length = min(sequence_length, 30)
            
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
             logger.error(f"❌ خطأ في التنبؤ بنظام TFT: {str(e)}")
             return np.array([])
    
    def evaluate(self, data: np.ndarray, sequence_length: int = 30) -> Dict[str, float]:
        """تقييم النموذج"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النظام غير مدرب")
                return {}
            
            # ✅ **تقليل طول التسلسل**
            sequence_length = min(sequence_length, 30)
            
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
             logger.error(f"❌ خطأ في تقييم نظام TFT: {str(e)}")
             return {}

    # ✅ **إضافة دالة train_from_backtest_trades مع تحسين الأداء**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب نظام TFT على بيانات الصفقات من الاختبار الخلفي الأخير - مع تحسين الأداء.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لنظام TFT على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب نظام TFT")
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

                    # تحديد الهدف: 1 للربح، 0 للخسارة
                    profit = trade.get('profit', 0)
                    is_won = trade.get('is_won')
                    if is_won is not None:
                        label = int(is_won) if isinstance(is_won, (bool, int, np.bool_)) else (1 if is_won else 0)
                    else:
                        label = 1 if profit > 0 else 0
                    labels_list.append(label)
                except Exception as e:
                     logger.warning(f"⚠️ خطأ في معالجة صفقة للتدريب: {e}")
                     continue

            if not features_list or not labels_list:
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لـ TFT")
                 return False

            X = np.array(features_list)
            y = np.array(labels_list)

            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب TFT من الصفقات")

            # 2. تحضير البيانات للتسلسل الزمني
            # ✅ **تقليل طول التسلسل لتقليل وقت التدريب**
            sequence_length = min(self.model.config.get('sequence_length', 30) if self.model and hasattr(self.model, 'config') else 30, 30)
            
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
                 logger.error("❌ فشل في تحضير تسلسلات البيانات لتدريب TFT")
                 return False

            sequences = np.array(sequences, dtype=np.float32)
            targets = np.array(targets, dtype=np.float32)

            # تحويل إلى tensors
            X_seq = torch.FloatTensor(sequences)
            y_seq = torch.FloatTensor(targets).unsqueeze(1)  # [batch, 1]

            # 3. إنشاء DataLoader مع حجم دُفعات أكبر
            # ✅ **زيادة حجم الدُفعات لتقليل وقت التدريب**
            batch_size = min(TFT_CONFIG.get('batch_size', 64), 64)  # استخدام حجم الدُفعات الأصلي أو 64 الأقصى
            
            dataset = TensorDataset(X_seq, y_seq)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=False)

            # 4. بناء النموذج إذا لم يكن موجوداً
            if self.model is None:
                input_dim = X.shape[1] # عدد الميزات
                self.build_model(input_dim)
                if self.model is None:
                    logger.error("❌ فشل في بناء نموذج TFT لتدريبه")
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
                config = self.model.config if self.model and hasattr(self.model, 'config') else TFT_CONFIG.copy()
                # ✅ **تقليل عدد الحقب**
                config['num_epochs'] = min(config.get('num_epochs', 20), 20)
                self.trainer = TFTTrainer(self.model, config)

            # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
            training_results = self.trainer.train(train_loader, val_loader, epochs=5)

            if training_results:
                self.is_trained = True
                self.training_results = training_results
                
                # ✅ **تصحيح مسار الحفظ لتجنب التكرار**
                model_save_path = f"{self.model_name}_trained_from_trades" # Just the base name
                self.trainer.save_model(model_save_path)
                
                logger.info("✅ تم تدريب نظام TFT بنجاح من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب TFT الدوري: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تدريب نظام TFT من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب TFT الدوري: {end_time - start_time:.2f} ثانية")
                return False

        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لنظام TFT: {str(e)}", exc_info=True)
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت train_from_backtest_trades لنظام TFT: {end_time - start_time:.2f} ثانية")

# إنشاء نسخة عامة للاستخدام
tft_system = AdvancedTFTSystem()

def get_tft_system() -> AdvancedTFTSystem:
    """الحصول على نسخة من نظام TFT"""
    return tft_system
