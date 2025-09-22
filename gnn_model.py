# -*- coding: utf-8 -*-
"""نموذج تصنيف GNN المتقدم
Advanced Graph Neural Network Classification Model
مسؤول عن تدريب واستخدام نموذج تصنيف GNN متقدم لتحليل السلاسل الزمنية"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, global_mean_pool
from torch_geometric.data import Data, DataLoader
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
import os
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
import pandas as pd
import time
import random
warnings.filterwarnings('ignore')
from config.model_config import GNN_CONFIG, MODEL_SAVE_PATH
from src.utils.logger import get_logger
logger = get_logger(__name__)

class GraphFeatureExtractor:
    """مستخرج ميزات الرسم البياني"""
    def __init__(self):
        pass

    def create_graph_data(self, features: np.ndarray, labels: np.ndarray) -> List[Data]:
        """إنشاء قائمة من كائنات Data، كل منها يمثل رسمًا بيانيًا منفردًا لعقدة واحدة.
        هذا يحل مشكلة عدم تطابق أبعاد الدفعة."""
        try:
            # التأكد من أن المدخلات ليست فارغة
            if len(features) == 0:
                logger.warning("⚠️ بيانات المدخلات فارغة")
                return []

            graph_data_list = []

            for i in range(len(features)):
                # إنشاء تنسور للميزة والملصق لهذه العينة
                x = torch.tensor(features[i], dtype=torch.float).unsqueeze(0)  # Shape: [1, num_features]
                y = torch.tensor(labels[i], dtype=torch.long).unsqueeze(0)     # Shape: [1]

                # إنشاء مصفوفة حواف فارغة (أو حلقة ذاتية)
                # بما أن لدينا عقدة واحدة فقط، يمكننا إنشاء حلقة ذاتية أو ترك الحواف فارغة.
                # لإرضاء بعض الطبقات، نستخدم حلقة ذاتية.
                edge_index = torch.tensor([[0], [0]], dtype=torch.long)  # self-loop

                # إنشاء كائن Data
                data = Data(x=x, edge_index=edge_index, y=y)
                graph_data_list.append(data)

            logger.debug(f"✅ تم إنشاء {len(graph_data_list)} رسم بياني منفصل.")
            return graph_data_list

        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء بيانات الرسم البياني: {str(e)}")
            return []

class GCNClassifier(nn.Module):
    """مصنف GCN (Graph Convolutional Network)"""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_classes: int = 2, dropout: float = 0.5):
        super(GCNClassifier, self).__init__()
        # ✅ **تقليل حجم الطبقات المخفية لتقليل استهلاك الذاكرة**
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim // 2)  # تقليل الحجم
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        """التقدم للأمام"""
        x, edge_index = data.x, data.edge_index
        # تمرير عبر طبقات GCN
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        # تجميع العقد لكل رسم بياني في الدفعة
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = global_mean_pool(x, batch)
        # طبقة التصنيف
        x = self.classifier(x)
        return x

class GATClassifier(nn.Module):
    """مصنف GAT (Graph Attention Network)"""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_classes: int = 2, dropout: float = 0.5):
        super(GATClassifier, self).__init__()
        # ✅ **تقليل حجم الطبقات المخفية لتقليل استهلاك الذاكرة**
        self.conv1 = GATConv(input_dim, hidden_dim, heads=2, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * 2, hidden_dim // 2, heads=1, dropout=dropout)  # تقليل الحجم
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        """التقدم للأمام"""
        x, edge_index = data.x, data.edge_index
        # تمرير عبر طبقات GAT
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        # تجميع العقد لكل رسم بياني في الدفعة
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = global_mean_pool(x, batch)
        # طبقة التصنيف
        x = self.classifier(x)
        return x

class GraphSAGEClassifier(nn.Module):
    """مصنف GraphSAGE"""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_classes: int = 2, dropout: float = 0.5):
        super(GraphSAGEClassifier, self).__init__()
        # ✅ **تقليل حجم الطبقات المخفية لتقليل استهلاك الذاكرة**
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim // 2)  # تقليل الحجم
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        """التقدم للأمام"""
        x, edge_index = data.x, data.edge_index
        # تمرير عبر طبقات GraphSAGE
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        # تجميع العقد لكل رسم بياني في الدفعة
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = global_mean_pool(x, batch)
        # طبقة التصنيف
        x = self.classifier(x)
        return x

class GNNTrainer:
    """مدرب نماذج GNN"""
    def __init__(self, model: nn.Module, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self.model.to(self.device)
        # ✅ **تقليل حجم الدُفعات لتقليل استهلاك الذاكرة**
        self.batch_size = min(config.get('batch_size', 32), 16)  # الحد الأقصى 16
        # التأكد من وجود 'learning_rate' في التكوين
        learning_rate = config.get('learning_rate') or config.get('lr') or 0.001
        # المحسن
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate * 0.1,  # ✅ **تقليل معدل التعلم**
            weight_decay=1e-4  # ✅ **تقليل تقييد الوزن**
        )
        # دالة الخسارة
        self.criterion = nn.CrossEntropyLoss()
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
        self.train_accuracies = []
        self.val_accuracies = []
        self.best_val_loss = float('inf')
        # إنشاء مجلد الحفظ
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """تدريب حقبة واحدة"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0
        for batch_idx, data in enumerate(train_loader):
            data = data.to(self.device)
            # إعادة تعيين التدرجات
            self.optimizer.zero_grad()
            # التنبؤ
            output = self.model(data)
            # حساب الخسارة
            loss = self.criterion(output, data.y)
            # انتشار الخلفية
            loss.backward()
            # قص التدرجات
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            # تحديث الأوزان
            self.optimizer.step()
            # حساب الدقة
            _, predicted = output.max(1)
            total += data.y.size(0)
            correct += predicted.eq(data.y).sum().item()
            total_loss += loss.item()
            num_batches += 1
            # طباعة التقدم
            if batch_idx % 50 == 0:
                logger.debug(f"  دفعة {batch_idx}/{len(train_loader)}, خسارة: {loss.item():.6f}")
        avg_loss = total_loss / num_batches
        accuracy = correct / total if total > 0 else 0.0
        self.train_losses.append(avg_loss)
        self.train_accuracies.append(accuracy)
        return avg_loss, accuracy

    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """التحقق من الصحة"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0
        with torch.no_grad():
            for data in val_loader:
                data = data.to(self.device)
                # التنبؤ
                output = self.model(data)
                # حساب الخسارة
                loss = self.criterion(output, data.y)
                # حساب الدقة
                _, predicted = output.max(1)
                total += data.y.size(0)
                correct += predicted.eq(data.y).sum().item()
                total_loss += loss.item()
                num_batches += 1
        avg_loss = total_loss / num_batches
        accuracy = correct / total if total > 0 else 0.0
        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)
        # تحديث جدول التعلم
        self.scheduler.step(avg_loss)
        return avg_loss, accuracy

    def train(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 50) -> Dict[str, Any]:
        """التدريب الكامل"""
        try:
            logger.info("🚀 بدء تدريب نموذج GNN...")
            start_time = datetime.now()
            # ✅ **تقليل عدد الحقب لتقليل استهلاك الذاكرة**
            epochs = min(epochs, 50)  # الحد الأقصى 50 حقبة
            for epoch in range(epochs):
                # تدريب الحقبة
                train_loss, train_acc = self.train_epoch(train_loader)
                # التحقق من الصحة
                val_loss, val_acc = self.validate(val_loader)
                # طباعة التقدم
                if (epoch + 1) % 10 == 0:  # تقليل تكرار الطباعة
                    logger.info(f"الحقبة {epoch+1}/{epochs} - تدريب: {train_loss:.6f} (دقة: {train_acc:.4f}), تحقق: {val_loss:.6f} (دقة: {val_acc:.4f})")
                # حفظ أفضل نموذج
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    # ✅ **تصحيح مسار الحفظ**
                    self.save_model("best_gnn")
            end_time = datetime.now()
            training_time = end_time - start_time
            # حفظ النموذج النهائي
            # ✅ **تصحيح مسار الحفظ**
            self.save_model("final_gnn")
            training_results = {
                'epochs': epochs,
                'final_train_loss': self.train_losses[-1],
                'final_val_loss': self.val_losses[-1],
                'final_train_accuracy': self.train_accuracies[-1],
                'final_val_accuracy': self.val_accuracies[-1],
                'best_val_loss': self.best_val_loss,
                'training_time': str(training_time),
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'train_accuracies': self.train_accuracies,
                'val_accuracies': self.val_accuracies
            }
            logger.info(f"✅ تم الانتهاء من التدريب في {training_time}")
            logger.info(f"   أفضل خسارة تحقق: {self.best_val_loss:.6f}")
            return training_results
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب نموذج GNN: {str(e)}")
            return {}

    def save_model(self, model_name: str = "gnn_model"):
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
                'train_accuracies': self.train_accuracies,
                'val_accuracies': self.val_accuracies,
                'best_val_loss': self.best_val_loss
            }, model_path)
            logger.info(f"💾 تم حفظ نموذج GNN في: {model_path}")
        except Exception as e:
            # ✅ **الحل: طباعة التتبع الكامل للخطأ**
            logger.error(f"❌ خطأ في حفظ نموذج GNN: {str(e)}", exc_info=True)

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
                self.train_accuracies = checkpoint.get('train_accuracies', [])
                self.val_accuracies = checkpoint.get('val_accuracies', [])
                self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
                logger.info(f"✅ تم تحميل نموذج GNN من: {final_model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف النموذج غير موجود: {final_model_path}")
                return False
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج GNN: {str(e)}")
            return False

class AdvancedGNNClassifier:
    """مصنف GNN المتقدم للبيانات المالية"""
    def __init__(self, model_type: str = "GCN", model_name: str = "advanced_gnn"):
        self.model_type = model_type.upper()
        self.model_name = model_name
        self.model = None
        self.trainer = None
        self.feature_extractor = GraphFeatureExtractor()
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.training_results = {}

    def build_model(self, input_dim: int, num_classes: int = 2) -> nn.Module:
        """بناء نموذج GNN"""
        try:
            config = GNN_CONFIG.copy()
            # ✅ **تقليل تعقيد النموذج لتقليل استهلاك الذاكرة**
            config['hidden_dim'] = min(config.get('hidden_dim', 64), 64)  # تقليل حجم الطبقات
            if self.model_type == "GCN":
                model = GCNClassifier(input_dim, config['hidden_dim'], num_classes, config['dropout'])
            elif self.model_type == "GAT":
                model = GATClassifier(input_dim, config['hidden_dim'], num_classes, config['dropout'])
            elif self.model_type == "GRAPHSAGE":
                model = GraphSAGEClassifier(input_dim, config['hidden_dim'], num_classes, config['dropout'])
            else:
                logger.error(f"❌ نوع النموذج غير مدعوم: {self.model_type}")
                return None
            self.model = model
            trainer = GNNTrainer(model, config)
            self.trainer = trainer
            logger.info(f"✅ تم بناء نموذج {self.model_type} بنجاح")
            return model
        except Exception as e:
            logger.error(f"❌ خطأ في بناء نموذج {self.model_type}: {str(e)}")
            return None

    def prepare_trading_data(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """تحضير بيانات التداول"""
        try:
            # فرض أن العمود الأخير هو الهدف (1 للربح، 0 للخسارة)
            X = data[:, :-1]  # جميع الأعمدة ما عدا الأخير
            y = data[:, -1]   # العمود الأخير
            # تحويل الهدف إلى أرقام صحيحة
            y = y.astype(int)
            return X, y
        except Exception as e:
            logger.error(f"❌ خطأ في تحضير بيانات التداول: {str(e)}")
            return None, None

    def train(self, X=None, y=None, data: np.ndarray = None, epochs: int = 50, batch_size: int = 16) -> bool:
        """تدريب نظام GNN للتداول - مُحسن لتقليل استهلاك الذاكرة"""
        try:
            logger.info(f"🚀 بدء تدريب نظام {self.model_type} للتداول...")
            start_time = time.time()
            # ✅ **تقليل عدد الحقب لتقليل استهلاك الذاكرة**
            epochs = min(epochs, 50)  # الحد الأقصى 50 حقبة
            # تحضير البيانات
            if data is not None:
                X, y = self.prepare_trading_data(data)
                if X is None or y is None:
                    return False
            elif X is None or y is None:
                logger.error("❌ يجب توفير بيانات التدريب (X و y) أو بيانات مجمعة (data)")
                return False
            # تطبيع البيانات
            X_scaled = self.scaler.fit_transform(X)
            # تحويل الهدف إذا لزم
            if not hasattr(self.label_encoder, 'classes_'):
                y_encoded = self.label_encoder.fit_transform(y)
            else:
                y_encoded = self.label_encoder.transform(y)
            # بناء النموذج إذا لم يكن موجوداً
            if self.model is None:
                input_dim = X_scaled.shape[1]
                # ✅ **تقليل عدد الفئات**
                num_classes = min(len(np.unique(y_encoded)), 3)  # الحد الأقصى 3 فئات
                self.build_model(input_dim, num_classes)
                if self.model is None:
                    return False
            # ✅ **تقليل حجم الدُفعات**
            batch_size = min(batch_size, 16)
            # إنشاء بيانات الرسم البياني
            graph_data = self.feature_extractor.create_graph_data(X_scaled, y_encoded)
            if len(graph_data) == 0:
                logger.error("❌ فشل في إنشاء بيانات الرسم البياني")
                return False
            # تقسيم البيانات إلى تدريب وتحقق
            split_idx = int(0.8 * len(graph_data))
            if split_idx == 0:
                split_idx = 1
            train_data = graph_data[:split_idx]
            val_data = graph_data[split_idx:] if split_idx < len(graph_data) else graph_data[:1]
            # ✅ **تقليل حجم DataLoader**
            train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, pin_memory=False)
            val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, pin_memory=False)
            # التدريب
            training_results = self.trainer.train(train_loader, val_loader, epochs)
            if training_results:
                self.training_results = training_results
                self.is_trained = True
                logger.info(f"✅ تم الانتهاء من تدريب نموذج {self.model_type} المتقدم")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب نموذج {self.model_type}: {end_time - start_time:.2f} ثانية")
                return True
            else:
                return False
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب نموذج {self.model_type}: {str(e)}")
             return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت تدريب نموذج {self.model_type}: {end_time - start_time:.2f} ثانية")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """التنبؤ"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النظام غير مدرب")
                return np.array([])
            self.model.eval()
            # تطبيع البيانات
            X_scaled = self.scaler.transform(X)
            # إنشاء بيانات الرسم البياني
            # ✅ **تقليل عدد العقد للتنبؤ**
            max_nodes = min(len(X_scaled), 100)  # الحد الأقصى 100 عقدة للتنبؤ
            selected_indices = np.random.choice(len(X_scaled), max_nodes, replace=False) if len(X_scaled) > max_nodes else np.arange(len(X_scaled))
            selected_X = X_scaled[selected_indices]
            graph_data = self.feature_extractor.create_graph_data(selected_X, np.zeros(len(selected_X)))  # dummy labels
            if len(graph_data) == 0:
                return np.array([])
            predictions = []
            with torch.no_grad():
                for data in graph_data:
                    data = data.to(next(self.model.parameters()).device)
                    output = self.model(data)
                    pred = output.argmax(dim=1)  # احصل على الفئة الأكثر احتمالاً
                    # تحويل التنبؤ إلى التسمية الأصلية
                    pred_label = self.label_encoder.inverse_transform(pred.cpu().numpy())
                    predictions.append(pred_label[0])
            return np.array(predictions)
        except Exception as e:
             logger.error(f"❌ خطأ في التنبؤ بنموذج {self.model_type}: {str(e)}")
             return np.array([])

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """تقييم النموذج"""
        try:
            logger.info(f"📊 جاري تقييم نموذج {self.model_type}...")
            predictions = self.predict(X)
            if len(predictions) == 0:
                logger.error("❌ فشل في التنبؤ للتقييم")
                return {}
            # حساب المقاييس
            accuracy = accuracy_score(y, predictions)
            # للتصنيف الثنائي، استخدم average='binary'، وإلا استخدم 'macro' أو 'weighted'
            average_method = 'binary' if len(np.unique(y)) == 2 else 'macro'
            precision = precision_score(y, predictions, average=average_method, zero_division=0)
            recall = recall_score(y, predictions, average=average_method, zero_division=0)
            f1 = f1_score(y, predictions, average=average_method, zero_division=0)
            evaluation_results = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
            logger.info(f"📊 نتائج التقييم:")
            logger.info(f"   الدقة: {accuracy:.4f}")
            logger.info(f"   الدقة الإيجابية: {precision:.4f}")
            logger.info(f"   الاسترجاع: {recall:.4f}")
            logger.info(f"   F1-Score: {f1:.4f}")
            return evaluation_results
        except Exception as e:
             logger.error(f"❌ خطأ في تقييم نموذج {self.model_type}: {str(e)}")
             return {}

    def save_model(self, model_name: str = "gnn_classifier") -> bool:
        """حفظ النموذج"""
        try:
            if self.trainer is None:
                logger.error("❌ المدرب غير مهيأ")
                return False
            self.trainer.save_model(model_name)
            return True
        except Exception as e:
             logger.error(f"❌ خطأ في حفظ مصنف {self.model_type}: {str(e)}")
             return False

    def load_model(self, model_path: str) -> bool:
        """تحميل النموذج"""
        try:
            if self.trainer is None:
                config = GNN_CONFIG.copy()
                # ✅ **تقليل حجم الطبقات**
                config['hidden_dim'] = min(config.get('hidden_dim', 64), 64)  # تقليل حجم الطبقات
                self.trainer = GNNTrainer(self.model, config)
            return self.trainer.load_model(model_path)
        except Exception as e:
             logger.error(f"❌ خطأ في تحميل مصنف {self.model_type}: {str(e)}")
             return False

class AdvancedGNNTTradingSystem:
    """نظام تداول GNN المتقدم"""
    def __init__(self, model_type: str = "GCN", model_name: str = "gnn_trading_system"):
        self.model_type = model_type.upper()
        self.model_name = model_name
        self.gnn_classifier = AdvancedGNNClassifier(model_type, model_name)
        self.is_trained = False
        self.training_results = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

    def prepare_trading_data(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """تحضير بيانات التداول"""
        try:
            # فرض أن العمود الأخير هو الهدف (1 للربح، 0 للخسارة)
            X = data[:, :-1]  # جميع الأعمدة ما عدا الأخير
            y = data[:, -1]   # العمود الأخير
            # تحويل الهدف إلى أرقام صحيحة
            y = y.astype(int)
            return X, y
        except Exception as e:
            logger.error(f"❌ خطأ في تحضير بيانات التداول: {str(e)}")
            return None, None

    def train(self, data: np.ndarray, epochs: int = 50, batch_size: int = 16) -> bool:
        """تدريب نظام GNN للتداول"""
        try:
            logger.info(f"🚀 بدء تدريب نظام {self.model_type} للتداول...")
            start_time = time.time()
            # تحضير البيانات
            X, y = self.prepare_trading_data(data)
            if X is None or y is None:
                return False
            # التدريب
            success = self.gnn_classifier.train(X=X, y=y, data=None, epochs=epochs, batch_size=batch_size)
            if success:
                self.is_trained = True
                logger.info(f"✅ تم الانتهاء من تدريب نظام {self.model_type} للتداول")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب نظام {self.model_type} للتداول: {end_time - start_time:.2f} ثانية")
                return True
            else:
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب نظام {self.model_type} للتداول: {end_time - start_time:.2f} ثانية")
                return False
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب نظام {self.model_type} للتداول: {str(e)}")
             return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت تدريب نظام {self.model_type} للتداول: {end_time - start_time:.2f} ثانية")

    def predict_trading_signal(self, features: np.ndarray) -> Dict[str, Any]:
        """التنبؤ بإشارة التداول"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ النظام غير مدرب")
                return {'signal': 'HOLD', 'confidence': 0.0}
            # التنبؤ
            predictions = self.gnn_classifier.predict(features.reshape(1, -1))
            if len(predictions) > 0:
                pred_value = predictions[0]
                # تحويل القيمة إلى إشارة
                if pred_value == 1:
                    signal = 'BUY'
                    confidence = 0.8
                elif pred_value == 0:
                    signal = 'SELL'
                    confidence = 0.8
                else:
                    signal = 'HOLD'
                    confidence = 0.5
                return {
                    'signal': signal,
                    'confidence': confidence,
                    'prediction': int(pred_value)
                }
            else:
                return {'signal': 'HOLD', 'confidence': 0.0}
        except Exception as e:
             logger.error(f"❌ خطأ في التنبؤ بإشارة التداول بنظام {self.model_type}: {str(e)}")
             return {'signal': 'HOLD', 'confidence': 0.0}

    def evaluate(self, data: np.ndarray) -> Dict[str, float]:
        """تقييم النظام"""
        try:
            # تحضير البيانات
            X, y = self.prepare_trading_data(data)
            if X is None or y is None:
                return {}
            return self.gnn_classifier.evaluate(X, y)
        except Exception as e:
             logger.error(f"❌ خطأ في تقييم نظام {self.model_type}: {str(e)}")
             return {}

    def save_system(self, system_name: str = "gnn_trading_system") -> bool:
        """حفظ النظام"""
        try:
            # حفظ المصنف
            model_save_path = os.path.join(MODEL_SAVE_PATH, f"{system_name}_model")
            save_success = self.gnn_classifier.save_model(model_save_path)
            if save_success:
                # حفظ المقياس والمُرمز
                scaler_path = os.path.join(MODEL_SAVE_PATH, f"{system_name}_scaler.pkl")
                label_encoder_path = os.path.join(MODEL_SAVE_PATH, f"{system_name}_label_encoder.pkl")
                import joblib
                joblib.dump(self.scaler, scaler_path)
                joblib.dump(self.label_encoder, label_encoder_path)
                logger.info(f"💾 تم حفظ نظام {self.model_type} للتداول")
                return True
            else:
                return False
        except Exception as e:
             logger.error(f"❌ خطأ في حفظ نظام {self.model_type} للتداول: {str(e)}")
             return False

    def load_system(self, system_name: str = "gnn_trading_system") -> bool:
        """تحميل النظام"""
        try:
            # تحميل المصنف
            model_load_path = os.path.join(MODEL_SAVE_PATH, f"{system_name}_model")
            load_success = self.gnn_classifier.load_model(model_load_path)
            if load_success:
                # تحميل المقياس والمُرمز
                scaler_path = os.path.join(MODEL_SAVE_PATH, f"{system_name}_scaler.pkl")
                label_encoder_path = os.path.join(MODEL_SAVE_PATH, f"{system_name}_label_encoder.pkl")
                import joblib
                self.scaler = joblib.load(scaler_path)
                self.label_encoder = joblib.load(label_encoder_path)
                logger.info(f"✅ تم تحميل نظام {self.model_type} للتداول")
                return True
            else:
                return False
        except Exception as e:
             logger.error(f"❌ خطأ في تحميل نظام {self.model_type} للتداول: {str(e)}")
             return False

    # ✅ **إضافة دالة train_from_backtest_trades مع تحسين الأداء**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب نظام GNN للتداول على بيانات الصفقات من الاختبار الخلفي الأخير - مع تحسين الأداء.
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info(f"🤖🔄 جاري التدريب الدوري لنظام {self.model_type} للتداول على بيانات الصفقات...")
            start_time = time.time()
            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب نظام GNN للتداول")
                return False
            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False
            # 1. استخراج الميزات (Features) والأهداف (Targets) من الصفقات والبيانات التاريخية
            features_list = []
            labels_list = []
            # ✅ **أخذ عينة من البيانات لتقليل وقت التدريب**
            max_samples = min(len(trades_list), 15000)  # الحد الأقصى 15000 صفقة
            sampled_trades = trades_list[:max_samples] if len(trades_list) <= max_samples else random.sample(trades_list, max_samples)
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
                     continue # تجاهل الصفقات المعطوبة
            if not features_list or not labels_list:
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لنظام GNN للتداول")
                 return False
            X = np.array(features_list)
            y = np.array(labels_list)
            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب GNN من الصفقات")
            # 2. تحديث النموذج عبر الإنترنت
            # التأكد من أن النموذج مهيأ
            if self.gnn_classifier.model is None:
                input_dim = X.shape[1]  # عدد الميزات
                # ✅ **تقليل عدد الفئات**
                num_classes = min(len(np.unique(y)), 3) if len(y) > 0 else 2  # الحد الأقصى 3 فئات
                self.gnn_classifier.build_model(input_dim, num_classes)
                if self.gnn_classifier.model is None:
                    logger.error("❌ فشل في بناء نموذج GNN لتدريبه")
                    return False
            # تحديث النموذج
            try:
                # تحويل إلى tensors
                X_tensor = torch.FloatTensor(X)
                y_tensor = torch.LongTensor(y)  # ✅ **تغيير إلى LongTensor للتصنيف**
                # تحديث النموذج
                # نحتاج إلى إنشاء بيانات رسم بياني
                graph_data = self.gnn_classifier.feature_extractor.create_graph_data(X, y)
                if len(graph_data) == 0:
                    logger.error("❌ فشل في إنشاء بيانات الرسم البياني لتدريب GNN")
                    return False
                # تقسيم البيانات إلى تدريب وتحقق
                split_idx = int(0.8 * len(graph_data))
                if split_idx == 0:
                    split_idx = 1
                train_data = graph_data[:split_idx]
                val_data = graph_data[split_idx:] if split_idx < len(graph_data) else graph_data[:1]
                # ✅ **تقليل حجم DataLoader**
                train_loader = DataLoader(train_data, batch_size=16, shuffle=True, pin_memory=False)
                val_loader = DataLoader(val_data, batch_size=16, shuffle=False, pin_memory=False)
                # التأكد من أن trainer مهيأ
                if self.gnn_classifier.trainer is None:
                    config = GNN_CONFIG.copy()
                    # ✅ **تقليل حجم الطبقات**
                    config['hidden_dim'] = min(config.get('hidden_dim', 64), 64)  # تقليل حجم الطبقات
                    self.gnn_classifier.trainer = GNNTrainer(self.gnn_classifier.model, config)
                # تدريب النموذج
                # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
                training_results = self.gnn_classifier.trainer.train(train_loader, val_loader, epochs=5)  # Reduced epochs for example
                if training_results:
                    self.is_trained = True
                    self.training_results = training_results
                    # حفظ النموذج المُدرّب
                    # ✅ **تصحيح مسار الحفظ لتجنب التكرار**
                    model_save_path = f"{self.model_name}_trained_from_trades" # Just the base name
                    save_success = self.gnn_classifier.save_model(model_save_path)
                    if save_success:
                        logger.info("💾 تم حفظ نموذج GNN المُدرّب")
                    else:
                        logger.warning("⚠️ فشل في حفظ نموذج GNN المُدرّب")
                    logger.info("✅ تم تدريب نظام GNN للتداول بنجاح من بيانات الصفقات")
                    end_time = time.time()
                    logger.info(f"⏱️ وقت تدريب نظام GNN للتداول الدوري: {end_time - start_time:.2f} ثانية")
                    return True
                else:
                    logger.error("❌ فشل في تدريب نظام GNN للتداول من بيانات الصفقات")
                    end_time = time.time()
                    logger.info(f"⏱️ وقت محاولة تدريب نظام GNN للتداول الدوري: {end_time - start_time:.2f} ثانية")
                    return False
            except Exception as update_e:
                 logger.error(f"❌ خطأ في تحديث نموذج GNN: {str(update_e)}")
                 return False
        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لنظام GNN للتداول: {str(e)}")
             return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت train_from_backtest_trades لنظام GNN للتداول: {end_time - start_time:.2f} ثانية")

# إنشاء نسخ عامة للاستخدام
gcn_system = AdvancedGNNTTradingSystem("GCN", "gcn_trading_system")
gat_system = AdvancedGNNTTradingSystem("GAT", "gat_trading_system")
graphsage_system = AdvancedGNNTTradingSystem("GRAPHSAGE", "graphsage_trading_system")

def get_gnn_system(model_type: str = "GCN") -> AdvancedGNNTTradingSystem:
    """الحصول على نسخة من نظام GNN"""
    model_type = model_type.upper()
    if model_type == "GCN":
        return gcn_system
    elif model_type == "GAT":
        return gat_system
    elif model_type == "GRAPHSAGE":
        return graphsage_system
    else:
        logger.warning(f"⚠️ نوع نظام GNN غير مدعوم: {model_type}")
        return gcn_system  # العودة إلى الافتراضي