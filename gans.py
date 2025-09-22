# src/ai_models/generative/gans.py
# -*- coding: utf-8 -*-
"""نموذج GAN المتقدم
Advanced Generative Adversarial Network Model
مسؤول عن تدريب واستخدام نموذج GAN متقدم لإنشاء بيانات مالية وهمية"""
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
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import warnings
import pandas as pd # ✅ **إضافة استيراد pandas**
import time # ✅ **إضافة استيراد time**
warnings.filterwarnings('ignore')
from config.model_config import GAN_CONFIG, MODEL_SAVE_PATH
from src.utils.logger import get_logger
logger = get_logger(__name__)
class Generator(nn.Module):
    """مولد GAN المتقدم لإنشاء بيانات مالية وهمية"""
    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.3):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        # شبكة المولد
        self.network = nn.Sequential(
            # طبقة الإدخال
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            # طبقات مخفية
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            # طبقة الإخراج
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()  # إخراج في النطاق [-1, 1]
        )
        self._initialize_weights()
    def _initialize_weights(self):
        """تهيئة الأوزان"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """التقدم للأمام"""
        # ✅ **تسوية المدخلات لأي بعد إضافي**
        if z.dim() > 2:
            z = z.view(z.size(0), -1)
        return self.network(z)
class Discriminator(nn.Module):
    """مميز GAN المتقدم لتمييز البيانات الحقيقية من الوهمية"""
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.3):
        super(Discriminator, self).__init__()
        # شبكة المميز
        self.network = nn.Sequential(
            # طبقة الإدخال
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            # طبقات مخفية
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            # طبقة الإخراج
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # إخراج احتمالية في النطاق [0, 1]
        )
        self._initialize_weights()
    def _initialize_weights(self):
        """تهيئة الأوزان"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """التقدم للأمام"""
        # ✅ **تسوية المدخلات لأي بعد إضافي**
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)
class WassersteinGenerator(nn.Module):
    """مولد Wasserstein GAN المتقدم"""
    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.3):
        super(WassersteinGenerator, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )
        self._initialize_weights()
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """التقدم للأمام"""
        # ✅ **تسوية المدخلات لأي بعد إضافي**
        if z.dim() > 2:
            z = z.view(z.size(0), -1)
        return self.network(z)
class WassersteinDiscriminator(nn.Module):
    """مميز Wasserstein GAN المتقدم"""
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.3):
        super(WassersteinDiscriminator, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
            # لا حاجة لـ Sigmoid في WGAN
        )
        self._initialize_weights()
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """التقدم للأمام"""
        # ✅ **تسوية المدخلات لأي بعد إضافي**
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)
class ConditionalGenerator(nn.Module):
    """مولد GAN مشروط لإنشاء بيانات مالية وهمية مع شروط"""
    def __init__(self, latent_dim: int, condition_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.3):
        super(ConditionalGenerator, self).__init__()
        self.input_layer = nn.Linear(latent_dim + condition_dim, hidden_dim)
        self.network = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )
        self._initialize_weights()
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    def forward(self, z: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        """التقدم للأمام - مع إصلاح عدم تطابق الأبعاد"""
        # ✅ **إصلاح عدم تطابق الأبعاد**
        if z.dim() == 3 and z.size(2) == 1:
            z = z.squeeze(2)  # [batch, seq, 1] -> [batch, seq]
        elif z.dim() > 2:
            z = z.view(z.size(0), -1)  # تسوية الأبعاد
        if conditions.dim() == 3 and conditions.size(2) == 1:
            conditions = conditions.squeeze(2)  # [batch, seq, 1] -> [batch, seq]
        elif conditions.dim() > 2:
            conditions = conditions.view(conditions.size(0), -1)  # تسوية الأبعاد
        # دمج المدخلات الكامنة والشروط
        combined_input = torch.cat([z, conditions], dim=1)
        hidden = self.input_layer(combined_input)
        return self.network(hidden)
class ConditionalDiscriminator(nn.Module):
    """مميز GAN مشروط لتمييز البيانات الحقيقية من الوهمية مع شروط"""
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int, dropout: float = 0.3):
        super(ConditionalDiscriminator, self).__init__()
        self.input_layer = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.network = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self._initialize_weights()
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    def forward(self, x: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        """التقدم للأمام - مع إصلاح عدم تطابق الأبعاد"""
        # ✅ **إصلاح عدم تطابق الأبعاد**
        if x.dim() == 3 and x.size(2) == 1:
            x = x.squeeze(2)  # [batch, seq, 1] -> [batch, seq]
        elif x.dim() > 2:
            x = x.view(x.size(0), -1)  # تسوية الأبعاد
        if conditions.dim() == 3 and conditions.size(2) == 1:
            conditions = conditions.squeeze(2)  # [batch, seq, 1] -> [batch, seq]
        elif conditions.dim() > 2:
            conditions = conditions.view(conditions.size(0), -1)  # تسوية الأبعاد
        # دمج البيانات والشروط
        combined_input = torch.cat([x, conditions], dim=1)
        hidden = self.input_layer(combined_input)
        return self.network(hidden)
class GANTrainer:
    """مدرب GAN المتقدم"""
    def __init__(self, generator: nn.Module, discriminator: nn.Module, config: Dict[str, Any]):
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.device = torch.device(config['device'])
        # نقل النماذج إلى الجهاز
        self.generator.to(self.device)
        self.discriminator.to(self.device)
        # التأكد من وجود 'learning_rate' في التكوين
        learning_rate = config.get('learning_rate') or config.get('lr') or 0.0002
        # المحسنون
        self.g_optimizer = optim.Adam(
            self.generator.parameters(), 
            lr=learning_rate * 0.1,  # ✅ **تقليل معدل التعلم**
            betas=(0.5, 0.999)
        )
        self.d_optimizer = optim.Adam(
            self.discriminator.parameters(), 
            lr=learning_rate * 0.1,  # ✅ **تقليل معدل التعلم**
            betas=(0.5, 0.999)
        )
        # إحصائيات التدريب
        self.g_losses = []
        self.d_losses = []
        self.real_scores = []
        self.fake_scores = []
        # إنشاء مجلد الحفظ
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """تدريب حقبة واحدة"""
        self.generator.train()
        self.discriminator.train()
        total_g_loss = 0.0
        total_d_loss = 0.0
        total_real_score = 0.0
        total_fake_score = 0.0
        num_batches = 0
        for batch_idx, (real_data, _) in enumerate(train_loader):
            batch_size = real_data.size(0)
            real_data = real_data.to(self.device)
            # تدريب المميز
            self.d_optimizer.zero_grad()
            # بيانات حقيقية
            real_labels = torch.ones(batch_size, 1, device=self.device)
            real_output = self.discriminator(real_data)
            real_loss = F.binary_cross_entropy(real_output, real_labels)
            real_score = real_output.mean().item()
            # بيانات وهمية
            latent_dim = self.config['latent_dim']
            noise = torch.randn(batch_size, latent_dim, device=self.device)
            fake_data = self.generator(noise)
            fake_labels = torch.zeros(batch_size, 1, device=self.device)
            fake_output = self.discriminator(fake_data.detach())  # Detach to avoid training G on D's loss
            fake_loss = F.binary_cross_entropy(fake_output, fake_labels)
            fake_score = fake_output.mean().item()
            # خسارة المميز الإجمالية
            d_loss = real_loss + fake_loss
            d_loss.backward()
            self.d_optimizer.step()
            # تدريب المولد
            self.g_optimizer.zero_grad()
            # إنشاء بيانات وهمية جديدة
            noise = torch.randn(batch_size, latent_dim, device=self.device)
            fake_data = self.generator(noise)
            # نريد أن يعتقد المميز أن هذه البيانات حقيقية
            validity = self.discriminator(fake_data)
            g_loss = F.binary_cross_entropy(validity, real_labels)  # Trick D by labeling fake as real
            g_loss.backward()
            self.g_optimizer.step()
            # تحديث الإحصائيات
            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()
            total_real_score += real_score
            total_fake_score += fake_score
            num_batches += 1
            # طباعة التقدم
            if batch_idx % 100 == 0:
                logger.debug(f"  دفعة {batch_idx}/{len(train_loader)}, خسارة G: {g_loss.item():.6f}, خسارة D: {d_loss.item():.6f}")
        avg_g_loss = total_g_loss / num_batches
        avg_d_loss = total_d_loss / num_batches
        avg_real_score = total_real_score / num_batches
        avg_fake_score = total_fake_score / num_batches
        self.g_losses.append(avg_g_loss)
        self.d_losses.append(avg_d_loss)
        self.real_scores.append(avg_real_score)
        self.fake_scores.append(avg_fake_score)
        return avg_g_loss, avg_d_loss
    def train(self, train_loader: DataLoader, epochs: int = 100) -> Dict[str, Any]:
        """التدريب الكامل"""
        try:
            logger.info("🚀 بدء تدريب نموذج GAN المتقدم...")
            start_time = datetime.now()
            # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
            epochs = min(epochs, 50)  # الحد الأقصى 50 حقبة
            for epoch in range(epochs):
                g_loss, d_loss = self.train_epoch(train_loader)
                # طباعة التقدم
                if (epoch + 1) % 10 == 0:  # تقليل تكرار الطباعة
                    logger.info(f"الحقبة {epoch+1}/{epochs} - مولد: {g_loss:.6f}, مميز: {d_loss:.6f}")
            end_time = datetime.now()
            training_time = end_time - start_time
            # حفظ النموذج النهائي
            # ✅ **تصحيح مسار الحفظ**
            self.save_model("final_gan")
            training_results = {
                'epochs': epochs,
                'final_g_loss': g_loss,
                'final_d_loss': d_loss,
                'training_time': str(training_time),
                'g_losses': self.g_losses,
                'd_losses': self.d_losses,
                'real_scores': self.real_scores,
                'fake_scores': self.fake_scores
            }
            logger.info(f"✅ تم الانتهاء من تدريب GAN في {training_time}")
            logger.info(f"   خسارة المولد النهائية: {training_results['final_g_loss']:.4f}")
            logger.info(f"   خسارة المميز النهائية: {training_results['final_d_loss']:.4f}")
            return training_results
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب نموذج GAN: {str(e)}")
            return {}
    def save_model(self, model_name: str = "gan_model"):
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
                'generator_state_dict': self.generator.state_dict(),
                'discriminator_state_dict': self.discriminator.state_dict(),
                'g_optimizer_state_dict': self.g_optimizer.state_dict(),
                'd_optimizer_state_dict': self.d_optimizer.state_dict(),
                'config': self.config,
                'g_losses': self.g_losses,
                'd_losses': self.d_losses,
                'real_scores': self.real_scores,
                'fake_scores': self.fake_scores
            }, model_path)
            logger.info(f"💾 تم حفظ نموذج GAN في: {model_path}")
        except Exception as e:
            # ✅ **الحل: طباعة التتبع الكامل للخطأ**
            logger.error(f"❌ خطأ في حفظ نموذج GAN: {str(e)}", exc_info=True)
    def load_model(self, model_name: str = "gan_model") -> bool:
        """تحميل النموذج"""
        try:
             # ✅ **الحل: التأكد من أن المسار النهائي هو داخل MODEL_SAVE_PATH**
            final_model_path = os.path.join(MODEL_SAVE_PATH, os.path.basename(model_name))
            if os.path.exists(final_model_path):
                checkpoint = torch.load(final_model_path, map_location=self.device)
                self.generator.load_state_dict(checkpoint['generator_state_dict'])
                self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
                self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
                self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
                self.g_losses = checkpoint.get('g_losses', [])
                self.d_losses = checkpoint.get('d_losses', [])
                self.real_scores = checkpoint.get('real_scores', [])
                self.fake_scores = checkpoint.get('fake_scores', [])
                logger.info(f"✅ تم تحميل نموذج GAN من: {final_model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف النموذج غير موجود: {final_model_path}")
                return False
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج GAN: {str(e)}")
            return False
class WassersteinGANTrainer:
    """مدرب Wasserstein GAN المتقدم"""
    def __init__(self, generator: nn.Module, discriminator: nn.Module, config: Dict[str, Any]):
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.device = torch.device(config['device'])
        # نقل النماذج إلى الجهاز
        self.generator.to(self.device)
        self.discriminator.to(self.device)
        # المحسنون
        self.g_optimizer = optim.RMSprop(self.generator.parameters(), lr=0.00005)
        self.d_optimizer = optim.RMSprop(self.discriminator.parameters(), lr=0.00005)
        # عدد مرات تحديث المميز مقابل المولد
        self.critic_iterations = 5
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """تدريب حقبة واحدة لـ WGAN"""
        self.generator.train()
        self.discriminator.train()
        total_g_loss = 0.0
        total_d_loss = 0.0
        num_batches = 0
        for batch_idx, (real_data, _) in enumerate(train_loader):
            batch_size = real_data.size(0)
            real_data = real_data.to(self.device)
            # تدريب المميز عدة مرات
            for _ in range(self.critic_iterations):
                self.d_optimizer.zero_grad()
                # بيانات حقيقية
                real_output = self.discriminator(real_data)
                real_loss = -torch.mean(real_output)
                # بيانات وهمية
                latent_dim = self.config['latent_dim']
                noise = torch.randn(batch_size, latent_dim, device=self.device)
                fake_data = self.generator(noise)
                fake_output = self.discriminator(fake_data.detach())
                fake_loss = torch.mean(fake_output)
                # خسارة المميز مع معاقبة الانحدار (Gradient Penalty)
                d_loss = real_loss + fake_loss
                d_loss.backward()
                self.d_optimizer.step()
                # قص الأوزان (Weight Clipping)
                for p in self.discriminator.parameters():
                    p.data.clamp_(-0.01, 0.01)
            # تدريب المولد
            self.g_optimizer.zero_grad()
            noise = torch.randn(batch_size, latent_dim, device=self.device)
            fake_data = self.generator(noise)
            fake_output = self.discriminator(fake_data)
            g_loss = -torch.mean(fake_output)  # نريد تقليل خسارة المميز
            g_loss.backward()
            self.g_optimizer.step()
            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()
            num_batches += 1
        avg_g_loss = total_g_loss / num_batches
        avg_d_loss = total_d_loss / num_batches
        return avg_g_loss, avg_d_loss
    def train(self, train_loader: DataLoader, epochs: int = 100) -> Dict[str, Any]:
        """التدريب الكامل لـ WGAN"""
        try:
            logger.info("🚀 بدء تدريب نموذج Wasserstein GAN المتقدم...")
            start_time = datetime.now()
            # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
            epochs = min(epochs, 50)  # الحد الأقصى 50 حقبة
            for epoch in range(epochs):
                g_loss, d_loss = self.train_epoch(train_loader)
                # طباعة التقدم
                if (epoch + 1) % 10 == 0:
                    logger.info(f"الحقبة {epoch+1}/{epochs} - مولد: {g_loss:.6f}, مميز: {d_loss:.6f}")
            end_time = datetime.now()
            training_time = end_time - start_time
            # حفظ النموذج النهائي
            # ✅ **تصحيح مسار الحفظ**
            self.save_model("final_wgan")
            training_results = {
                'epochs': epochs,
                'final_g_loss': g_loss,
                'final_d_loss': d_loss,
                'training_time': str(training_time)
            }
            logger.info(f"✅ تم الانتهاء من تدريب Wasserstein GAN في {training_time}")
            return training_results
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب نموذج Wasserstein GAN: {str(e)}")
            return {}
    def save_model(self, model_name: str = "wgan_model"):
        """حفظ نموذج WGAN"""
        try:
            # ✅ **الحل: التأكد من أن model_name لا يحتوي على المسار الكامل**
            if not model_name.endswith('.pth'):
                filename = f"{model_name}.pth"
            else:
                filename = os.path.basename(model_name)
            # ✅ **الحل: التأكد من أن المسار النهائي هو داخل MODEL_SAVE_PATH**
            model_path = os.path.join(MODEL_SAVE_PATH, filename)
            torch.save({
                'generator_state_dict': self.generator.state_dict(),
                'discriminator_state_dict': self.discriminator.state_dict(),
                'g_optimizer_state_dict': self.g_optimizer.state_dict(),
                'd_optimizer_state_dict': self.d_optimizer.state_dict(),
                'config': self.config
            }, model_path)
            logger.info(f"💾 تم حفظ نموذج Wasserstein GAN في: {model_path}")
        except Exception as e:
            # ✅ **الحل: طباعة التتبع الكامل للخطأ**
            logger.error(f"❌ خطأ في حفظ نموذج Wasserstein GAN: {str(e)}", exc_info=True)
    def load_model(self, model_name: str = "wgan_model") -> bool:
        """تحميل نموذج WGAN"""
        try:
             # ✅ **الحل: التأكد من أن المسار النهائي هو داخل MODEL_SAVE_PATH**
            final_model_path = os.path.join(MODEL_SAVE_PATH, os.path.basename(model_name))
            if os.path.exists(final_model_path):
                checkpoint = torch.load(final_model_path, map_location=self.device)
                self.generator.load_state_dict(checkpoint['generator_state_dict'])
                self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
                self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
                self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
                logger.info(f"✅ تم تحميل نموذج Wasserstein GAN من: {final_model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف نموذج Wasserstein GAN غير موجود: {final_model_path}")
                return False
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج Wasserstein GAN: {str(e)}")
            return False
class ConditionalGANTrainer:
    """مدرب GAN المشروط المتقدم"""
    def __init__(self, generator: nn.Module, discriminator: nn.Module, config: Dict[str, Any]):
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.device = torch.device(config['device'])
        # نقل النماذج إلى الجهاز
        self.generator.to(self.device)
        self.discriminator.to(self.device)
        # التأكد من وجود 'learning_rate' في التكوين
        learning_rate = config.get('learning_rate') or config.get('lr') or 0.0002
        # المحسنون
        self.g_optimizer = optim.Adam(
            self.generator.parameters(), 
            lr=learning_rate * 0.1,  # ✅ **تقليل معدل التعلم**
            betas=(0.5, 0.999)
        )
        self.d_optimizer = optim.Adam(
            self.discriminator.parameters(), 
            lr=learning_rate * 0.1,  # ✅ **تقليل معدل التعلم**
            betas=(0.5, 0.999)
        )
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """تدريب حقبة واحدة لـ Conditional GAN"""
        self.generator.train()
        self.discriminator.train()
        total_g_loss = 0.0
        total_d_loss = 0.0
        num_batches = 0
        for batch_idx, (real_data, conditions) in enumerate(train_loader):
            batch_size = real_data.size(0)
            real_data = real_data.to(self.device)
            conditions = conditions.to(self.device)
            # تدريب المميز
            self.d_optimizer.zero_grad()
            # بيانات حقيقية
            real_labels = torch.ones(batch_size, 1, device=self.device)
            real_output = self.discriminator(real_data, conditions)
            real_loss = F.binary_cross_entropy(real_output, real_labels)
            # بيانات وهمية
            latent_dim = self.config['latent_dim']
            noise = torch.randn(batch_size, latent_dim, device=self.device)
            fake_data = self.generator(noise, conditions)
            fake_labels = torch.zeros(batch_size, 1, device=self.device)
            fake_output = self.discriminator(fake_data.detach(), conditions)
            fake_loss = F.binary_cross_entropy(fake_output, fake_labels)
            # خسارة المميز الإجمالية
            d_loss = real_loss + fake_loss
            d_loss.backward()
            self.d_optimizer.step()
            # تدريب المولد
            self.g_optimizer.zero_grad()
            # إنشاء بيانات وهمية جديدة
            noise = torch.randn(batch_size, latent_dim, device=self.device)
            fake_data = self.generator(noise, conditions)
            # نريد أن يعتقد المميز أن هذه البيانات حقيقية
            validity = self.discriminator(fake_data, conditions)
            g_loss = F.binary_cross_entropy(validity, real_labels)  # Trick D by labeling fake as real
            g_loss.backward()
            self.g_optimizer.step()
            total_g_loss += g_loss.item()
            total_d_loss += d_loss.item()
            num_batches += 1
        avg_g_loss = total_g_loss / num_batches
        avg_d_loss = total_d_loss / num_batches
        return avg_g_loss, avg_d_loss
    def train(self, train_loader: DataLoader, epochs: int = 100) -> Dict[str, Any]:
        """التدريب الكامل لـ Conditional GAN"""
        try:
            logger.info("🚀 بدء تدريب نموذج Conditional GAN المتقدم...")
            start_time = datetime.now()
            # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
            epochs = min(epochs, 50)  # الحد الأقصى 50 حقبة
            for epoch in range(epochs):
                g_loss, d_loss = self.train_epoch(train_loader)
                # طباعة التقدم
                if (epoch + 1) % 10 == 0:
                    logger.info(f"الحقبة {epoch+1}/{epochs} - مولد: {g_loss:.6f}, مميز: {d_loss:.6f}")
            end_time = datetime.now()
            training_time = end_time - start_time
            # حفظ النموذج النهائي
            # ✅ **تصحيح مسار الحفظ**
            self.save_model("final_conditional_gan")
            training_results = {
                'epochs': epochs,
                'final_g_loss': g_loss,
                'final_d_loss': d_loss,
                'training_time': str(training_time)
            }
            logger.info(f"✅ تم الانتهاء من تدريب Conditional GAN في {training_time}")
            return training_results
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب نموذج Conditional GAN: {str(e)}")
            return {}
    def save_model(self, model_name: str = "conditional_gan_model"):
        """حفظ نموذج Conditional GAN"""
        try:
            # ✅ **الحل: التأكد من أن model_name لا يحتوي على المسار الكامل**
            if not model_name.endswith('.pth'):
                filename = f"{model_name}.pth"
            else:
                filename = os.path.basename(model_name)
            # ✅ **الحل: التأكد من أن المسار النهائي هو داخل MODEL_SAVE_PATH**
            model_path = os.path.join(MODEL_SAVE_PATH, filename)
            torch.save({
                'generator_state_dict': self.generator.state_dict(),
                'discriminator_state_dict': self.discriminator.state_dict(),
                'g_optimizer_state_dict': self.g_optimizer.state_dict(),
                'd_optimizer_state_dict': self.d_optimizer.state_dict(),
                'config': self.config
            }, model_path)
            logger.info(f"💾 تم حفظ نموذج Conditional GAN في: {model_path}")
        except Exception as e:
            # ✅ **الحل: طباعة التتبع الكامل للخطأ**
            logger.error(f"❌ خطأ في حفظ نموذج Conditional GAN: {str(e)}", exc_info=True)
    def load_model(self, model_name: str = "conditional_gan_model") -> bool:
        """تحميل نموذج Conditional GAN"""
        try:
             # ✅ **الحل: التأكد من أن المسار النهائي هو داخل MODEL_SAVE_PATH**
            final_model_path = os.path.join(MODEL_SAVE_PATH, os.path.basename(model_name))
            if os.path.exists(final_model_path):
                checkpoint = torch.load(final_model_path, map_location=self.device)
                self.generator.load_state_dict(checkpoint['generator_state_dict'])
                self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
                self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
                self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
                logger.info(f"✅ تم تحميل نموذج Conditional GAN من: {final_model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف نموذج Conditional GAN غير موجود: {final_model_path}")
                return False
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج Conditional GAN: {str(e)}")
            return False
class AdvancedGANSystem:
    """نظام GAN المتقدم لإنشاء بيانات مالية وهمية"""
    def __init__(self, gan_type: str = "GAN", model_name: str = "advanced_gan"):
        self.gan_type = gan_type.upper()
        self.model_name = model_name
        self.generator = None
        self.discriminator = None
        self.trainer = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_results = {}
        # إنشاء مجلد الحفظ
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    def build_models(self, input_dim: int, latent_dim: int = 100, condition_dim: int = 10) -> Tuple[nn.Module, nn.Module]:
        """بناء نماذج GAN"""
        try:
            config = GAN_CONFIG.copy()
            config['input_dim'] = input_dim
            config['latent_dim'] = latent_dim
            config['condition_dim'] = condition_dim
            # التأكد من وجود 'learning_rate' في التكوين
            if 'learning_rate' not in config and 'lr' in config:
                config['learning_rate'] = config['lr']
            elif 'learning_rate' not in config:
                config['learning_rate'] = 0.001  # قيمة افتراضية
            # ✅ **تقليل حجم الطبقات المخفية لتقليل استهلاك الذاكرة**
            config['generator_hidden_dim'] = min(config.get('generator_hidden_dim', 256), 128)  # تقليل من 256 إلى 128
            config['discriminator_hidden_dim'] = min(config.get('discriminator_hidden_dim', 256), 128)  # تقليل من 256 إلى 128
            # إنشاء النماذج
            if self.gan_type == "GAN":
                generator = Generator(latent_dim, config['generator_hidden_dim'], input_dim, dropout=0.3)
                discriminator = Discriminator(input_dim, config['discriminator_hidden_dim'], dropout=0.3)
            elif self.gan_type == "WGAN":
                generator = WassersteinGenerator(latent_dim, config['generator_hidden_dim'], input_dim, dropout=0.3)
                discriminator = WassersteinDiscriminator(input_dim, config['discriminator_hidden_dim'], dropout=0.3)
            elif self.gan_type == "CONDITIONAL":
                generator = ConditionalGenerator(latent_dim, condition_dim, config['generator_hidden_dim'], input_dim, dropout=0.3)
                discriminator = ConditionalDiscriminator(input_dim, condition_dim, config['discriminator_hidden_dim'], dropout=0.3)
            else:
                raise ValueError(f"نوع GAN غير مدعوم: {self.gan_type}")
            self.generator = generator
            self.discriminator = discriminator
            # إنشاء المدرب
            if self.gan_type == "GAN":
                trainer = GANTrainer(self.generator, self.discriminator, config)
            elif self.gan_type == "WGAN":
                trainer = WassersteinGANTrainer(self.generator, self.discriminator, config)
            elif self.gan_type == "CONDITIONAL":
                trainer = ConditionalGANTrainer(self.generator, self.discriminator, config)
            else:
                raise ValueError(f"نوع GAN غير مدعوم: {self.gan_type}")
            self.trainer = trainer
            logger.info(f"✅ تم بناء نماذج {self.gan_type} بنجاح")
            return generator, discriminator
        except Exception as e:
            logger.error(f"❌ خطأ في بناء نماذج {self.gan_type}: {str(e)}")
            return None, None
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
    def train(self, data: np.ndarray, epochs: int = 100, batch_size: int = 64) -> bool:
        """تدريب نظام GAN المتقدم"""
        try:
            logger.info(f"🚀 بدء تدريب نظام {self.gan_type} المتقدم...")
            start_time = time.time()
            # تحضير البيانات
            X, y = self.prepare_trading_data(data)
            if X is None or y is None:
                return False
            # ✅ **تطبيع البيانات**
            if not hasattr(self.scaler, 'scale_'):
                X_scaled = self.scaler.fit_transform(X)
            else:
                X_scaled = self.scaler.transform(X)
            # تقسيم البيانات إلى تدريب وتحقق
            split_idx = int(0.8 * len(X_scaled))
            if split_idx == 0:
                split_idx = 1
            X_train = X_scaled[:split_idx]
            X_val = X_scaled[split_idx:] if split_idx < len(X_scaled) else X_scaled[:1]
            # ✅ **تقليل حجم الدُفعات**
            batch_size = min(batch_size, 32)  # الحد الأقصى 32
            # إنشاء DataLoaders
            train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(X_train))  # استخدام X كهدف أيضاً لـ GAN
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=False)
            # بناء النماذج إذا لم تكن موجودة
            if self.generator is None or self.discriminator is None:
                input_dim = X_scaled.shape[1]
                latent_dim = GAN_CONFIG['latent_dim']
                condition_dim = GAN_CONFIG['condition_dim'] if 'condition_dim' in GAN_CONFIG else 10
                self.build_models(input_dim, latent_dim, condition_dim)
                if self.generator is None or self.discriminator is None:
                    return False
            # التدريب
            # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
            training_results = self.trainer.train(train_loader, epochs=min(epochs, 50))
            if training_results:
                self.is_trained = True
                self.training_results = training_results
                logger.info(f"✅ تم الانتهاء من تدريب نظام {self.gan_type} المتقدم")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب نظام {self.gan_type} المتقدم: {end_time - start_time:.2f} ثانية")
                return True
            else:
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب نظام {self.gan_type} المتقدم: {end_time - start_time:.2f} ثانية")
                return False
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب نظام {self.gan_type} المتقدم: {str(e)}")
             return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت تدريب نظام {self.gan_type} المتقدم: {end_time - start_time:.2f} ثانية")
    def generate_synthetic_data(self, num_samples: int = 1000, conditions: Optional[np.ndarray] = None) -> np.ndarray:
        """إنشاء بيانات وهمية"""
        try:
            if not self.is_trained or self.generator is None:
                logger.warning("⚠️ النظام غير مدرب")
                return np.array([])
            self.generator.eval()
            # إنشاء مدخلات كامنة
            latent_dim = GAN_CONFIG['latent_dim']
            noise = torch.randn(num_samples, latent_dim, device=self.trainer.device)
            with torch.no_grad():
                if self.gan_type == "CONDITIONAL" and conditions is not None:
                    # للـ Conditional GAN
                    conditions_tensor = torch.FloatTensor(conditions).to(self.trainer.device)
                    fake_data = self.generator(noise, conditions_tensor)
                else:
                    # للـ GAN العادية
                    fake_data = self.generator(noise)
                # تحويل إلى numpy وعكس التطبيع
                fake_data_np = fake_data.cpu().numpy()
                fake_data_original = self.scaler.inverse_transform(fake_data_np)
            return fake_data_original
        except Exception as e:
             logger.error(f"❌ خطأ في إنشاء بيانات وهمية: {str(e)}")
             return np.array([])
    def save_model(self, model_name: str = "advanced_gan_system") -> bool:
        """حفظ النظام"""
        try:
            if self.trainer is None:
                logger.error("❌ المدرب غير مهيأ")
                return False
            # حفظ النموذج
            # ✅ **تصحيح مسار الحفظ لتجنب التكرار**
            model_save_path = f"{model_name}_model" # Just the base name
            self.trainer.save_model(model_save_path)
            # حفظ المقياس
            scaler_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_scaler.pkl")
            import joblib
            joblib.dump(self.scaler, scaler_path)
            logger.info(f"💾 تم حفظ نظام {self.gan_type} المتقدم")
            return True
        except Exception as e:
             logger.error(f"❌ خطأ في حفظ نظام {self.gan_type} المتقدم: {str(e)}")
             return False
    def load_model(self, model_name: str = "advanced_gan_system") -> bool:
        """تحميل النظام"""
        try:
            # تحميل النموذج
            # ✅ **تصحيح مسار الحفظ لتجنب التكرار**
            model_load_path = f"{model_name}_model" # Just the base name
            load_success = self.trainer.load_model(model_load_path)
            if load_success:
                # تحميل المقياس
                scaler_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_scaler.pkl")
                if os.path.exists(scaler_path):
                    import joblib
                    self.scaler = joblib.load(scaler_path)
                self.is_trained = True
                logger.info(f"✅ تم تحميل نظام {self.gan_type} المتقدم")
                return load_success
        except Exception as e:
             logger.error(f"❌ خطأ في تحميل نظام {self.gan_type} المتقدم: {str(e)}")
             return False
    # ✅ **إضافة دالة train_from_backtest_trades مع الإصلاحات**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب نظام GAN على بيانات الصفقات من الاختبار الخلفي الأخير - مع تحسين الأداء.
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info(f"🤖🔄 جاري التدريب الدوري لنظام {self.gan_type} على بيانات الصفقات...")
            start_time = time.time()
            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب نظام GAN")
                return False
            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False
            # 1. استخراج الميزات (Features) من الصفقات والبيانات التاريخية
            features_list = []
            # ✅ **أخذ عينة من البيانات لتقليل وقت التدريب**
            max_samples = min(len(trades_list), 10000)  # الحد الأقصى 10000 صفقة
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
                except Exception as e:
                     logger.warning(f"⚠️ خطأ في معالجة صفقة للتدريب: {e}")
                     continue # تجاهل الصفقات المعطوبة
            if not features_list:
                 logger.warning("⚠️ لم يتم استخراج ميزات صالحة من بيانات الصفقات لـ GAN")
                 return False
            X = np.array(features_list)
            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب GAN من الصفقات")
            # ✅ **تطبيع البيانات**
            if not hasattr(self.scaler, 'scale_'):
                X_scaled = self.scaler.fit_transform(X)
            else:
                X_scaled = self.scaler.transform(X)
            # 2. تحضير البيانات للتسلسل الزمني (sequences)
            # ✅ **تقليل طول التسلسل لتقليل وقت التدريب**
            sequence_length = min(GAN_CONFIG.get('sequence_length', 30), 30)  # تقليل طول التسلسل
            # تحضير البيانات كتسلسلات
            sequences = []
            # ✅ **أخذ عينة من التسلسلات لتقليل وقت التدريب**
            max_sequences = min(len(X_scaled), 5000)  # الحد الأقصى 5000 تسلسل
            for i in range(sequence_length, min(len(X_scaled), max_sequences + sequence_length)):
                seq = X_scaled[i-sequence_length:i]
                sequences.append(seq)
            if not sequences:
                 logger.error("❌ فشل في تحضير تسلسلات البيانات لتدريب GAN")
                 return False
            sequences_array = np.array(sequences, dtype=np.float32)
            logger.info(f"📊 تم تحضير {len(sequences_array)} تسلسل لتدريب GAN")
            # 3. بناء النماذج إذا لم تكن موجودة
            # ✅ **تقليل الأبعاد لتقليل استهلاك الذاكرة**
            sequence_length = sequences_array.shape[1]  # طول التسلسل (30)
            feature_dim = sequences_array.shape[2]      # عدد الميزات لكل نقطة زمنية (7)
            flattened_input_dim = sequence_length * feature_dim  # الحجم المسطح الإجمالي (210)

            latent_dim = min(GAN_CONFIG['latent_dim'], 50)  # تقليل البعد الكامن
            # ✅ **لـ Conditional GAN، يجب أن يكون حجم الشرط مساوياً لحجم العينة (feature_dim) وليس التسلسل المسطح**
            condition_dim_for_build = feature_dim if self.gan_type == "CONDITIONAL" else min(GAN_CONFIG.get('condition_dim', 10), 5)

            self.build_models(flattened_input_dim, latent_dim, condition_dim_for_build)
            if self.generator is None or self.discriminator is None:
                logger.error("❌ فشل في بناء نماذج GAN لتدريبها")
                return False
            # 5. إنشاء المدرب إذا لم يكن موجوداً
            if self.trainer is None:
                config = GAN_CONFIG.copy()
                config['input_dim'] = flattened_input_dim
                config['latent_dim'] = latent_dim
                config['condition_dim'] = condition_dim_for_build
                # ✅ **تقليل حجم الطبقات المخفية**
                config['generator_hidden_dim'] = min(config.get('generator_hidden_dim', 128), 128)  # تقليل حجم الطبقات
                config['discriminator_hidden_dim'] = min(config.get('discriminator_hidden_dim', 128), 128)  # تقليل حجم الطبقات
                if self.gan_type == "GAN":
                    trainer = GANTrainer(self.generator, self.discriminator, config)
                elif self.gan_type == "WGAN":
                    trainer = WassersteinGANTrainer(self.generator, self.discriminator, config)
                elif self.gan_type == "CONDITIONAL":
                    trainer = ConditionalGANTrainer(self.generator, self.discriminator, config)
                else:
                    raise ValueError(f"نوع GAN غير مدعوم: {self.gan_type}")
                self.trainer = trainer
            # 6. إنشاء DataLoader مع حجم دُفعات مناسب
            # ✅ **تقليل حجم الدُفعات لتقليل استهلاك الذاكرة**
            batch_size = min(GAN_CONFIG.get('batch_size', 32), 32)  # الحد الأقصى 32
            # للـ Conditional GAN، نحتاج إلى شروط (يمكن استخدام مؤشرات فنية بسيطة كشروط)
            if self.gan_type == "CONDITIONAL":
                # إنشاء شروط بسيطة (مثلاً المتوسط المتحرك)
                conditions = []
                for seq in sequences_array:
                    # استخدام القيمة الأخيرة من التسلسل كشرط
                    condition = seq[-1]  # يمكن تعديل هذا لاستخدام مؤشرات مختلفة
                    conditions.append(condition)
                conditions_array = np.array(conditions, dtype=np.float32)
                # ✅ **تسوية التسلسلات للـ Conditional GAN**
                flattened_sequences = sequences_array.reshape(sequences_array.shape[0], -1)  # [N, 30*features]
                dataset = TensorDataset(
                    torch.FloatTensor(flattened_sequences), 
                    torch.FloatTensor(conditions_array)
                )
            else:
                # ✅ **تسوية التسلسلات للـ GAN العادية**
                flattened_sequences = sequences_array.reshape(sequences_array.shape[0], -1)  # [N, 30*features]
                dataset = TensorDataset(
                    torch.FloatTensor(flattened_sequences), 
                    torch.FloatTensor(flattened_sequences)  # استخدام نفس البيانات المسطحة كأهداف
                )
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=False)
            # 7. تدريب النموذج
            # ✅ **تقليل عدد الحقب لتقليل وقت التدريب**
            training_results = self.trainer.train(dataloader, epochs=3)  # تقليل الحقب لتسريع التدريب
            if training_results:
                self.is_trained = True
                self.training_results = training_results
                # حفظ النموذج المُدرّب
                # ✅ **تصحيح مسار الحفظ لتجنب التكرار**
                model_save_path = f"{self.model_name}_trained_from_trades" # Just the base name
                save_success = self.save_model(model_save_path)
                if save_success:
                    logger.info("💾 تم حفظ نموذج GAN المُدرّب")
                else:
                    logger.warning("⚠️ فشل في حفظ نموذج GAN المُدرّب")
                logger.info("✅ تم تدريب نظام GAN بنجاح من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب GAN الدوري: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تدريب نظام GAN من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب GAN الدوري: {end_time - start_time:.2f} ثانية")
                return False
        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لنظام GAN: {str(e)}", exc_info=True)
             return False
        finally:
            end_time = time.time()
            logger.info(f"⏱️ وقت train_from_backtest_trades لنظام GAN: {end_time - start_time:.2f} ثانية")
# إنشاء نسخ عامة للاستخدام
gan_system = AdvancedGANSystem("GAN", "gan_system")
wgan_system = AdvancedGANSystem("WGAN", "wgan_system")
conditional_gan_system = AdvancedGANSystem("CONDITIONAL", "conditional_gan_system")
def get_gan_system(gan_type: str = "GAN") -> AdvancedGANSystem:
    """الحصول على نسخة من نظام GAN"""
    gan_type = gan_type.upper()
    if gan_type == "GAN":
        return gan_system
    elif gan_type == "WGAN":
        return wgan_system
    elif gan_type == "CONDITIONAL":
        return conditional_gan_system
    else:
        logger.warning(f"نوع نظام GAN غير مدعوم: {gan_type}، سيتم استخدام GAN")
        return gan_system