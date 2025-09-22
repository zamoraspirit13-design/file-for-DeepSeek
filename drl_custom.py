# src/ai_models/reinforcement_learning/drl_custom.py
# -*- coding: utf-8 -*-

"""
نموذج تعلم تعزيز مخصص
Custom Deep Reinforcement Learning Model
مسؤول عن تدريب واستخدام نموذج تعلم تعزيز متقدم
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
import os
import json
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
import pandas as pd
import time
warnings.filterwarnings('ignore')

from config.model_config import DRL_CONFIG, MODEL_SAVE_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

class DRLActorCritic(nn.Module):
    """شبكة Actor-Critic لنموذج DRL"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 256, action_dim: int = 3, dropout: float = 0.2):
        super(DRLActorCritic, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        
        # طبقة الإدخال المشتركة
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # طبقة Actor (الإجراء)
        self.actor_layer = nn.Linear(hidden_dim, action_dim)
        
        # طبقة Critic (القيمة)
        self.critic_layer = nn.Linear(hidden_dim, 1)
        
        # تهيئة الأوزان
        self._initialize_weights()
    
    def _initialize_weights(self):
        """تهيئة الأوزان"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """التقدم للأمام"""
        # التأكد من أن الإدخال مصفوفة ثنائية الأبعاد [batch_size, features]
        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() > 2:
            x = x.view(x.size(0), -1)
            
        shared_features = self.shared_layers(x)
        
        # Actor (الإجراء)
        actor_output = self.actor_layer(shared_features)
        action_probs = F.softmax(actor_output, dim=-1)
        
        # Critic (القيمة)
        state_value = self.critic_layer(shared_features)
        
        return action_probs, state_value

class CustomDRLAgent:
    """وكيل DRL مخصص"""
    
    def __init__(self, input_dim: int, lr: float = 0.001, gamma: float = 0.99, gae_lambda: float = 0.95):
        self.input_dim = input_dim
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = torch.device(DRL_CONFIG['device'])
        
        # إنشاء الشبكة
        self.network = DRLActorCritic(
            input_dim=input_dim,
            hidden_dim=DRL_CONFIG['hidden_dim'],
            action_dim=3,  # BUY, SELL, HOLD
            dropout=DRL_CONFIG.get('dropout', 0.2)  # ✅ إضافة قيمة افتراضية
        )
        self.network.to(self.device)
        
        # المحسن
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, weight_decay=1e-5)
        
        # ذاكرة التدريب
        self.memory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'log_probs': [],
            'values': [],
            'dones': []
        }
        
        # إحصائيات التدريب
        self.training_history = []
        self.episode_rewards = []
    
    def get_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """الحصول على إجراء"""
        try:
            # التأكد من أن الحالة مصفوفة ثنائية الأبعاد
            if state.ndim == 1:
                state = state.reshape(1, -1)
            elif state.ndim > 2:
                state = state.reshape(state.shape[0], -1)
            
            state_tensor = torch.FloatTensor(state).to(self.device)
            
            # التنبؤ
            action_probs, state_value = self.network(state_tensor)
            action_probs = action_probs.squeeze(0) if action_probs.size(0) == 1 else action_probs
            state_value = state_value.squeeze(0) if state_value.size(0) == 1 else state_value
            
            # اختيار إجراء
            action_dist = Categorical(action_probs)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)
            action = action.item()
            log_prob = log_prob.item()
            state_value = state_value.item()
            
            return action, log_prob, state_value
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على إجراء: {str(e)}")
            # إجراء افتراضي (HOLD)
            return 2, 0.0, 0.0
    
    def store_transition(self, state: np.ndarray, action: int, reward: float, log_prob: float, value: float, done: bool):
        """تخزين انتقال"""
        try:
            self.memory['states'].append(state)
            self.memory['actions'].append(action)
            self.memory['rewards'].append(reward)
            self.memory['log_probs'].append(log_prob)
            self.memory['values'].append(value)
            self.memory['dones'].append(done)
        except Exception as e:
            logger.error(f"❌ خطأ في تخزين الانتقال: {str(e)}")
    
    def compute_returns_and_advantages(self, next_value: float) -> Tuple[List[float], List[float]]:
        """حساب العوائد والمزايا"""
        try:
            returns = []
            advantages = []
            
            # حساب العوائد باستخدام GAE
            gae = 0
            values = self.memory['values'] + [next_value]
            rewards = self.memory['rewards']
            dones = self.memory['dones']
            
            for step in reversed(range(len(rewards))):
                if step == len(rewards) - 1:
                    next_non_terminal = 1.0 - float(dones[step])
                    next_values = next_value
                else:
                    next_non_terminal = 1.0 - float(dones[step])
                    next_values = values[step + 1]
                
                delta = rewards[step] + self.gamma * next_values * next_non_terminal - values[step]
                gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
                returns.insert(0, gae + values[step])
                advantages.insert(0, gae)
            
            return returns, advantages
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب العوائد والمزايا: {str(e)}")
            return [], []
    
    def update(self, states: torch.Tensor, actions: torch.Tensor, returns: torch.Tensor, 
               old_log_probs: torch.Tensor, advantages: torch.Tensor) -> Dict[str, float]:
        """تحديث الوكيل"""
        try:
            # التأكد من أن المدخلات على الجهاز الصحيح
            states = states.to(self.device)
            actions = actions.to(self.device)
            returns = returns.to(self.device)
            old_log_probs = old_log_probs.to(self.device)
            advantages = advantages.to(self.device)
            
            # التنبؤ
            action_probs, state_values = self.network(states)
            action_dist = Categorical(action_probs)
            
            # حساب log probs الحاليين
            log_probs = action_dist.log_prob(actions)
            
            # حساب نسبة الأهمية (importance ratio)
            ratio = torch.exp(log_probs - old_log_probs)
            
            # حساب PPO loss
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            
            # حساب critic loss
            critic_loss = F.mse_loss(state_values.squeeze(), returns)
            
            # حساب entropy bonus
            entropy_bonus = action_dist.entropy().mean()
            
            # الخسارة الكلية
            total_loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy_bonus
            
            # انتشار الخلفية
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
            self.optimizer.step()
            
            update_info = {
                'actor_loss': actor_loss.item(),
                'critic_loss': critic_loss.item(),
                'entropy': entropy_bonus.item(),
                'total_loss': total_loss.item()
            }
            
            return update_info
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث الوكيل: {str(e)}")
            return {}
    
    def update_from_data(self, X: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        """تحديث النموذج من البيانات مباشرة - للتغلب على مشكلة المعلمات المفقودة"""
        try:
            # نقل البيانات إلى الجهاز
            X = X.to(self.device)
            y = y.to(self.device)
            
            # التنبؤ
            action_probs, state_values = self.network(X)
            
            # حساب الخسارة
            action_dist = Categorical(action_probs)
            log_probs = action_dist.log_prob(y)
            
            # حساب الخسارة
            actor_loss = -log_probs.mean()
            critic_loss = F.mse_loss(state_values.squeeze(), torch.zeros_like(state_values.squeeze()))
            
            # الخسارة الكلية
            total_loss = actor_loss + 0.5 * critic_loss
            
            # انتشار الخلفية
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
            self.optimizer.step()
            
            update_info = {
                'actor_loss': actor_loss.item(),
                'critic_loss': critic_loss.item(),
                'total_loss': total_loss.item()
            }
            
            return update_info
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث النموذج من البيانات: {str(e)}")
            return {}

class AdvancedDRLTradingSystem:
    """نظام DRL المتقدم للتداول"""
    
    def __init__(self, input_dim: int = 500, model_name: str = "advanced_drl_trading"):
        self.input_dim = input_dim
        self.model_name = model_name
        self.agent = None
        self.is_trained = False
        self.training_results = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # إنشاء مجلد الحفظ
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    
    def build_model(self, input_dim: Optional[int] = None) -> bool:
        """بناء النموذج"""
        try:
            if input_dim is not None:
                self.input_dim = input_dim
            
            # تحديث التكوين
            config = DRL_CONFIG.copy()
            config['input_dim'] = self.input_dim
            
            # إنشاء الوكيل
            self.agent = CustomDRLAgent(
                input_dim=self.input_dim,
                lr=config['learning_rate'],
                gamma=config['gamma'],
                gae_lambda=config['gae_lambda']
            )
            
            logger.info("🏗️ تم بناء نموذج DRL المخصص")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في بناء نموذج DRL: {str(e)}")
            return False
    
    def prepare_data(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """تحضير البيانات"""
        try:
            # افتراض أن العمود الأخير هو الهدف (1 للربح، 0 للخسارة)
            if isinstance(data, pd.DataFrame):
                X = data.drop(data.columns[-1], axis=1).values
                y = data[data.columns[-1]].values
            else:
                X = data[:, :-1]  # جميع الأعمدة ما عدا الأخير
                y = data[:, -1]   # العمود الأخير
            
            # تطبيع البيانات
            if not hasattr(self.scaler, 'scale_'):
                X_scaled = self.scaler.fit_transform(X)
            else:
                X_scaled = self.scaler.transform(X)
            
            # تحويل الهدف إلى أرقام صحيحة
            y = y.astype(int)
            
            return X_scaled, y
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحضير البيانات: {str(e)}")
            return None, None
    
    def train_episode(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """تدريب حقبة واحدة"""
        try:
            if self.agent is None:
                logger.error("❌ الوكيل غير مهيأ")
                return {}
            
            episode_reward = 0
            steps = 0
            
            # اختيار نقاط بيانات عشوائية للحقبة
            indices = np.random.choice(len(X), size=min(1000, len(X)), replace=False)
            
            for idx in indices:
                state = X[idx]
                true_label = y[idx]
                
                # الحصول على إجراء
                action, log_prob, value = self.agent.get_action(state)
                
                # حساب المكافأة (بناءً على دقة الإجراء)
                reward = 1.0 if action == true_label else -0.1
                episode_reward += reward
                
                # تخزين الانتقال
                done = (steps == len(indices) - 1)
                self.agent.store_transition(state, action, reward, log_prob, value, done)
                
                steps += 1
                
                # تحديث الوكيل دورياً
                if len(self.agent.memory['states']) >= 64:
                    # حساب العوائد والمزايا
                    next_value = value  # قيمة الحالة التالية
                    returns, advantages = self.agent.compute_returns_and_advantages(next_value)
                    
                    if returns and advantages:
                        # تحويل إلى tensors
                        states_tensor = torch.FloatTensor(np.array(self.agent.memory['states']))
                        actions_tensor = torch.LongTensor(np.array(self.agent.memory['actions']))
                        returns_tensor = torch.FloatTensor(np.array(returns))
                        log_probs_tensor = torch.FloatTensor(np.array(self.agent.memory['log_probs']))
                        advantages_tensor = torch.FloatTensor(np.array(advantages))
                        
                        # تحديث الوكيل
                        update_info = self.agent.update(
                            states_tensor, actions_tensor, returns_tensor,
                            log_probs_tensor, advantages_tensor
                        )
                        
                        if update_info:
                            self.agent.training_history.append(update_info)
                    
                    # مسح الذاكرة
                    self.agent.memory = {
                        'states': [],
                        'actions': [],
                        'rewards': [],
                        'log_probs': [],
                        'values': [],
                        'dones': []
                    }
            
            self.agent.episode_rewards.append(episode_reward)
            
            episode_info = {
                'reward': episode_reward,
                'steps': steps,
                'accuracy': np.mean(np.array(self.agent.memory['actions']) == np.array([y[i] for i in indices])) if self.agent.memory['actions'] else 0.0
            }
            
            return episode_info
            
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب الحقبة: {str(e)}")
            return {}
    
    def train(self, X: np.ndarray, y: np.ndarray, episodes: int = 100) -> Dict[str, Any]:
        """التدريب الكامل"""
        try:
            logger.info("🚀 بدء تدريب نظام DRL المخصص...")
            start_time = time.time()
            
            # التأكد من أن النموذج مهيأ
            if self.agent is None:
                input_dim = X.shape[1] if len(X) > 0 else self.input_dim
                self.build_model(input_dim=input_dim)
                
            if self.agent is None:
                logger.error("❌ فشل في بناء نموذج DRL")
                return {}
            
            # التدريب
            for episode in range(episodes):
                episode_info = self.train_episode(X, y)
                
                if episode_info:
                    if (episode + 1) % 10 == 0:
                        logger.info(f"الحقبة {episode+1}/{episodes} - مكافأة: {episode_info['reward']:.2f}, دقة: {episode_info['accuracy']:.4f}")
            
            end_time = time.time()
            training_time = end_time - start_time
            
            # حفظ النموذج
            self.save_model("final_drl")
            
            training_results = {
                'episodes': episodes,
                'final_reward': self.agent.episode_rewards[-1] if self.agent.episode_rewards else 0.0,
                'avg_reward': np.mean(self.agent.episode_rewards) if self.agent.episode_rewards else 0.0,
                'training_time': training_time,
                'episode_rewards': self.agent.episode_rewards,
                'training_history': self.agent.training_history
            }
            
            self.training_results = training_results
            self.is_trained = True
            
            logger.info("✅ تم الانتهاء من تدريب نظام DRL المخصص")
            logger.info(f"   الوقت المستغرق: {training_time:.2f} ثانية")
            
            return training_results
            
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب نظام DRL: {str(e)}")
             return {}
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت تدريب نموذج DRL: {end_time - start_time:.2f} ثانية")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """التنبؤ"""
        try:
            if not self.is_trained or self.agent is None:
                logger.warning("⚠️ النظام غير مدرب")
                return np.array([])
            
            predictions = []
            
            for state in X:
                action, _, _ = self.agent.get_action(state)
                predictions.append(action)
            
            return np.array(predictions)
            
        except Exception as e:
             logger.error(f"❌ خطأ في التنبؤ بنظام DRL: {str(e)}")
             return np.array([])
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """تقييم النموذج"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ النظام غير مدرب")
                return {}
            
            # التنبؤ
            y_pred = self.predict(X)
            if len(y_pred) == 0:
                return {}
            
            # حساب المقاييس
            accuracy = accuracy_score(y, y_pred)
            precision = precision_score(y, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y, y_pred, average='weighted', zero_division=0)
            
            evaluation_results = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
            
            logger.info(f"📊 نتائج التقييم:")
            logger.info(f"   الدقة: {accuracy:.4f}")
            logger.info(f"   الدقة الدقيقة: {precision:.4f}")
            logger.info(f"   الاسترجاع: {recall:.4f}")
            logger.info(f"   F1-Score: {f1:.4f}")
            
            return evaluation_results
            
        except Exception as e:
             logger.error(f"❌ خطأ في تقييم نظام DRL: {str(e)}")
             return {}
    
    def save_model(self, model_name: str = "drl_model") -> bool:
        """حفظ النموذج"""
        try:
            if self.agent is None or self.agent.network is None:
                logger.error("❌ النظام غير مهيأ لحفظه")
                return False
            
            # ✅ تصحيح مسار الحفظ لتجنب التكرار
            model_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}.pth")
            
            torch.save({
                'model_state_dict': self.agent.network.state_dict(),
                'optimizer_state_dict': self.agent.optimizer.state_dict(),
                'config': DRL_CONFIG,
                'input_dim': self.input_dim,
                'training_results': self.training_results,
                'scaler': self.scaler,
                'label_encoder': self.label_encoder
            }, model_path)
            
            logger.info(f"💾 تم حفظ نموذج DRL في: {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ نموذج DRL: {str(e)}")
            return False
    
    def load_model(self, model_path: str) -> bool:
        """تحميل النموذج"""
        try:
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.agent.device if self.agent else 'cpu')
                
                # إعادة بناء النموذج إذا لزم الأمر
                if self.agent is None:
                    config = checkpoint.get('config', DRL_CONFIG)
                    input_dim = checkpoint.get('input_dim', 500)
                    self.agent = CustomDRLAgent(
                        input_dim=input_dim,
                        lr=config['learning_rate'],
                        gamma=config['gamma'],
                        gae_lambda=config['gae_lambda']
                    )
                
                if self.agent.network is not None:
                    self.agent.network.load_state_dict(checkpoint['model_state_dict'])
                    
                    if 'optimizer_state_dict' in checkpoint:
                        self.agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    
                    self.training_results = checkpoint.get('training_results', {})
                    self.scaler = checkpoint.get('scaler', StandardScaler())
                    self.label_encoder = checkpoint.get('label_encoder', LabelEncoder())
                    self.is_trained = True
                    
                    logger.info(f"✅ تم تحميل نموذج DRL من: {model_path}")
                    return True
                else:
                    logger.error("❌ فشل في إعادة بناء شبكة DRL")
                    return False
            else:
                logger.warning(f"⚠️ ملف النموذج غير موجود: {model_path}")
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج DRL: {str(e)}")
            return False

class AdvancedDRLTradingClassifier:
    """مصنف DRL المتقدم للتداول"""
    
    def __init__(self, model_name: str = "drl_trading_classifier"):
        self.model_name = model_name
        # ✅ التصحيح: استخدام input_dim من DRL_CONFIG
        self.classifier = AdvancedDRLTradingSystem(input_dim=DRL_CONFIG.get('input_dim', 500))
        self.is_trained = False
    
    def prepare_trading_features(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """تحضير ميزات التداول"""
        try:
            # افتراض أن العمود الأخير هو الهدف (1 للربح، 0 للخسارة)
            if isinstance(data, pd.DataFrame):
                X = data.drop(data.columns[-1], axis=1).values
                y = data[data.columns[-1]].values
            else:
                X = data[:, :-1]  # جميع الأعمدة ما عدا الأخير
                y = data[:, -1]   # العمود الأخير
            
            # تحويل الهدف إلى أرقام صحيحة
            y = y.astype(int)
            return X, y
        except Exception as e:
            logger.error(f"❌ خطأ في تحضير ميزات التداول: {str(e)}")
            return None, None
    
    def train(self, X: np.ndarray, y: np.ndarray, optimize: bool = False) -> bool:
        """التدريب"""
        try:
            logger.info("🚀 بدء تدريب مصنف DRL للتداول...")
            
            # التدريب
            training_results = self.classifier.train(X, y, episodes=50)  # Reduced episodes for example
            
            if training_results:
                self.is_trained = True
                logger.info("✅ تم تدريب مصنف DRL للتداول بنجاح")
                return True
            else:
                logger.error("❌ فشل في تدريب مصنف DRL")
                return False
                
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب مصنف DRL: {str(e)}")
             return False
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """التنبؤ"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ المصنف غير مدرب")
                return np.array([])
            
            return self.classifier.predict(X)
            
        except Exception as e:
             logger.error(f"❌ خطأ في التنبؤ بمصنف DRL: {str(e)}")
             return np.array([])
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """تقييم النموذج"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ المصنف غير مدرب")
                return {}
            
            return self.classifier.evaluate(X, y)
            
        except Exception as e:
             logger.error(f"❌ خطأ في تقييم مصنف DRL: {str(e)}")
             return {}
    
    def save_model(self, model_name: str = "drl_classifier") -> bool:
        """حفظ النموذج"""
        try:
            return self.classifier.save_model(model_name)
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ مصنف DRL: {str(e)}")
            return False
    
    def load_model(self, model_path: str) -> bool:
        """تحميل النموذج"""
        try:
            return self.classifier.load_model(model_path)
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل مصنف DRL: {str(e)}")
            return False
    
    # ✅ **إضافة دالة train_from_backtest_trades**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب مصنف DRL للتداول على بيانات الصفقات من الاختبار الخلفي الأخير.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لمصنف DRL للتداول على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب مصنف DRL")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            # 1. استخراج الميزات (Features) والأهداف (Targets) من الصفقات والبيانات التاريخية
            features_list = []
            labels_list = []

            # تحديد عدد الميزات المتوقع
            expected_features = DRL_CONFIG.get('input_dim', 500)  # القيمة الافتراضية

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
                    numeric_columns = historical_df.select_dtypes(include=[np.number]).columns
                    features_series = row[numeric_columns]
                    
                    # تحويل إلى مصفوفة numpy
                    features_array = features_series.values
                    
                    # التأكد من عدد الميزات
                    if len(features_array) > expected_features:
                        features_array = features_array[:expected_features]
                    elif len(features_array) < expected_features:
                        padding_length = expected_features - len(features_array)
                        features_array = np.pad(features_array, (0, padding_length), mode='constant', constant_values=0)

                    features_list.append(features_array)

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
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لمصنف DRL")
                 return False

            X = np.array(features_list)
            y = np.array(labels_list)

            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب DRL من الصفقات")

            # 2. تحديث النموذج عبر الإنترنت
            # التأكد من أن النموذج مهيأ
            if self.classifier.agent is None:
                input_dim = X.shape[1] if len(X) > 0 else expected_features
                self.classifier.build_model(input_dim=input_dim)
                
            if self.classifier.agent is None:
                logger.error("❌ فشل في بناء نموذج DRL لتدريبه")
                return False

            # تحديث النموذج
            try:
                # تحويل إلى tensors
                X_tensor = torch.FloatTensor(X).to(self.classifier.agent.device)
                y_tensor = torch.LongTensor(y).to(self.classifier.agent.device)
                
                # استخدام دالة التحديث الجديدة
                update_info = self.classifier.agent.update_from_data(X_tensor, y_tensor)
                
                if update_info:
                    # حفظ النموذج المُدرّب
                    save_success = self.classifier.save_model("drl_trained_from_trades")
                    if save_success:
                        logger.info("💾 تم حفظ نموذج DRL المُدرّب")
                    else:
                        logger.warning("⚠️ فشل في حفظ نموذج DRL المُدرّب")

                    logger.info("✅ تم تحديث مصنف DRL للتداول بنجاح من بيانات الصفقات")
                    end_time = time.time()
                    logger.info(f"⏱️ وقت تحديث مصنف DRL للتداول: {end_time - start_time:.2f} ثانية")
                    return True
                else:
                    logger.error("❌ فشل في تحديث مصنف DRL للتداول")
                    end_time = time.time()
                    logger.info(f"⏱️ وقت محاولة تحديث مصنف DRL للتداول: {end_time - start_time:.2f} ثانية")
                    return False

            except Exception as update_e:
                 logger.error(f"❌ خطأ في تحديث نموذج DRL: {str(update_e)}")
                 return False

        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لمصنف DRL: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت train_from_backtest_trades لمصنف DRL: {end_time - start_time:.2f} ثانية")

# إنشاء نسخة عامة للاستخدام
drl_system = AdvancedDRLTradingClassifier()

def get_drl_system(model_name: str = "drl_trading_classifier") -> AdvancedDRLTradingClassifier:
    """الحصول على نسخة من نظام DRL"""
    global drl_system
    # تحديث النموذج إذا لزم الأمر
    if drl_system.model_name != model_name:
        drl_system = AdvancedDRLTradingClassifier(model_name=model_name)
    return drl_system