# src/ai_models/reinforcement_learning/ppo_model.py
# -*- coding: utf-8 -*-

"""
نموذج تعلم التعزيز PPO المتقدم
Advanced PPO Reinforcement Learning Model
مسؤول عن تدريب واستخدام نموذج تعلم التعزيز PPO المتقدم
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
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
import pandas as pd
import time # ✅ **إضافة استيراد time**
warnings.filterwarnings('ignore')

# استيراد Stable-Baselines3
try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as e:
    logger = logging.getLogger(__name__)
    logger.error(f"❌ خطأ في استيراد Stable-Baselines3: {e}")
    raise ImportError("يرجى تثبيت Stable-Baselines3: pip install stable-baselines3")

from config.model_config import RL_CONFIG, MODEL_SAVE_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

class TradingEnvironment(gym.Env):
    """بيئة تداول مخصصة لتعلم التعزيز"""
    
    def __init__(self, data: np.ndarray, initial_balance: float = 10000.0):
        super(TradingEnvironment, self).__init__()
        
        self.data = data
        self.initial_balance = initial_balance
        self.current_step = 0
        self.max_steps = len(data) - 1
        
        # حالة الحساب
        self.balance = initial_balance
        self.equity = initial_balance
        self.positions = []  # [(type, entry_price, lot_size, sl, tp)]
        self.trades_history = []
        
        # مساحات العمل والمراقبة
        self.action_space = spaces.Discrete(3)  # 0: HOLD, 1: BUY, 2: SELL
        # ✅ **تحديث حساب عدد الميزات بشكل ديناميكي**
        obs_dim = data.shape[1] + 5 if data.ndim > 1 else 6 # البيانات + حالة الحساب
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(obs_dim,),
            dtype=np.float32
        )
        
        # معايير الأداء
        self.total_pnl = 0
        self.max_drawdown = 0
        self.win_trades = 0
        self.total_trades = 0
        
    def _get_observation(self) -> np.ndarray:
        """الحصول على الملاحظة الحالية"""
        try:
            if self.data.ndim == 1:
                market_data = self.data.astype(np.float32)
            else:
                market_data = self.data[self.current_step].astype(np.float32)
            
            # حالة الحساب
            account_state = np.array([
                self.balance / self.initial_balance,  # نسبة الرصيد
                len(self.positions),  # عدد المراكز المفتوحة
                self.total_pnl / self.initial_balance,  # PNL التراكمي
                self.win_trades / (self.total_trades + 1e-8),  # معدل الربح
                len(self.trades_history) / (self.current_step + 1)  # معدل التداول
            ], dtype=np.float32)
            
            observation = np.concatenate([market_data, account_state])
            return observation
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على الملاحظة: {str(e)}")
            # ✅ **تحسين التعامل مع الخطأ**
            return np.zeros(self.observation_space.shape[0], dtype=np.float32)
    
    def _take_action(self, action: int) -> float:
        """تنفيذ الإجراء"""
        reward = 0
        
        try:
            # ✅ **تحسين الحصول على السعر الحالي**
            if self.data.ndim == 1:
                current_price = self.data[3] if len(self.data) > 3 else self.data[-1]
            else:
                current_price = self.data[self.current_step][3] if self.data.shape[1] > 3 else self.data[self.current_step][-1]
                
            point_value = 0.01  # قيمة النقطة
            
            # إغلاق المراكز بناءً على SL/TP
            closed_positions = []
            for i, position in enumerate(self.positions):
                pos_type, entry_price, lot_size, sl, tp = position
                
                if pos_type == 'BUY':
                    if current_price <= sl or current_price >= tp:
                        pnl = (current_price - entry_price) * (lot_size / 0.01) * (10 / point_value)
                        self.balance += pnl
                        self.total_pnl += pnl
                        if pnl > 0:
                            self.win_trades += 1
                        self.total_trades += 1
                        reward += pnl / self.initial_balance
                        closed_positions.append(i)
                else:  # SELL
                    if current_price >= sl or current_price <= tp:
                        pnl = (entry_price - current_price) * (lot_size / 0.01) * (10 / point_value)
                        self.balance += pnl
                        self.total_pnl += pnl
                        if pnl > 0:
                            self.win_trades += 1
                        self.total_trades += 1
                        reward += pnl / self.initial_balance
                        closed_positions.append(i)
            
            # إزالة المراكز المغلقة
            for i in reversed(closed_positions):
                self.positions.pop(i)
            
            # فتح مركز جديد
            if action == 1:  # BUY
                sl = current_price - 25 * point_value  # SL 25 نقطة
                tp = current_price + 30 * point_value  # TP 30 نقطة
                self.positions.append(('BUY', current_price, 0.01, sl, tp))
                reward -= 0.001  # تكلفة العمولة الصغيرة
            elif action == 2:  # SELL
                sl = current_price + 25 * point_value  # SL 25 نقطة
                tp = current_price - 30 * point_value  # TP 30 نقطة
                self.positions.append(('SELL', current_price, 0.01, sl, tp))
                reward -= 0.001  # تكلفة العمولة الصغيرة
            
            # تحديث الأسهم
            open_pnl = 0
            for pos_type, entry_price, lot_size, sl, tp in self.positions:
                if pos_type == 'BUY':
                    open_pnl += (current_price - entry_price) * (lot_size / 0.01) * (10 / point_value)
                else:
                    open_pnl += (entry_price - current_price) * (lot_size / 0.01) * (10 / point_value)
            
            self.equity = self.balance + open_pnl
            
            # حساب الانخفاض الأقصى
            drawdown = (self.initial_balance - self.equity) / self.initial_balance
            if drawdown > self.max_drawdown:
                self.max_drawdown = drawdown
                reward -= drawdown * 0.1  # عقوبة على الانخفاض الأقصى
            
        except Exception as e:
            logger.error(f"❌ خطأ في تنفيذ الإجراء: {str(e)}")
        
        return reward
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """خطوة في البيئة"""
        try:
            self.current_step += 1
            
            # تنفيذ الإجراء
            reward = self._take_action(action)
            
            # التحقق من انتهاء اللعبة
            done = self.current_step >= self.max_steps
            
            # حساب الملاحظة التالية
            observation = self._get_observation()
            
            # معلومات إضافية
            info = {
                'balance': self.balance,
                'equity': self.equity,
                'positions': len(self.positions),
                'total_pnl': self.total_pnl,
                'win_rate': self.win_trades / (self.total_trades + 1e-8),
                'max_drawdown': self.max_drawdown
            }
            
            # إنهاء اللعبة إذا انخفض الرصيد أكثر من 50%
            if self.balance < self.initial_balance * 0.5:
                done = True
                reward -= 1.0  # عقوبة قوية
            
            truncated = False
            return observation, reward, done, truncated, info
            
        except Exception as e:
            logger.error(f"❌ خطأ في خطوة البيئة: {str(e)}")
            observation = self._get_observation()
            return observation, -1.0, True, False, {}
    
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """إعادة تعيين البيئة"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.positions = []
        self.trades_history = []
        self.total_pnl = 0
        self.max_drawdown = 0
        self.win_trades = 0
        self.total_trades = 0
        
        # إرجاع الملاحظة والمعلومات
        observation = self._get_observation()
        info = {}  # يمكن إضافة معلومات إضافية هنا إذا لزم الأمر
        return observation, info

    
    def render(self, mode='human'):
        """عرض حالة البيئة"""
        print(f"Step: {self.current_step}")
        print(f"Balance: ${self.balance:.2f}")
        print(f"Equity: ${self.equity:.2f}")
        print(f"Positions: {len(self.positions)}")
        print(f"Total PNL: ${self.total_pnl:.2f}")
        print(f"Win Rate: {self.win_trades / (self.total_trades + 1e-8) * 100:.2f}%")

class AdvancedPPOFeaturesExtractor(BaseFeaturesExtractor):
    """مستخرج ميزات متقدم لنموذج PPO"""
    
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
        super(AdvancedPPOFeaturesExtractor, self).__init__(observation_space, features_dim)
        
        input_dim = observation_space.shape[0]
        
        # ✅ تقليل تعقيد الشبكة لتقليل وقت التدريب
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),  # تقليل من 256 إلى 128
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 256),  # تقليل من 512 إلى 256
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),  # تقليل من 256 إلى 128
            nn.ReLU(),
            nn.Linear(128, features_dim)
        )
        
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)

class PPOTrainingCallback(BaseCallback):
    """مُعالج مخصص لمراقبة تدريب PPO"""
    
    def __init__(self, verbose: int = 0):
        super(PPOTrainingCallback, self).__init__(verbose)
        self.training_rewards = []
        self.training_losses = []
        
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_end(self) -> None:
        """نهاية كل دورة تدريب"""
        try:
            # جمع الإحصائيات
            if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
                recent_rewards = [ep_info['r'] for ep_info in self.model.ep_info_buffer]
                if recent_rewards:
                    avg_reward = np.mean(recent_rewards)
                    self.training_rewards.append(avg_reward)
                    logger.info(f"📊 متوسط المكافأة: {avg_reward:.4f}")
            
        except Exception as e:
            logger.error(f"❌ خطأ في مُعالج التدريب: {str(e)}")

class AdvancedPPOModel:
    """نموذج PPO متقدم لتعلم التعزيز في التداول"""
    
    def __init__(self, model_name: str = "advanced_ppo_trading"):
        self.model_name = model_name
        self.model = None
        self.env = None
        self.is_trained = False
        self.training_history = []
        
        # إنشاء مجلد الحفظ
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
        
    def create_environment(self, data: np.ndarray, initial_balance: float = 10000.0) -> TradingEnvironment:
        """إنشاء بيئة التداول"""
        try:
            # ✅ **إزالة الحد الأقصى لعدد نقاط البيانات**
            # max_samples = min(len(data), 5000)  # الحد الأقصى 5000 نقطة
            # if len(data) > max_samples:
            #     data = data[-max_samples:]  # أخذ آخر النقاط
            #     logger.info(f"📊 تم تقليل بيانات البيئة إلى {max_samples} نقطة")
            
            # ✅ **استخدام جميع البيانات المتاحة**
            logger.info(f"📊 استخدام {len(data)} نقطة بيانات لبناء بيئة التداول")
            
            env = TradingEnvironment(data=data, initial_balance=initial_balance)
            self.env = env
            logger.info("✅ تم إنشاء بيئة التداول بنجاح")
            return env
            
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء بيئة التداول: {str(e)}")
            return None
    
    def build_model(self, env: TradingEnvironment) -> PPO:
        """بناء نموذج PPO"""
        try:
            # تغليف البيئة في DummyVecEnv للتوافق مع Stable-Baselines3
            vec_env = DummyVecEnv([lambda: env])
            
            # تكوين مستخرج الميزات
            policy_kwargs = dict(
                features_extractor_class=AdvancedPPOFeaturesExtractor,
                features_extractor_kwargs=dict(features_dim=128),  # ✅ تقليل حجم الميزات
            )
            
            # إنشاء النموذج مع تقليل عدد الخطوات
            model = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=RL_CONFIG['learning_rate'],
                n_steps=min(RL_CONFIG['n_steps'], 1024),  # ✅ تقليل عدد الخطوات
                batch_size=min(RL_CONFIG['batch_size'], 64),  # ✅ تقليل حجم الدُفعات
                n_epochs=min(RL_CONFIG['n_epochs'], 5),  # ✅ تقليل عدد الحقب
                gamma=RL_CONFIG['gamma'],
                gae_lambda=RL_CONFIG['gae_lambda'],
                clip_range=RL_CONFIG['clip_range'],
                ent_coef=RL_CONFIG['ent_coef'],
                vf_coef=RL_CONFIG['vf_coef'],
                max_grad_norm=RL_CONFIG['max_grad_norm'],
                target_kl=RL_CONFIG['target_kl'],
                policy_kwargs=policy_kwargs,
                verbose=0,  # ✅ تقليل التbose
                device=RL_CONFIG['device']
            )
            
            self.model = model
            logger.info("✅ تم بناء نموذج PPO بنجاح")
            return model
            
        except Exception as e:
            logger.error(f"❌ خطأ في بناء نموذج PPO: {str(e)}")
            return None
    
    def train(self, data: np.ndarray, total_timesteps: int = 50000, initial_balance: float = 10000.0) -> bool:
        """تدريب نموذج PPO"""
        try:
            logger.info("🚀 بدء تدريب نموذج PPO...")
            start_time = time.time()  # ✅ إضافة قياس الوقت
            
            # إنشاء البيئة
            env = self.create_environment(data, initial_balance)
            if env is None:
                return False
            
            # بناء النموذج
            if self.model is None:
                model = self.build_model(env)
                if model is None:
                    return False
            else:
                model = self.model
            
            # إنشاء مُعالج التدريب
            callback = PPOTrainingCallback()
            
            # تدريب النموذج
            start_training_time = datetime.now()
            model.learn(
                total_timesteps=total_timesteps,
                callback=callback,
                log_interval=1000
            )
            end_training_time = datetime.now()
            
            # حفظ النموذج
            model_save_path = os.path.join(MODEL_SAVE_PATH, f"{self.model_name}_ppo_model.zip")
            model.save(model_save_path)
            
            # حفظ التاريخ
            training_info = {
                'model_name': self.model_name,
                'training_start': start_training_time.isoformat(),
                'training_end': end_training_time.isoformat(),
                'training_duration': str(end_training_time - start_training_time),
                'total_timesteps': total_timesteps,
                'final_reward': callback.training_rewards[-1] if callback.training_rewards else 0
            }
            
            info_path = os.path.join(MODEL_SAVE_PATH, f"{self.model_name}_training_info.json")
            with open(info_path, 'w') as f:
                json.dump(training_info, f, indent=2, ensure_ascii=False)
            
            self.is_trained = True
            self.training_history.append(training_info)
            
            end_time = time.time()  # ✅ قياس الوقت النهائي
            logger.info(f"✅ تم الانتهاء من تدريب PPO في {training_info['training_duration']}")
            logger.info(f"⏱️ وقت تدريب PPO الإجمالي: {end_time - start_time:.2f} ثانية")
            logger.info(f"💾 تم حفظ النموذج في: {model_save_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في تدريب نموذج PPO: {str(e)}")
            return False
    
    def predict(self, observation: np.ndarray) -> Tuple[int, Dict[str, Any]]:
        """التنبؤ بالإجراء التالي"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النموذج غير مدرب")
                return 0, {}  # HOLD action
            
            # التنبؤ
            if not isinstance(observation, np.ndarray):
                observation = np.array(observation)
            if observation.ndim == 1:
                observation = observation.reshape(1, -1)
            
            action, _states = self.model.predict(observation, deterministic=True)
            return int(action), {}
            
        except Exception as e:
            logger.error(f"❌ خطأ في التنبؤ بإجراء PPO: {str(e)}")
            return 0, {}
    
    def evaluate(self, data: np.ndarray, episodes: int = 5) -> Dict[str, float]:  # ✅ تقليل عدد الحلقات
        """تقييم أداء النموذج"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النموذج غير مدرب")
                return {}
            
            # إنشاء بيئة جديدة للتقييم
            env = self.create_environment(data, initial_balance=10000.0)
            if env is None:
                return {}
            
            total_rewards = []
            total_pnls = []
            win_rates = []
            
            for episode in range(episodes):
                observation, info = env.reset()
                total_reward = 0
                done = False
                
                while not done:
                    action, _ = self.model.predict(observation, deterministic=True)
                    observation, reward, done, truncated, info = env.step(int(action))
                    total_reward += reward
                
                total_rewards.append(total_reward)
                total_pnls.append(info['total_pnl'])
                win_rates.append(info['win_rate'])
                
                logger.info(f"🎮 حلقة تقييم {episode + 1}: مكافأة = {total_reward:.4f}, PNL = ${info['total_pnl']:.2f}")
            
            # حساب الإحصائيات
            evaluation_results = {
                'avg_reward': float(np.mean(total_rewards)),
                'std_reward': float(np.std(total_rewards)),
                'avg_pnl': float(np.mean(total_pnls)),
                'std_pnl': float(np.std(total_pnls)),
                'avg_win_rate': float(np.mean(win_rates)),
                'episodes': episodes
            }
            
            logger.info(f"📊 نتائج التقييم:")
            logger.info(f"   المتوسط (مكافأة): {evaluation_results['avg_reward']:.4f}")
            logger.info(f"   الانحراف المعياري (مكافأة): {evaluation_results['std_reward']:.4f}")
            logger.info(f"   المتوسط (PNL): ${evaluation_results['avg_pnl']:.2f}")
            logger.info(f"   الانحراف المعياري (PNL): ${evaluation_results['std_pnl']:.2f}")
            logger.info(f"   معدل الربح المتوسط: {evaluation_results['avg_win_rate']:.2f}%")
            
            return evaluation_results
            
        except Exception as e:
            logger.error(f"❌ خطأ في تقييم نموذج PPO: {str(e)}")
            return {}
    
    def load_model(self, model_path: str) -> bool:
        """تحميل نموذج محفوظ"""
        try:
            if os.path.exists(model_path):
                self.model = PPO.load(model_path, device=RL_CONFIG['device'])
                self.is_trained = True
                logger.info(f"✅ تم تحميل النموذج من: {model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملف النموذج غير موجود: {model_path}")
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل نموذج PPO: {str(e)}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """الحصول على معلومات النموذج"""
        return {
            'model_name': self.model_name,
            'is_trained': self.is_trained,
            'training_history': self.training_history,
            'device': RL_CONFIG['device']
        }

    # ✅ **تحديث دالة train_from_backtest_trades لإزالة الحد الأقصى**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب نموذج PPO على بيانات الصفقات من الاختبار الخلفي.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لـ PPO على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب PPO")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            # 1. استخراج الميزات (Features) والأهداف (Targets) من الصفقات والبيانات التاريخية
            features_list = []
            labels_list = []

            # ✅ **إزالة الحد الأقصى لعدد الصفقات**
            # max_samples = min(len(trades_list), 5000)  # الحد الأقصى 5000 صفقة
            # if len(trades_list) > max_samples:
            #     trades_list = np.random.choice(trades_list, max_samples, replace=False).tolist()
            #     logger.info(f"📊 تم تقليل بيانات الصفقات إلى {max_samples} صفقة")

            # ✅ **استخدام جميع الصفقات المتاحة**
            logger.info(f"📊 استخدام {len(trades_list)} صفقة لتدريب PPO")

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
                    
                    # ✅ **إزالة الحد الأقصى لعدد الميزات**
                    # max_features = min(len(features), 100)  # الحد الأقصى 100 ميزة
                    # if len(features) > max_features:
                    #     features = features[:max_features]
                    #     logger.debug(f"📊 تم تقليل عدد الميزات إلى {max_features}")
                    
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
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لـ PPO")
                 return False

            X = np.array(features_list)
            y = np.array(labels_list)

            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب PPO من الصفقات")

            # 2. إنشاء بيانات RL من X و y
            # هذا يتطلب تحويل بيانات التصنيف إلى بيئة RL مناسبة
            # يمكننا استخدام نفس البيئة TradingEnvironment لكن مع بيانات مخصصة
            
            # تحضير بيانات RL (مثلاً، استخدام X كبيانات السوق و y كأهداف)
            # لنفترض أننا نستخدم X كبيانات السوق وننشئ بيئة RL جديدة
            # سنستخدم فقط جزءًا من X كبيانات السوق (مثلاً، آخر 1000 نقطة)
            # ✅ **تحسين استخدام البيانات**
            # استخدام عينة من البيانات إذا كانت كبيرة جداً لتجنب استنزاف الذاكرة
            max_rl_data_points = min(5000, len(X)) # حد معقول لتجنب استنزاف الذاكرة
            if len(X) > max_rl_data_points:
                indices = np.random.choice(len(X), max_rl_data_points, replace=False)
                rl_data = X[indices]
                logger.info(f"📊 تم أخذ عينة من {max_rl_data_points} نقطة لتدريب RL")
            else:
                rl_data = X
                logger.info(f"📊 استخدام جميع {len(X)} نقطة لتدريب RL")
            
            # إنشاء بيئة RL جديدة
            rl_env = self.create_environment(rl_data, initial_balance=10000.0)
            if rl_env is None:
                 logger.error("❌ فشل في إنشاء بيئة RL لتدريب PPO من بيانات الصفقات")
                 return False

            # بناء نموذج PPO جديد أو تحديث الحالي
            if self.model is None:
                ppo_model = self.build_model(rl_env)
            else:
                # تحديث البيئة الحالية للنموذج
                # Note: Stable-Baselines3 لا تدعم تحديث البيئة مباشرة
                # لذلك نبني نموذجًا جديدًا
                ppo_model = self.build_model(rl_env)
            
            if ppo_model is None:
                logger.error("❌ فشل في بناء نموذج PPO لتدريبه على بيانات الصفقات")
                return False

            # 3. تدريب النموذج على بيانات RL
            # ✅ **استخدام عدد خطوات أقل للتدريب السريع**
            train_success = ppo_model.learn(total_timesteps=25000, callback=PPOTrainingCallback())
            
            if train_success:
                # 4. تحديث النموذج الحالي
                self.model = ppo_model
                self.is_trained = True
                
                # 5. حفظ النموذج المُدرّب
                model_save_path = os.path.join(MODEL_SAVE_PATH, f"{self.model_name}_ppo_model_trained_from_trades.zip")
                ppo_model.save(model_save_path)
                logger.info(f"💾 تم حفظ نموذج PPO المُدرّب من الصفقات في: {model_save_path}")
                
                logger.info("✅ تم تدريب نموذج PPO بنجاح من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب PPO الدوري: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تدريب نموذج PPO من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب PPO الدوري: {end_time - start_time:.2f} ثانية")
                return False

        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لـ PPO: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت train_from_backtest_trades لـ PPO: {end_time - start_time:.2f} ثانية")


class AdvancedPPOTradingClassifier:
    """مصنف PPO المتقدم للتداول"""
    
    def __init__(self, model_name: str = "ppo_trading_classifier"):
        self.model_name = model_name
        self.classifier = AdvancedPPOModel(model_name)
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
    
    def train(self, X=None, y=None, data: np.ndarray = None, optimize: bool = True) -> bool:
        """تدريب المصنف على بيانات التداول - مُصلح لتقبل X و y بشكل مسمى"""
        try:
            logger.info("🚀 بدء تدريب مصنف PPO للتداول...")
            start_time = time.time()

            # تمرير المعلمات مباشرة إلى النموذج الداخلي
            success = self.classifier.train(data=X if X is not None else data, total_timesteps=25000) # ✅ تقليل الخطوات
            
            if success:
                self.is_trained = True
                logger.info("✅ تم الانتهاء من تدريب مصنف PPO للتداول")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب مصنف PPO للتداول: {end_time - start_time:.2f} ثانية")
                return True
            else:
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب مصنف PPO للتداول: {end_time - start_time:.2f} ثانية")
                return False
                
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب مصنف PPO للتداول: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت تدريب مصنف PPO للتداول: {end_time - start_time:.2f} ثانية")

    # ✅ **تحديث دالة train_from_backtest_trades لإزالة الحد الأقصى**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """تدريب مصنف PPO للتداول على بيانات الصفقات من الاختبار الخلفي الأخير"""
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لـ مصنف PPO للتداول على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب مصنف PPO للتداول")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            # استدعاء دالة train_from_backtest_trades من النموذج الداخلي
            success = self.classifier.train_from_backtest_trades(trades_list, historical_df)
            
            if success:
                self.is_trained = True
                logger.info("✅ تم تحديث مصنف PPO للتداول بنجاح من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت تحديث مصنف PPO للتداول: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تحديث مصنف PPO للتداول")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تحديث مصنف PPO للتداول: {end_time - start_time:.2f} ثانية")
                return False

        except Exception as e:
             logger.error(f"❌ خطأ في تحديث مصنف PPO للتداول من الصفقات: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت تحديث مصنف PPO للتداول: {end_time - start_time:.2f} ثانية")

    def predict_trade_signal(self, features: np.ndarray) -> Dict[str, Any]:
        """التنبؤ بإشارة التداول"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ المصنف غير مدرب")
                return {'signal': 'HOLD', 'confidence': 0.0}
            
            # التنبؤ
            action, _ = self.classifier.predict(features)
            
            # تحديد الإشارة
            signal = 'BUY' if action == 1 else 'SELL' if action == 2 else 'HOLD'
            confidence = 0.8  # قيمة افتراضية
            
            return {
                'signal': signal,
                'confidence': float(confidence),
                'action': int(action)
            }
            
        except Exception as e:
            logger.error(f"❌ خطأ في التنبؤ بإشارة التداول: {str(e)}")
            return {'signal': 'HOLD', 'confidence': 0.0}
    
    def evaluate_performance(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """تقييم أداء المصنف"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ المصنف غير مدرب")
                return {}
            
            # التقييم
            evaluation_results = self.classifier.evaluate(X, episodes=3)  # ✅ تقليل عدد الحلقات
            
            return evaluation_results
            
        except Exception as e:
             logger.error(f"❌ خطأ في تقييم أداء المصنف: {str(e)}")
             return {}

# إنشاء نسخة عامة للاستخدام
ppo_model = AdvancedPPOTradingClassifier()

def get_ppo_model() -> AdvancedPPOTradingClassifier:
    """الحصول على نسخة من مصنف PPO"""
    return ppo_model