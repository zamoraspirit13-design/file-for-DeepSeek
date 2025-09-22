# -*- coding: utf-8 -*-
"""
مدير استراتيجيات التداول
Strategy Manager
مسؤول عن إنشاء وتحديث وإدارة استراتيجيات التداول المختلفة
"""
import numpy as np
from typing import Dict, List, Optional, Any
import logging
from datetime import datetime
import json
import os
from config.trading_config import STRATEGY_SAVE_PATH, DEFAULT_STRATEGY_PARAMS
from src.utils.logger import get_logger
logger = get_logger(__name__)

class DynamicStrategy:
    """استراتيجية ديناميكية قابلة للتحديث"""
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.parameters = {}
        self.performance_metrics = {}
        self.created_at = datetime.now()
        self.last_updated = datetime.now()
        self.active = False
        self.version = 1
    
    def update_parameters(self, new_params: Dict[str, Any]):
        """تحديث معلمات الاستراتيجية"""
        self.parameters.update(new_params)
        self.last_updated = datetime.now()
        self.version += 1
    
    def update_performance(self, metrics: Dict[str, Any]):
        """تحديث مقاييس الأداء"""
        self.performance_metrics.update(metrics)
        self.last_updated = datetime.now()

class StrategyManager:
    """مدير استراتيجيات التداول"""
    def __init__(self):
        self.strategies: Dict[str, DynamicStrategy] = {}
        self.active_strategy: Optional[str] = None
        self.is_initialized = False
        # إنشاء مجلد الحفظ
        os.makedirs(STRATEGY_SAVE_PATH, exist_ok=True)
    
    def initialize_strategies(self) -> bool:
        """تهيئة الاستراتيجيات الافتراضية"""
        try:
            # إنشاء استراتيجية تقنية افتراضية
            technical_strategy = DynamicStrategy(
                name="technical_indicators_strategy",
                description="استراتيجية تعتمد على المؤشرات الفنية"
            )
            technical_strategy.parameters = DEFAULT_STRATEGY_PARAMS.copy()
            technical_strategy.active = True
            self.strategies["technical_indicators_strategy"] = technical_strategy
            
            # إنشاء استراتيجية Ensemble ديناميكية
            ensemble_strategy = DynamicStrategy(
                name="ensemble_dynamic_strategy",
                description="استراتيجية Ensemble ديناميكية تعتمد على عدة نماذج"
            )
            ensemble_strategy.parameters = {
                'confidence_threshold': 0.75,
                'minimum_models_agreement': 2,
                'risk_factor': 1.0
            }
            self.strategies["ensemble_dynamic_strategy"] = ensemble_strategy
            
            # تعيين الاستراتيجية النشطة
            self.active_strategy = "technical_indicators_strategy"
            self.is_initialized = True
            
            logger.info("✅ تم تهيئة استراتيجيات التداول الافتراضية")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في تهيئة الاستراتيجيات: {str(e)}")
            return False
    
    def create_initial_strategy(self) -> bool:
        """
        إنشاء استراتيجية أولية للتداول الحي.
        هذه الدالة المفقودة هي سبب الخطأ السابق.
        """
        try:
            logger.info("🏗️ جاري إنشاء الاستراتيجية الأولية للتداول...")
            
            # التأكد من تهيئة الاستراتيجيات
            if not self.is_initialized:
                self.initialize_strategies()
            
            # إذا لم تكن هناك استراتيجية نشطة، ننشئ واحدة
            if not self.active_strategy:
                # إنشاء استراتيجية تقنية أولية
                initial_strategy = DynamicStrategy(
                    name="initial_live_trading_strategy",
                    description="الاستراتيجية الأولية للتداول الحي المبنية على المؤشرات"
                )
                initial_strategy.parameters = {
                    'rsi_oversold': 30,
                    'rsi_overbought': 70,
                    'ema_fast_period': 12,
                    'ema_slow_period': 26,
                    'bollinger_bands_period': 20,
                    'bollinger_bands_std': 2,
                    'confidence_threshold': 0.7,
                    'stop_loss_pips': 25,
                    'take_profit_pips': 30
                }
                initial_strategy.active = True
                self.strategies["initial_live_trading_strategy"] = initial_strategy
                self.active_strategy = "initial_live_trading_strategy"
                
                logger.info("✅ تم إنشاء الاستراتيجية الأولية للتداول الحي")
                return True
            else:
                logger.info(f"✅ الاستراتيجية النشطة موجودة بالفعل: {self.active_strategy}")
                return True
                
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء الاستراتيجية الأولية: {str(e)}")
            return False
    
    def create_custom_strategy(self, name: str, description: str, parameters: Dict[str, Any]) -> bool:
        """إنشاء استراتيجية مخصصة"""
        try:
            if name in self.strategies:
                logger.warning(f"⚠️ الاستراتيجية {name} موجودة بالفعل")
                return False
            
            strategy = DynamicStrategy(name=name, description=description)
            strategy.parameters = parameters
            self.strategies[name] = strategy
            
            logger.info(f"✅ تم إنشاء الاستراتيجية المخصصة: {name}")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء الاستراتيجية المخصصة: {str(e)}")
            return False
    
    def update_strategy(self, name: str, parameters: Dict[str, Any], performance_metrics: Optional[Dict[str, Any]] = None) -> bool:
        """تحديث استراتيجية موجودة"""
        try:
            if name not in self.strategies:
                logger.warning(f"⚠️ الاستراتيجية {name} غير موجودة")
                return False
            
            strategy = self.strategies[name]
            strategy.update_parameters(parameters)
            
            if performance_metrics:
                strategy.update_performance(performance_metrics)
            
            logger.info(f"✅ تم تحديث الاستراتيجية: {name}")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث الاستراتيجية: {str(e)}")
            return False
    
    def activate_strategy(self, name: str) -> bool:
        """تفعيل استراتيجية"""
        try:
            if name not in self.strategies:
                logger.warning(f"⚠️ الاستراتيجية {name} غير موجودة")
                return False
            
            self.active_strategy = name
            self.strategies[name].active = True
            
            logger.info(f"✅ تم تفعيل الاستراتيجية: {name}")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في تفعيل الاستراتيجية: {str(e)}")
            return False
    
    def deactivate_strategy(self, name: str) -> bool:
        """إلغاء تفعيل استراتيجية"""
        try:
            if name not in self.strategies:
                logger.warning(f"⚠️ الاستراتيجية {name} غير موجودة")
                return False
            
            self.strategies[name].active = False
            
            # إذا كانت الاستراتيجية النشطة هي هذه، نلغي تفعيلها
            if self.active_strategy == name:
                self.active_strategy = None
            
            logger.info(f"✅ تم إلغاء تفعيل الاستراتيجية: {name}")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في إلغاء تفعيل الاستراتيجية: {str(e)}")
            return False
    
    def get_active_strategy(self) -> Optional[DynamicStrategy]:
        """الحصول على الاستراتيجية النشطة"""
        try:
            if self.active_strategy and self.active_strategy in self.strategies:
                return self.strategies[self.active_strategy]
            return None
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على الاستراتيجية النشطة: {str(e)}")
            return None
    
    def get_strategy(self, name: str) -> Optional[DynamicStrategy]:
        """الحصول على استراتيجية معينة"""
        try:
            return self.strategies.get(name)
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على الاستراتيجية: {str(e)}")
            return None
    
    def analyze_technical_indicators(self, features: np.ndarray) -> Dict[str, Any]:
        """تحليل المؤشرات الفنية للحصول على إشارة تداول"""
        try:
            # افتراض أن features هي مصفوفة تحتوي على مؤشرات محسوبة
            # يمكن تعديل هذا حسب ترتيب المؤشرات في features
            if features.ndim == 1:
                # إذا كانت مصفوفة أحادية، نعيد إشارة افتراضية
                return {'signal': 'HOLD', 'confidence': 0.5}
            else:
                # إذا كانت مصفوفة ثنائية، نأخذ آخر صف
                latest_features = features[-1] if len(features) > 0 else np.zeros(10)
            
            # افتراض بسيط للإشارة (يجب تحسينه لاحقاً)
            # مثلاً: إذا كان EMA السريع > EMA البطيء، إشارة شراء
            if len(latest_features) >= 3:
                ema_fast = latest_features[1]  # افتراض أن العمود الثاني هو EMA السريع
                ema_slow = latest_features[2]  # افتراض أن العمود الثالث هو EMA البطيء
                rsi = latest_features[3] if len(latest_features) > 3 else 50  # افتراض RSI
                
                if ema_fast > ema_slow and rsi < 70:
                    signal = 'BUY'
                    confidence = min(0.8, (ema_fast - ema_slow) / ema_slow + (70 - rsi) / 100)
                elif ema_fast < ema_slow and rsi > 30:
                    signal = 'SELL'
                    confidence = min(0.8, (ema_slow - ema_fast) / ema_fast + (rsi - 30) / 100)
                else:
                    signal = 'HOLD'
                    confidence = 0.3
            
            return {
                'signal': signal,
                'confidence': float(confidence)
            }
        except Exception as e:
            logger.error(f"❌ خطأ في تحليل المؤشرات الفنية: {e}")
            return {'signal': 'HOLD', 'confidence': 0.0}
    
    def get_ensemble_trading_signal(self, features: np.ndarray) -> Dict[str, Any]:
        """الحصول على إشارة تداول مجمعة من عدة نماذج"""
        try:
            signals = {}
            confidences = {}
            
            # 1. إشارة PPO
            try:
                from src.ai_models.reinforcement_learning.ppo_model import get_ppo_model
                ppo_model = get_ppo_model()
                if ppo_model and ppo_model.is_trained:
                    ppo_signal = ppo_model.predict(features)
                    signals['ppo'] = ppo_signal.get('signal', 'HOLD')
                    confidences['ppo'] = ppo_signal.get('confidence', 0.0)
            except Exception:
                signals['ppo'] = 'HOLD'
                confidences['ppo'] = 0.0
            
            # 2. إشارة DRL
            try:
                from src.ai_models.reinforcement_learning.drl_custom import get_drl_model
                drl_model = get_drl_model()
                if drl_model and drl_model.is_trained:
                    drl_signal = drl_model.predict(features)
                    signals['drl'] = drl_signal.get('signal', 'HOLD')
                    confidences['drl'] = drl_signal.get('confidence', 0.0)
            except Exception:
                signals['drl'] = 'HOLD'
                confidences['drl'] = 0.0
            
            # 3. إشارة XGBoost
            try:
                from src.ai_models.classification.xgboost_classifier import get_xgboost_classifier
                xgb_model = get_xgboost_classifier()
                if xgb_model and xgb_model.is_trained:
                    xgb_signal = xgb_model.predict(features)
                    signals['xgboost'] = xgb_signal.get('signal', 'HOLD')
                    confidences['xgboost'] = xgb_signal.get('confidence', 0.0)
            except Exception:
                signals['xgboost'] = 'HOLD'
                confidences['xgboost'] = 0.0
            
            # 4. إشارة تقنية
            try:
                technical_signal = self.analyze_technical_indicators(features)
                signals['technical'] = technical_signal['signal']
                confidences['technical'] = technical_signal['confidence']
            except Exception:
                signals['technical'] = 'HOLD'
                confidences['technical'] = 0.0
            
            # 5. دمج الإشارات (تصويت بسيط)
            buy_votes = sum(1 for s in signals.values() if s == 'BUY')
            sell_votes = sum(1 for s in signals.values() if s == 'SELL')
            total_votes = len([s for s in signals.values() if s in ['BUY', 'SELL']])
            
            if total_votes == 0:
                final_signal = 'HOLD'
                avg_confidence = 0.0
            else:
                # حساب متوسط الثقة
                valid_confidences = [c for c in confidences.values() if c > 0]
                avg_confidence = np.mean(valid_confidences) if valid_confidences else 0.0
                
                # اتخاذ القرار بناءً على الأغلبية
                if buy_votes > sell_votes and buy_votes >= 2:  # الحاجز الأدنى للتصويت
                    final_signal = 'BUY'
                elif sell_votes > buy_votes and sell_votes >= 2:
                    final_signal = 'SELL'
                else:
                    final_signal = 'HOLD'
            
            return {
                'signal': final_signal,
                'confidence': float(avg_confidence),
                'signals_breakdown': signals,
                'confidences_breakdown': confidences
            }
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على إشارة تداول مجمعة: {str(e)}")
            return {'signal': 'HOLD', 'confidence': 0.0}
    
    def save_strategies(self) -> bool:
        """حفظ الاستراتيجيات في ملف"""
        try:
            strategies_data = {}
            for name, strategy in self.strategies.items():
                strategies_data[name] = {
                    'name': strategy.name,
                    'description': strategy.description,
                    'parameters': strategy.parameters,
                    'performance_metrics': strategy.performance_metrics,
                    'created_at': strategy.created_at.isoformat(),
                    'last_updated': strategy.last_updated.isoformat(),
                    'active': strategy.active,
                    'version': strategy.version
                }
            
            save_path = os.path.join(STRATEGY_SAVE_PATH, "strategies.json")
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(strategies_data, f, ensure_ascii=False, indent=4)
            
            logger.info(f"💾 تم حفظ الاستراتيجيات في: {save_path}")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ الاستراتيجيات: {str(e)}")
            return False
    
    def load_strategies(self) -> bool:
        """تحميل الاستراتيجيات من ملف"""
        try:
            save_path = os.path.join(STRATEGY_SAVE_PATH, "strategies.json")
            if not os.path.exists(save_path):
                logger.info("⚠️ ملف الاستراتيجيات غير موجود، سيتم إنشاء استراتيجيات افتراضية")
                return self.initialize_strategies()
            
            with open(save_path, 'r', encoding='utf-8') as f:
                strategies_data = json.load(f)
            
            self.strategies = {}
            for name, data in strategies_data.items():
                strategy = DynamicStrategy(
                    name=data['name'],
                    description=data.get('description', '')
                )
                strategy.parameters = data.get('parameters', {})
                strategy.performance_metrics = data.get('performance_metrics', {})
                strategy.created_at = datetime.fromisoformat(data['created_at'])
                strategy.last_updated = datetime.fromisoformat(data['last_updated'])
                strategy.active = data.get('active', False)
                strategy.version = data.get('version', 1)
                self.strategies[name] = strategy
            
            # تعيين الاستراتيجية النشطة
            active_strategies = [name for name, strategy in self.strategies.items() if strategy.active]
            if active_strategies:
                self.active_strategy = active_strategies[0]
            
            self.is_initialized = True
            logger.info(f"✅ تم تحميل الاستراتيجيات من: {save_path}")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل الاستراتيجيات: {str(e)}")
            return False
    
    def get_all_strategies_info(self) -> Dict[str, Dict[str, Any]]:
        """الحصول على معلومات جميع الاستراتيجيات"""
        try:
            strategies_info = {}
            for name, strategy in self.strategies.items():
                strategies_info[name] = {
                    'name': strategy.name,
                    'description': strategy.description,
                    'active': strategy.active,
                    'parameters': strategy.parameters.copy(),
                    'performance_metrics': strategy.performance_metrics.copy(),
                    'created_at': strategy.created_at.isoformat(),
                    'last_updated': strategy.last_updated.isoformat(),
                    'version': strategy.version
                }
            return strategies_info
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على معلومات الاستراتيجيات: {str(e)}")
            return {}

    # ✅ **تحديث الدالة لإنشاء استراتيجية من تحليل الأداء (بدون عتبات)**
    def create_strategy_from_performance_analysis(self, performance_analysis: Dict[str, Any], 
                                                strategy_name: str = "initial_pattern_strategy") -> bool:
        """
        إنشاء استراتيجية بناءً على تحليل الأداء من performance_analyzer
        مع التركيز على اختيار 3-4 مؤشرات رئيسية فقط
        """
        try:
            logger.info(f"🏗️ جاري إنشاء استراتيجية {strategy_name} من تحليل الأداء...")
            
            if not performance_analysis:
                logger.error("❌ لا توجد بيانات تحليل أداء لإنشاء الاستراتيجية")
                return False

            # ✅ **الحصول على الأنماط الرابحة والخاسرة**
            winning_patterns = performance_analysis.get('winning_patterns', [])
            losing_patterns = performance_analysis.get('losing_patterns', [])
            
            if not winning_patterns:
                logger.warning("⚠️ لا توجد أنماط رابحة في تحليل الأداء")
                # إنشاء استراتيجية فارغة قابلة للتحديث لاحقًا
                return self._create_empty_strategy(strategy_name, performance_analysis)

            # ✅ **تحليل وتقييم أهمية كل مؤشر**
            indicator_importance = self._analyze_indicator_importance(winning_patterns, losing_patterns)
            
            # ✅ **اختيار أفضل 3-4 مؤشرات فقط**
            top_indicators = self._select_top_indicators(indicator_importance, max_indicators=4)
            logger.info(f"🎯 المؤشرات المختارة لل استراتيجية: {list(top_indicators.keys())}")
            
            # ✅ **استخراج القواعد من الأنماط الرابحة للمؤشرات المختارة فقط**
            buy_rules = []
            sell_rules = []
            
            for pattern in winning_patterns:
                if pattern.get('is_won', False): # التأكد من أنها نمط رابح
                    indicator = pattern.get('indicator')
                    operator = pattern.get('operator')
                    value = pattern.get('value')
                    sample_size = pattern.get('sample_size', 0)
                    mean_value = pattern.get('mean_value', 0)
                    std_value = pattern.get('std_value', 0)
                    
                    # ✅ **التحقق مما إذا كان المؤشر ضمن المؤشرات المختارة**
                    if indicator in top_indicators:
                        rule = {
                            "indicator": indicator,
                            "operator": operator,
                            "value": float(value) if value is not None else 0.0,
                            "sample_size": int(sample_size),
                            "mean_value": float(mean_value),
                            "std_value": float(std_value)
                        }
                        
                        # ✅ **إضافة القاعدة إلى القوائم المناسبة**
                        if pattern.get('trade_type') == 'BUY':
                            buy_rules.append(rule)
                        elif pattern.get('trade_type') == 'SELL':
                            sell_rules.append(rule)
            
            # ✅ **الحصول على TP/SL الديناميكي**
            dynamic_sl_tp = performance_analysis.get('dynamic_sl_tp', {})
            
            # ✅ **إنشاء استراتيجية جديدة**
            pattern_strategy = DynamicStrategy(
                name=strategy_name,
                description=f"استراتيجية مبنية على تحليل أنماط الصفقات السابقة ({len(top_indicators)} مؤشرات رئيسية)"
            )
            
            # ✅ **تحديد معلمات الاستراتيجية مع القواعد الديناميكية**
            strategy_parameters = {
                'buy_rules': buy_rules,
                'sell_rules': sell_rules,
                'confidence_threshold': 0.0, # لا حاجة لعتبة ثقة عالية
                'minimum_pattern_match': 1, # عدد أقل لبدء التداول
                'created_from_backtest': True,
                'creation_timestamp': datetime.now().isoformat(),
                # ✅ **TP/SL الديناميكي**
                'dynamic_sl_tp': True,
                'sl_atr_multiplier': dynamic_sl_tp.get('sl_atr_multiplier', 1.5),
                'tp_atr_multiplier': dynamic_sl_tp.get('tp_atr_multiplier', 2.0),
                'max_daily_loss_percent': 2.0
            }
            
            pattern_strategy.parameters = strategy_parameters
            pattern_strategy.active = True
            
            self.strategies[strategy_name] = pattern_strategy
            self.active_strategy = strategy_name
            
            logger.info(f"✅ تم إنشاء استراتيجية {strategy_name} بنجاح")
            logger.info(f"📊 قواعد الشراء: {len(buy_rules)} قاعدة")
            logger.info(f"📊 قواعد البيع: {len(sell_rules)} قاعدة")
            logger.info(f"📊 TP Multiplier: {strategy_parameters['tp_atr_multiplier']}")
            logger.info(f"📊 SL Multiplier: {strategy_parameters['sl_atr_multiplier']}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء الاستراتيجية من تحليل الأداء: {str(e)}")
            return False

    def _create_empty_strategy(self, strategy_name: str, performance_analysis: Dict[str, Any]) -> bool:
        """إنشاء استراتيجية فارغة قابلة للتحديث لاحقًا"""
        try:
            dynamic_sl_tp = performance_analysis.get('dynamic_sl_tp', {})
            
            pattern_strategy = DynamicStrategy(
                name=strategy_name,
                description="استراتيجية فارغة قابلة للتحديث"
            )
            
            strategy_parameters = {
                'buy_rules': [],
                'sell_rules': [],
                'confidence_threshold': 0.0,
                'minimum_pattern_match': 1,
                'created_from_backtest': True,
                'creation_timestamp': datetime.now().isoformat(),
                'dynamic_sl_tp': True,
                'sl_atr_multiplier': dynamic_sl_tp.get('sl_atr_multiplier', 1.5),
                'tp_atr_multiplier': dynamic_sl_tp.get('tp_atr_multiplier', 2.0),
                'max_daily_loss_percent': 2.0
            }
            
            pattern_strategy.parameters = strategy_parameters
            pattern_strategy.active = True
            
            self.strategies[strategy_name] = pattern_strategy
            self.active_strategy = strategy_name
            
            logger.info(f"✅ تم إنشاء استراتيجية فارغة {strategy_name} بنجاح")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء استراتيجية فارغة: {str(e)}")
            return False

    def _analyze_indicator_importance(self, winning_patterns: List[Dict], losing_patterns: List[Dict]) -> Dict[str, float]:
        """
        تحليل أهمية كل مؤشر بناءً على فعاليته في الأنماط الرابحة مقابل الخاسرة
        """
        try:
            indicator_stats = {}
            
            # تحليل الأنماط الرابحة
            for pattern in winning_patterns:
                indicator = pattern.get('indicator')
                sample_size = pattern.get('sample_size', 0)
                win_rate = pattern.get('win_rate', 0)
                
                if indicator:
                    if indicator not in indicator_stats:
                        indicator_stats[indicator] = {'wins': 0, 'total': 0, 'win_rates': []}
                    
                    indicator_stats[indicator]['wins'] += sample_size * win_rate
                    indicator_stats[indicator]['total'] += sample_size
                    indicator_stats[indicator]['win_rates'].append(win_rate)
            
            # حساب درجة الأهمية لكل مؤشر
            importance_scores = {}
            for indicator, stats in indicator_stats.items():
                if stats['total'] > 0:
                    # متوسط معدل الربح
                    avg_win_rate = np.mean(stats['win_rates']) if stats['win_rates'] else 0
                    # نسبة الاستخدام
                    usage_ratio = stats['total'] / len(winning_patterns) if winning_patterns else 0
                    
                    # درجة الأهمية = متوسط معدل الربح * نسبة الاستخدام
                    importance_scores[indicator] = avg_win_rate * usage_ratio
            
            return importance_scores
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحليل أهمية المؤشرات: {str(e)}")
            return {}

    def _select_top_indicators(self, indicator_importance: Dict[str, float], max_indicators: int = 4) -> Dict[str, float]:
        """
        اختيار أفضل المؤشرات بناءً على درجات الأهمية
        """
        try:
            # فرز المؤشرات حسب درجة الأهمية تنازليًا
            sorted_indicators = sorted(indicator_importance.items(), key=lambda x: x[1], reverse=True)
            
            # اختيار أفضل max_indicators مؤشر
            top_indicators = dict(sorted_indicators[:max_indicators])
            
            return top_indicators
            
        except Exception as e:
            logger.error(f"❌ خطأ في اختيار أفضل المؤشرات: {str(e)}")
            return {}

    # ✅ **تحديث دالة تحليل الإشارة باستخدام القواعد المستخلصة**
    def analyze_pattern_based_strategy(self, features: np.ndarray, 
                                     indicator_mapping: Dict[str, int],
                                     strategy_name: str = None) -> Dict[str, Any]:
        """
        تحليل الإشارة باستخدام الاستراتيجية المبنية على الأنماط
        """
        try:
            # تحديد الاستراتيجية المستخدمة
            if strategy_name is None:
                strategy_name = self.active_strategy or "initial_pattern_strategy"
            
            strategy = self.strategies.get(strategy_name)
            if not strategy:
                logger.warning(f"⚠️ الاستراتيجية {strategy_name} غير موجودة")
                return {'signal': 'HOLD', 'confidence': 0.0}
            
            # الحصول على القواعد
            parameters = strategy.parameters
            buy_rules = parameters.get('buy_rules', [])
            sell_rules = parameters.get('sell_rules', [])
            
            # ✅ **حتى لو كانت القواعد فارغة، نتعامل معها بشكل لائق**
            if not buy_rules and not sell_rules:
                logger.warning("⚠️ لا توجد قواعد في الاستراتيجية")
                return {'signal': 'HOLD', 'confidence': 0.0}
            
            # الحصول على آخر صف من البيانات
            if features.ndim == 1:
                latest_features = features
            else:
                latest_features = features[-1] if len(features) > 0 else np.zeros(len(indicator_mapping) if indicator_mapping else 20)
            
            # ✅ **تحليل قواعد الشراء**
            buy_matches = 0
            buy_confidence_sum = 0
            
            for rule in buy_rules:
                indicator_name = rule.get('indicator') # استخدام .get للسلامة
                operator = rule.get('operator')
                threshold = rule.get('value') # استخدام 'value' كما هو في performance_analyzer الجديد
                
                if indicator_name is None or operator is None or threshold is None:
                    logger.debug(f"⚠️ قاعدة شراء غير مكتملة: {rule}")
                    continue

                # ✅ **الحصول على قيمة المؤشر**
                indicator_value = self._get_indicator_value(latest_features, indicator_name, indicator_mapping)
                
                if indicator_value is not None:
                    match = False
                    if operator == "<" and indicator_value < threshold:
                        match = True
                    elif operator == ">" and indicator_value > threshold:
                        match = True
                    elif operator == "<=" and indicator_value <= threshold:
                        match = True
                    elif operator == ">=" and indicator_value >= threshold:
                        match = True
                    
                    if match:
                        buy_matches += 1
                        # يمكن استخدام قيمة افتراضية للثقة إذا لم تكن موجودة
                        confidence = rule.get('confidence', 1.0) 
                        buy_confidence_sum += confidence
            
            # ✅ **تحليل قواعد البيع**
            sell_matches = 0
            sell_confidence_sum = 0
            
            for rule in sell_rules:
                indicator_name = rule.get('indicator')
                operator = rule.get('operator')
                threshold = rule.get('value')
                
                if indicator_name is None or operator is None or threshold is None:
                    logger.debug(f"⚠️ قاعدة بيع غير مكتملة: {rule}")
                    continue

                indicator_value = self._get_indicator_value(latest_features, indicator_name, indicator_mapping)
                
                if indicator_value is not None:
                    match = False
                    if operator == "<" and indicator_value < threshold:
                        match = True
                    elif operator == ">" and indicator_value > threshold:
                        match = True
                    elif operator == "<=" and indicator_value <= threshold:
                        match = True
                    elif operator == ">=" and indicator_value >= threshold:
                        match = True
                    
                    if match:
                        sell_matches += 1
                        confidence = rule.get('confidence', 1.0)
                        sell_confidence_sum += confidence
            
            # ✅ **اتخاذ القرار**
            # استخدام الحد الأدنى المحدث
            min_matches = parameters.get('minimum_pattern_match', 1) 
            # لا حاجة لعتبة ثقة عالية
            confidence_threshold = parameters.get('confidence_threshold', 0.0) 
            
            if buy_matches >= min_matches and buy_matches > sell_matches:
                # حتى لو لم تكن هناك ثقة، نعتبرها إشارة
                avg_confidence = buy_confidence_sum / buy_matches if buy_matches > 0 else 0
                # السماح بإشارات حتى بدون ثقة عالية
                # if avg_confidence >= confidence_threshold: 
                return {
                    'signal': 'BUY',
                    'confidence': float(avg_confidence),
                    'matches': buy_matches,
                    'total_rules': len(buy_rules)
                }
            
            elif sell_matches >= min_matches and sell_matches > buy_matches:
                avg_confidence = sell_confidence_sum / sell_matches if sell_matches > 0 else 0
                # if avg_confidence >= confidence_threshold:
                return {
                    'signal': 'SELL',
                    'confidence': float(avg_confidence),
                    'matches': sell_matches,
                    'total_rules': len(sell_rules)
                }
            
            return {
                'signal': 'HOLD',
                'confidence': 0.0,
                'buy_matches': buy_matches,
                'sell_matches': sell_matches
            }
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحليل الاستراتيجية المبنية على الأنماط: {str(e)}")
            return {'signal': 'HOLD', 'confidence': 0.0}

    def _get_indicator_value(self, features: np.ndarray, indicator_name: str, indicator_mapping: Dict[str, int]) -> Optional[float]:
        """الحصول على قيمة مؤشر محدد من مصفوفة الميزات"""
        try:
            # البحث عن المؤشر في الخريطة
            index = indicator_mapping.get(indicator_name.lower())
            if index is not None and index < len(features):
                return float(features[index])
            
            # البحث بالاسم الجزئي إذا لم ينجح البحث المباشر
            for key, idx in indicator_mapping.items():
                if indicator_name.lower() in key.lower() and idx < len(features):
                    return float(features[idx])
            
            logger.debug(f"⚠️ لم يتم العثور على المؤشر '{indicator_name}' في خريطة المؤشرات.")
            return None
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على قيمة المؤشر {indicator_name}: {str(e)}")
            return None

    # ✅ **تحديث دالة حساب TP/SL الديناميكي**
    def get_dynamic_sl_tp(self, features: np.ndarray, indicator_mapping: Dict[str, int], 
                         strategy_name: str = None) -> Dict[str, float]:
        """
        حساب TP/SL الديناميكي بناءً على الاستراتيجية والبيانات الحالية
        """
        try:
            # تحديد الاستراتيجية المستخدمة
            if strategy_name is None:
                strategy_name = self.active_strategy or "initial_pattern_strategy"
            
            strategy = self.strategies.get(strategy_name)
            if not strategy:
                logger.warning(f"⚠️ الاستراتيجية {strategy_name} غير موجودة")
                # قيم افتراضية آمنة
                return {'stop_loss_pips': 25, 'take_profit_pips': 30}
            
            # الحصول على معلمات TP/SL الديناميكي
            parameters = strategy.parameters
            sl_multiplier = parameters.get('sl_atr_multiplier', 1.5)
            tp_multiplier = parameters.get('tp_atr_multiplier', 2.0)
            
            # الحصول على قيمة ATR من البيانات
            atr_value = self._get_indicator_value(features, 'atr', indicator_mapping)
            
            if atr_value is not None and atr_value > 0:
                # حساب TP/SL الديناميكي
                # افتراض أن ATR هو بالفعل بالنقاط (pips) أو بسعر الوحدة
                # إذا كان ATR هو السعر، فنحن نضربه في 10000 (أو 100 للذهب) للحصول على النقاط
                # هذا يعتمد على أداة التداول. نفترض هنا أنه بالفعل بالنقاط المناسبة.
                # يمكنك تعديل هذا إذا لزم الأمر.
                stop_loss_pips = atr_value * sl_multiplier 
                take_profit_pips = atr_value * tp_multiplier 
                
                logger.debug(f"📊 TP/SL الديناميكي محسوب: SL={stop_loss_pips:.2f} TP={take_profit_pips:.2f} (ATR={atr_value:.6f})")
                
                return {
                    'stop_loss_pips': float(stop_loss_pips),
                    'take_profit_pips': float(take_profit_pips)
                }
            else:
                logger.warning("⚠️ لم يتم العثور على قيمة ATR صالحة، استخدام قيم افتراضية")
                # قيم افتراضية إذا لم يكن هناك ATR
                return {'stop_loss_pips': 25, 'take_profit_pips': 30}
                
        except Exception as e:
            logger.error(f"❌ خطأ في حساب TP/SL الديناميكي: {str(e)}")
            # قيم افتراضية آمنة في حالة الخطأ
            return {'stop_loss_pips': 25, 'take_profit_pips': 30}

# إنشاء نسخة عامة للاستخدام
strategy_manager = StrategyManager()

def get_strategy_manager() -> StrategyManager:
    """الحصول على نسخة من مدير الاستراتيجيات"""
    return strategy_manager