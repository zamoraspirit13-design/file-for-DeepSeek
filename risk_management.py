# src/trading/risk_management.py
# -*- coding: utf-8 -*-

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta
from collections import deque
import warnings
warnings.filterwarnings('ignore')

# إصلاح الخطأ: تغيير اسم المتغير المستورد
# من: from config.mt5_config import LOT_SIZE, POINT_VALUE_PERP
# إلى:
from config.mt5_config import LOT_SIZE, POINT_VALUE_PER_LOT, SYMBOL
from config.trading_config import INITIAL_TEST_TRADE, MIN_CONFIDENCE_THRESHOLD # ✅ **تحديث: استيراد MIN_CONFIDENCE_THRESHOLD**
from src.utils.logger import get_logger

logger = get_logger(__name__)

class RiskManager:
    """مدير إدارة المخاطر"""
    
    def __init__(self):
        self.risk_history = deque(maxlen=1000)
        self.daily_risk_limits = {
            'max_daily_loss': 0.05,  # 5% من الرصيد
            'max_daily_trades': 100,
            'max_consecutive_losses': 5,
            'max_open_positions': 10
        }
        self.position_sizing_methods = {
            'fixed': self._fixed_lot_size,
            'risk_based': self._risk_based_lot_size,
            'kelly_criterion': self._kelly_criterion_lot_size,
            'volatility_based': self._volatility_based_lot_size
        }
        self.current_day_stats = {
            'daily_loss': 0.0,
            'daily_trades': 0,
            'consecutive_losses': 0,
            'open_positions': 0
        }
        self.last_reset_date = datetime.now().date()
        
    def reset_daily_stats(self):
        """إعادة تعيين إحصائيات اليوم"""
        current_date = datetime.now().date()
        if current_date != self.last_reset_date:
            self.current_day_stats = {
                'daily_loss': 0.0,
                'daily_trades': 0,
                'consecutive_losses': 0,
                'open_positions': 0
            }
            self.last_reset_date = current_date
            logger.info("🔄 تم إعادة تعيين إحصائيات إدارة المخاطر اليومية")
    
    def check_trade_risk(self, signal: str, confidence: float, account_balance: float, 
                        open_positions: int, market_volatility: float = 0.01,
                        strategy_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]: # ✅ **تحديث: إضافة strategy_params**
        """التحقق من مخاطر الصفقة"""
        try:
            # إعادة تعيين الإحصائيات اليومية إذا لزم الأمر
            self.reset_daily_stats()
            
            # التحقق من حدود اليوم
            if self.current_day_stats['daily_trades'] >= self.daily_risk_limits['max_daily_trades']:
                return {
                    'approved': False,
                    'reason': 'تم بلوغ الحد الأقصى للصفقات اليومية',
                    'risk_percent': 0.0
                }
            
            if self.current_day_stats['consecutive_losses'] >= self.daily_risk_limits['max_consecutive_losses']:
                return {
                    'approved': False,
                    'reason': 'تم بلوغ الحد الأقصى للخسائر المتتالية',
                    'risk_percent': 0.0
                }
            
            if open_positions >= self.daily_risk_limits['max_open_positions']:
                return {
                    'approved': False,
                    'reason': 'تم بلوغ الحد الأقصى للصفقات المفتوحة',
                    'risk_percent': 0.0
                }
            
            # التحقق من الثقة في الإشارة
            # ✅ **تحديث: استخدام MIN_CONFIDENCE_THRESHOLD من trading_config**
            if confidence < MIN_CONFIDENCE_THRESHOLD:
                return {
                    'approved': False,
                    'reason': f'ثقة الإشارة منخفضة جداً (أقل من {MIN_CONFIDENCE_THRESHOLD})',
                    'risk_percent': 0.0
                }
            
            # تحديد نسبة المخاطر بناءً على الثقة والظروف
            base_risk = 1.0  # 1% من الرصيد كأساس
            
            # تعديل نسبة المخاطر بناءً على الثقة
            if confidence >= 0.8:
                risk_percent = base_risk * 1.5  # زيادة المخاطر للإشارات القوية
            elif confidence >= 0.7:
                risk_percent = base_risk * 1.2
            elif confidence >= 0.6:
                risk_percent = base_risk
            else:
                risk_percent = base_risk * 0.8  # تقليل المخاطر للإشارات الضعيفة
            
            # تعديل نسبة المخاطر بناءً على التقلب
            if market_volatility > 0.02:  # تقلب عالي
                risk_percent *= 0.7  # تقليل المخاطر
            elif market_volatility < 0.005:  # تقلب منخفض
                risk_percent *= 1.2  # زيادة المخاطر
            
            # التحقق من حد الخسارة اليومية
            max_daily_loss_amount = account_balance * self.daily_risk_limits['max_daily_loss']
            if self.current_day_stats['daily_loss'] >= max_daily_loss_amount:
                return {
                    'approved': False,
                    'reason': 'تم بلوغ حد الخسارة اليومية',
                    'risk_percent': 0.0
                }
            
            # تحديد SL و TP بناءً على ظروف السوق أو استراتيجية التداول
            sl_pips = INITIAL_TEST_TRADE['sl_pips']
            tp_pips = INITIAL_TEST_TRADE['tp_pips']
            
            # ✅ **تحديث: استخدام معلمات الاستراتيجية إذا كانت متاحة**
            if strategy_params:
                # محاولة الحصول على TP/SL الديناميكي من الاستراتيجية
                sl_multiplier = strategy_params.get('sl_atr_multiplier', 1.5)
                tp_multiplier = strategy_params.get('tp_atr_multiplier', 2.0)
                # إذا كانت هناك قيم محسوبة مسبقًا، استخدمها
                if 'stop_loss_pips' in strategy_params and strategy_params['stop_loss_pips'] > 0:
                    sl_pips = strategy_params['stop_loss_pips']
                if 'take_profit_pips' in strategy_params and strategy_params['take_profit_pips'] > 0:
                    tp_pips = strategy_params['take_profit_pips']
                # أو تعديلها بناءً على مضاعفات ATR
                elif market_volatility > 0:
                    sl_pips = int(INITIAL_TEST_TRADE['sl_pips'] * sl_multiplier)
                    tp_pips = int(INITIAL_TEST_TRADE['tp_pips'] * tp_multiplier)
            
            # تعديل SL و TP بناءً على التقلب (إذا لم تكن من الاستراتيجية)
            if market_volatility > 0.02 and 'stop_loss_pips' not in (strategy_params or {}):
                sl_pips = int(sl_pips * 1.5)
                tp_pips = int(tp_pips * 1.5)
            elif market_volatility < 0.005 and 'take_profit_pips' not in (strategy_params or {}):
                sl_pips = int(sl_pips * 0.8)
                tp_pips = int(tp_pips * 0.8)
            
            # تسجيل التاريخ
            risk_check = {
                'approved': True,
                'reason': 'الصفقة مقبولة',
                'risk_percent': risk_percent,
                'sl_pips': sl_pips,
                'tp_pips': tp_pips,
                'timestamp': datetime.now().isoformat()
            }
            
            self.risk_history.append(risk_check)
            return risk_check
            
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من مخاطر الصفقة: {str(e)}")
            return {
                'approved': False,
                'reason': f'خطأ في التحقق من المخاطر: {str(e)}',
                'risk_percent': 0.0
            }
    
    def calculate_lot_size(self, account_balance: float, risk_percent: float, 
                          sl_pips: float = 25.0, symbol_point: float = 0.01) -> float:
        """حساب حجم الصفقة"""
        try:
            # حساب المبلغ المسموح بهخاطر
            risk_amount = account_balance * (risk_percent / 100)
            
            # ✅ **التصحيح: استخدام POINT_VALUE_PER_LOT بشكل صحيح**
            # POINT_VALUE_PER_LOT هو القيمة بالدولار لكل نقطة عند اللوت 1.0
            # قيمة الخسارة لكل نقطة عند اللوت 1.0 = POINT_VALUE_PER_LOT
            # قيمة الخسارة عند اللوت مخصص = lot_size * sl_pips * POINT_VALUE_PER_LOT
            # إذا أردنا أن تكون قيمة الخسارة = risk_amount:
            # risk_amount = lot_size * sl_pips * POINT_VALUE_PER_LOT
            # lot_size = risk_amount / (sl_pips * POINT_VALUE_PER_LOT)
            
            if sl_pips <= 0 or POINT_VALUE_PER_LOT <= 0:
                logger.warning("⚠️ قيمة SL أو POINT_VALUE_PER_LOT غير صحيحة، استخدام LOT_SIZE الافتراضي")
                return LOT_SIZE
                
            lot_size = risk_amount / (sl_pips * POINT_VALUE_PER_LOT)
            
            # تقريب إلى أقرب قيمة مسموحة (عادة مضاعفات 0.01)
            lot_size = round(lot_size, 2)
            
            # التأكد من الحدود الدنيا والقصوى
            lot_size = max(0.01, min(lot_size, 1.0))  # بين 0.01 و 1.0
            
            logger.debug(f"🧮 حساب حجم الصفقة: رصيد={account_balance}, مخاطر={risk_percent}%, حجم={lot_size}")
            return lot_size
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب حجم الصفقة: {str(e)}")
            return LOT_SIZE  # العودة إلى الحجم الافتراضي
    
    def _fixed_lot_size(self, account_balance: float, **kwargs) -> float:
        """حجم صفقة ثابت"""
        return LOT_SIZE
    
    def _risk_based_lot_size(self, account_balance: float, risk_percent: float = 1.0, 
                           sl_pips: float = 25.0, **kwargs) -> float:
        """حجم صفقة مبني على المخاطر"""
        return self.calculate_lot_size(account_balance, risk_percent, sl_pips)
    
    def _kelly_criterion_lot_size(self, account_balance: float, win_rate: float = 0.6, 
                                profit_factor: float = 1.5, **kwargs) -> float:
        """حجم صفقة مبني على معيار كيلي"""
        try:
            if win_rate <= 0 or profit_factor <= 0:
                return LOT_SIZE
            
            # معيار كيلي: f* = (bp - q) / b
            # حيث: b = عامل الربح, p = معدل الربح, q = 1 - p
            b = profit_factor
            p = win_rate
            q = 1 - p
            
            kelly_fraction = (b * p - q) / b if b > 0 else 0
            kelly_fraction = max(0, min(kelly_fraction, 0.25))  # تحديد أقصى 25%
            
            lot_size = LOT_SIZE * (kelly_fraction / 0.01)  # تحويل إلى نسبة من اللوت الافتراضي
            lot_size = max(0.01, min(lot_size, 1.0))
            
            return lot_size
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب حجم صفقة كيلي: {str(e)}")
            return LOT_SIZE
    
    def _volatility_based_lot_size(self, account_balance: float, volatility: float = 0.01, 
                                 **kwargs) -> float:
        """حجم صفقة مبني على التقلب"""
        try:
            # تقليل حجم الصفقة مع زيادة التقلب
            base_lot = LOT_SIZE
            adjustment_factor = max(0.1, min(1.0 / (1.0 + volatility * 100), 1.0))
            lot_size = base_lot * adjustment_factor
            lot_size = max(0.01, min(lot_size, 1.0))
            
            return lot_size
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب حجم صفقة التقلب: {str(e)}")
            return LOT_SIZE
    
    def update_position_stats(self, is_win: bool, profit: float, position_count: int):
        """تحديث إحصائيات الصفقات"""
        try:
            self.reset_daily_stats()
            
            # تحديث عدد الصفقات اليومية
            self.current_day_stats['daily_trades'] += 1
            
            # تحديث الخسائر اليومية
            if profit < 0:
                self.current_day_stats['daily_loss'] += abs(profit)
                self.current_day_stats['consecutive_losses'] += 1
            else:
                self.current_day_stats['consecutive_losses'] = 0
            
            # تحديث عدد المراكز المفتوحة
            self.current_day_stats['open_positions'] = position_count
            
            # تسجيل التاريخ
            self.risk_history.append({
                'action': 'position_update',
                'is_win': is_win,
                'profit': profit,
                'position_count': position_count,
                'timestamp': datetime.now().isoformat()
            })
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث إحصائيات الصفقات: {str(e)}")
    
    def check_daily_limits(self, account_balance: float) -> Dict[str, Any]:
        """التحقق من حدود اليوم"""
        try:
            self.reset_daily_stats()
            
            max_daily_loss_amount = account_balance * self.daily_risk_limits['max_daily_loss']
            remaining_loss = max_daily_loss_amount - self.current_day_stats['daily_loss']
            remaining_trades = self.daily_risk_limits['max_daily_trades'] - self.current_day_stats['daily_trades']
            remaining_positions = self.daily_risk_limits['max_open_positions'] - self.current_day_stats['open_positions']
            remaining_consecutive_losses = self.daily_risk_limits['max_consecutive_losses'] - self.current_day_stats['consecutive_losses']
            
            limits_status = {
                'daily_loss_limit': {
                    'used': self.current_day_stats['daily_loss'],
                    'limit': max_daily_loss_amount,
                    'remaining': max(0, remaining_loss),
                    'percentage_used': (self.current_day_stats['daily_loss'] / max_daily_loss_amount * 100) if max_daily_loss_amount > 0 else 0
                },
                'daily_trades_limit': {
                    'used': self.current_day_stats['daily_trades'],
                    'limit': self.daily_risk_limits['max_daily_trades'],
                    'remaining': max(0, remaining_trades)
                },
                'open_positions_limit': {
                    'used': self.current_day_stats['open_positions'],
                    'limit': self.daily_risk_limits['max_open_positions'],
                    'remaining': max(0, remaining_positions)
                },
                'consecutive_losses_limit': {
                    'used': self.current_day_stats['consecutive_losses'],
                    'limit': self.daily_risk_limits['max_consecutive_losses'],
                    'remaining': max(0, remaining_consecutive_losses)
                }
            }
            
            return limits_status
            
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من حدود اليوم: {str(e)}")
            return {}
    
    def calculate_position_risk(self, entry_price: float, sl_price: float, lot_size: float, 
                              symbol_point: float = 0.01) -> float:
        """حساب مخاطر الصفقة"""
        try:
            # حساب عدد النقاط في SL
            pips_risk = abs(entry_price - sl_price) / symbol_point
            
            # حساب المخاطر بالدولار
            # استخدام المتغير الصحيح POINT_VALUE_PER_LOT
            dollar_risk = pips_risk * lot_size * POINT_VALUE_PER_LOT
            
            return dollar_risk
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب مخاطر الصفقة: {str(e)}")
            return 0.0
    
    def calculate_risk_reward_ratio(self, sl_pips: float, tp_pips: float) -> float:
        """حساب نسبة المخاطر مقابل المكافآت"""
        try:
            if sl_pips <= 0:
                return float('inf')
            
            ratio = tp_pips / sl_pips
            return ratio
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب نسبة المخاطر مقابل المكافآت: {str(e)}")
            return 0.0
    
    def get_risk_summary(self) -> Dict[str, Any]:
        """الحصول على ملخص المخاطر"""
        try:
            self.reset_daily_stats()
            
            # حساب الإحصائيات من التاريخ
            recent_risks = list(self.risk_history)[-50:] if self.risk_history else []
            approved_trades = [r for r in recent_risks if r.get('approved', False)]
            rejected_trades = [r for r in recent_risks if not r.get('approved', True)]
            
            summary = {
                'current_day_stats': self.current_day_stats.copy(),
                'daily_limits': self.daily_risk_limits.copy(),
                'recent_checks': len(recent_risks),
                'approved_trades': len(approved_trades),
                'rejected_trades': len(rejected_trades),
                'approval_rate': len(approved_trades) / len(recent_risks) * 100 if recent_risks else 0,
                'last_reset_date': self.last_reset_date.isoformat()
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على ملخص المخاطر: {str(e)}")
            return {}
    
    def adjust_risk_limits(self, new_limits: Dict[str, Any]):
        """تعديل حدود المخاطر"""
        try:
            self.daily_risk_limits.update(new_limits)
            logger.info(f"⚙️ تم تعديل حدود المخاطر: {new_limits}")
        except Exception as e:
            logger.error(f"❌ خطأ في تعديل حدود المخاطر: {str(e)}")
    
    def emergency_stop_check(self, account_balance: float, equity: float, 
                           margin_level: float) -> Dict[str, Any]:
        """التحقق من إيقاف الطوارئ"""
        try:
            stop_reasons = []
            
            # التحقق من مستوى الهامش
            if margin_level < 100:  # أقل من 100%
                stop_reasons.append('مستوى الهامش منخفض جداً')
            
            # التحقق من الرصيد مقابل حقوق الملكية
            if equity > 0 and (account_balance - equity) / equity > 0.2:  # خسارة أكثر من 20%
                stop_reasons.append('خسارة كبيرة في الحساب')
            
            # التحقق من عدد الصفقات المتتالية الخاسرة
            if self.current_day_stats['consecutive_losses'] >= 3:
                stop_reasons.append('عدد الصفقات الخاسرة المتتالية عالي')
            
            emergency_stop = len(stop_reasons) > 0
            
            check_result = {
                'emergency_stop': emergency_stop,
                'reasons': stop_reasons,
                'margin_level': margin_level,
                'balance_equity_diff': account_balance - equity,
                'consecutive_losses': self.current_day_stats['consecutive_losses']
            }
            
            if emergency_stop:
                logger.warning(f"⚠️ إيقاف طوارئ مطلوب: {stop_reasons}")
            
            return check_result
            
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من إيقاف الطوارئ: {str(e)}")
            return {'emergency_stop': False, 'reasons': []}

# إنشاء نسخة عامة للاستخدام
risk_manager = RiskManager()

def get_risk_manager() -> RiskManager:
    """الحصول على نسخة من مدير المخاطر"""
    return risk_manager