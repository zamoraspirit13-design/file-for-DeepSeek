# -*- coding: utf-8 -*-
"""
محرك التداول الرئيسي
Main Trading Engine
مسؤول عن الاتصال بـ MT5 وتنفيذ أوامر التداول
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
import logging
import time as time_module
from typing import Dict, List, Optional, Tuple, Any
import threading
from concurrent.futures import ThreadPoolExecutor
import warnings
import sys
warnings.filterwarnings('ignore')

# استيراد الإعدادات
from config.mt5_config import (
    SYMBOL, LOT_SIZE, MAGIC_NUMBER, 
    STOP_LOSS_PIPS, TAKE_PROFIT_PIPS,
    TRADING_HOURS_START, TRADING_HOURS_END
)
from src.data_processing.data_fetcher import get_data_fetcher
from src.monitoring.telegram_bot import get_telegram_bot
from src.trading.strategy_manager import get_strategy_manager
from src.ai_models.online_learning.online_models import get_online_trading_predictor
from src.trading.risk_management import get_risk_manager
from src.utils.logger import get_logger
# ✅ **التحديث: استيراد feature_engineering**
from src.data_processing.feature_engineering import get_feature_engineer

logger = get_logger(__name__)

class TradingEngine:
    """محرك التداول الرئيسي"""
    def __init__(self):
        self.is_running = False
        self.is_connected = False
        self.account_info = {}
        self.open_trades = {}
        self.closed_trades = []
        self.daily_stats = {
            'start_balance': 0.0,
            'current_balance': 0.0,
            'trades_count': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'total_profit': 0.0,
            'total_loss': 0.0
        }
        
        # المكونات
        self.data_fetcher = get_data_fetcher()
        self.telegram_bot = get_telegram_bot()
        # ✅ **التحديث: تهيئة strategy_manager**
        self.strategy_manager = get_strategy_manager()
        # ✅ **التحديث: تهيئة feature_engineer**
        self.feature_engineer = get_feature_engineer()
        self.risk_manager = get_risk_manager()
        self.online_predictor = get_online_trading_predictor()
        
        # الخيوط
        self.trading_thread = None
        self.monitoring_thread = None
        
        # الأقفال
        self.trading_lock = threading.Lock()
        self.account_lock = threading.Lock()
    
    def connect_to_mt5(self) -> bool:
        """الاتصال بـ MT5"""
        try:
            if not mt5.initialize():
                logger.error("❌ فشل في تهيئة MT5")
                return False
            
            # الحصول على معلومات الحساب
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("❌ فشل في الحصول على معلومات الحساب")
                return False
            
            self.account_info = {
                'login': account_info.login,
                'balance': account_info.balance,
                'equity': account_info.equity,
                'margin': account_info.margin,
                'free_margin': account_info.margin_free,
                'currency': account_info.currency
            }
            
            # تحديث إحصائيات اليوم
            self.daily_stats['start_balance'] = account_info.balance
            self.daily_stats['current_balance'] = account_info.balance
            
            self.is_connected = True
            logger.info(f"✅ تم الاتصال بـ MT5 - الحساب: {account_info.login}")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في الاتصال بـ MT5: {str(e)}")
            return False
    
    def disconnect_from_mt5(self):
        """قطع الاتصال بـ MT5"""
        try:
            mt5.shutdown()
            self.is_connected = False
            logger.info("🔌 تم قطع الاتصال بـ MT5")
        except Exception as e:
            logger.error(f"❌ خطأ في قطع الاتصال بـ MT5: {str(e)}")
    
    def is_trading_time(self) -> bool:
        """التحقق من وقت التداول"""
        try:
            current_time = datetime.now().time()
            start_time = datetime.strptime(TRADING_HOURS_START, "%H:%M").time()
            end_time = datetime.strptime(TRADING_HOURS_END, "%H:%M").time()
            
            # التحقق من أن الوقت ضمن ساعات التداول
            if start_time <= end_time:
                return start_time <= current_time <= end_time
            else:
                # التعامل مع فترة الليل (مثلاً من 22:00 إلى 06:00)
                return current_time >= start_time or current_time <= end_time
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من وقت التداول: {str(e)}")
            return True  # السماح بالتداول في حالة الخطأ
    
    def update_account_info(self):
        """تحديث معلومات الحساب"""
        try:
            with self.account_lock:
                account_info = mt5.account_info()
                if account_info:
                    self.account_info.update({
                        'balance': account_info.balance,
                        'equity': account_info.equity,
                        'margin': account_info.margin,
                        'free_margin': account_info.margin_free
                    })
                    self.daily_stats['current_balance'] = account_info.balance
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث معلومات الحساب: {str(e)}")
    
    def get_current_price(self) -> Optional[Dict[str, float]]:
        """الحصول على السعر الحالي"""
        try:
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick:
                return {
                    'bid': tick.bid,
                    'ask': tick.ask,
                    'last': tick.last,
                    'time': tick.time
                }
            return None
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على السعر الحالي: {str(e)}")
            return None
    
    def get_market_data(self, timeframe: str = 'M1', count: int = 100) -> Optional[pd.DataFrame]:
        """جلب بيانات السوق"""
        try:
            # تحويل timeframe إلى تنسيق MT5
            tf_map = {
                'M1': mt5.TIMEFRAME_M1,
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'M30': mt5.TIMEFRAME_M30,
                'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4,
                'D1': mt5.TIMEFRAME_D1
            }
            
            mt5_timeframe = tf_map.get(timeframe, mt5.TIMEFRAME_M1)
            
            # جلب البيانات
            rates = mt5.copy_rates_from_pos(SYMBOL, mt5_timeframe, 0, count)
            if rates is None or len(rates) == 0:
                return None
            
            # تحويل إلى DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            
            return df
        except Exception as e:
            logger.error(f"❌ خطأ في جلب بيانات السوق: {str(e)}")
            return None
    
    def calculate_dynamic_sl_tp(self, order_type: str, price: float, features: np.ndarray, 
                               strategy_params: Dict[str, Any] = None,
                               indicator_mapping: Dict[str, int] = None) -> Tuple[float, float]:
        """
        حساب TP و SL الديناميكي بناءً على المؤشرات ومعلمات الاستراتيجية
        """
        try:
            # استخدام المعلمات الافتراضية إذا لم يتم توفير معلمات استراتيجية
            if strategy_params is None:
                strategy_params = {
                    'stop_loss_pips': 25,
                    'take_profit_pips': 30,
                    'sl_atr_multiplier': 1.5,
                    'tp_atr_multiplier': 2.0
                }
            
            # الحصول على مضاعفات ATR من معلمات الاستراتيجية
            sl_multiplier = strategy_params.get('sl_atr_multiplier', 1.5)
            tp_multiplier = strategy_params.get('tp_atr_multiplier', 2.0)
            
            # حساب ATR ديناميكي إذا كانت الميزات تحتوي على بيانات ATR
            atr_value = self._extract_atr_from_features(features, indicator_mapping)
            
            if atr_value is not None and atr_value > 0:
                # استخدام ATR لحساب SL/TP
                point = mt5.symbol_info(SYMBOL).point
                atr_pips = atr_value / point
                
                sl_pips = atr_pips * sl_multiplier
                tp_pips = atr_pips * tp_multiplier
            else:
                # استخدام القيم الثابتة من الاستراتيجية
                sl_pips = strategy_params.get('stop_loss_pips', 25)
                tp_pips = strategy_params.get('take_profit_pips', 30)
            
            # تحويل النقاط إلى أسعار
            if order_type == 'BUY':
                sl_price = price - (sl_pips * mt5.symbol_info(SYMBOL).point)
                tp_price = price + (tp_pips * mt5.symbol_info(SYMBOL).point)
            else:  # SELL
                sl_price = price + (sl_pips * mt5.symbol_info(SYMBOL).point)
                tp_price = price - (tp_pips * mt5.symbol_info(SYMBOL).point)
            
            logger.debug(f"📊 SL/TP ديناميكي: SL={sl_pips:.2f} نقطة, TP={tp_pips:.2f} نقطة")
            return sl_price, tp_price
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب TP/SL الديناميكي: {str(e)}")
            # العودة إلى القيم الافتراضية
            point = mt5.symbol_info(SYMBOL).point
            if order_type == 'BUY':
                sl_price = price - (25 * point)
                tp_price = price + (30 * point)
            else:
                sl_price = price + (25 * point)
                tp_price = price - (30 * point)
            return sl_price, tp_price

    def _extract_atr_from_features(self, features: np.ndarray, indicator_mapping: Dict[str, int]) -> Optional[float]:
        """استخراج قيمة ATR من مصفوفة الميزات باستخدام خريطة المؤشرات"""
        try:
            if features is None or len(features) == 0 or indicator_mapping is None:
                return None
                
            # افتراض أن آخر صف يحتوي على أحدث الميزات
            if features.ndim == 1:
                latest_features = features
            else:
                latest_features = features[-1] if len(features) > 0 else np.zeros(len(indicator_mapping))
            
            # البحث عن مؤشر ATR في الخريطة
            atr_index = indicator_mapping.get('atr')
            if atr_index is None:
                # البحث بالاسم الجزئي
                for key, idx in indicator_mapping.items():
                    if 'atr' in key.lower() and idx < len(latest_features):
                        atr_index = idx
                        break
            
            if atr_index is not None and len(latest_features) > atr_index:
                atr_value = float(latest_features[atr_index])
                return atr_value if atr_value > 0 else None
                
            return None
            
        except Exception as e:
            logger.error(f"❌ خطأ في استخراج ATR: {str(e)}")
            return None
    
    def open_trade(self, order_type: str, volume: float, sl_pips: int = None, tp_pips: int = None, comment: str = "") -> Optional[Dict[str, Any]]:
        """فتح صفقة تداول"""
        try:
            # التحقق من الاتصال
            if not self.is_connected:
                logger.error("❌ غير متصل بـ MT5")
                return None
            
            # الحصول على السعر الحالي
            price_info = self.get_current_price()
            if not price_info:
                logger.error("❌ فشل في الحصول على السعر الحالي")
                return None
            
            # تحديد السعر والانحراف
            price = price_info['ask'] if order_type == 'BUY' else price_info['bid']
            
            # استخدام SL/TP المقدم أو الحساب التلقائي
            if sl_pips is not None and tp_pips is not None:
                point = mt5.symbol_info(SYMBOL).point
                if order_type == 'BUY':
                    sl_price = price - (sl_pips * point)
                    tp_price = price + (tp_pips * point)
                else:  # SELL
                    sl_price = price + (sl_pips * point)
                    tp_price = price - (tp_pips * point)
            else:
                # الحصول على معلمات الاستراتيجية النشطة
                active_strategy = self.strategy_manager.get_active_strategy()
                strategy_params = active_strategy.parameters if active_strategy else {}
                
                # حساب SL/TP ديناميكي
                # ✅ **التحديث: تمرير خريطة المؤشرات**
                sl_price, tp_price = self.calculate_dynamic_sl_tp(order_type, price, None, strategy_params, self.feature_engineer.get_indicator_mapping())
            
            # تحديد طرق الملء المتاحة
            symbol_info = mt5.symbol_info(SYMBOL)
            if not symbol_info:
                logger.error("❌ فشل في الحصول على معلومات الرمز")
                return None
            
            filling_modes = [
                mt5.ORDER_FILLING_IOC,
                mt5.ORDER_FILLING_FOK,
                mt5.ORDER_FILLING_RETURN
            ]
            
            # محاولة فتح الصفقة مع طرق الملء المختلفة
            for filling_mode in filling_modes:
                request = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": SYMBOL,
                    "volume": volume,
                    "type": mt5.ORDER_TYPE_BUY if order_type == 'BUY' else mt5.ORDER_TYPE_SELL,
                    "price": price,
                    "sl": sl_price,
                    "tp": tp_price,
                    "deviation": 20,
                    "magic": MAGIC_NUMBER,
                    "comment": comment,
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": filling_mode,
                }
                
                # إرسال الطلب
                result = mt5.order_send(request)
                if result is None:
                    logger.error("❌ فشل في إرسال طلب فتح الصفقة")
                    continue
                
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    # ✅ تم فتح الصفقة بنجاح
                    trade_info = {
                        'ticket': result.order,
                        'order_type': order_type,
                        'volume': volume,
                        'open_price': price,
                        'sl_price': sl_price,
                        'tp_price': tp_price,
                        'open_time': datetime.now(),
                        'comment': comment,
                        'status': 'OPEN'
                    }
                    
                    # تخزين معلومات الصفقة
                    self.open_trades[result.order] = trade_info
                    
                    # تحديث الإحصائيات
                    with self.account_lock:
                        self.daily_stats['trades_count'] += 1
                    
                    logger.info(f"✅ تم فتح الصفقة: {result.order} - {order_type} {volume} {SYMBOL}")
                    return trade_info
            
            logger.error("❌ فشل في فتح الصفقة بعد محاولة جميع طرق الملء")
            return None
        except Exception as e:
            logger.error(f"❌ خطأ في فتح الصفقة: {str(e)}")
            return None
    
    def close_trade(self, ticket: int) -> bool:
        """إغلاق صفقة"""
        try:
            # التحقق من وجود الصفقة
            if ticket not in self.open_trades:
                logger.warning(f"⚠️ الصفقة {ticket} غير موجودة")
                return False
            
            trade = self.open_trades[ticket]
            
            # الحصول على معلومات الصفقة من MT5
            positions = mt5.positions_get(ticket=ticket)
            if not positions or len(positions) == 0:
                logger.warning(f"⚠️ الصفقة {ticket} غير مفتوحة في MT5")
                # إزالة الصفقة من القائمة المحلية
                del self.open_trades[ticket]
                return False
            
            position = positions[0]
            
            # الحصول على السعر الحالي للإغلاق
            price_info = self.get_current_price()
            if not price_info:
                logger.error("❌ فشل في الحصول على السعر الحالي للإغلاق")
                return False
            
            # تحديد السعر
            price = price_info['bid'] if trade['order_type'] == 'BUY' else price_info['ask']
            
            # تحديد طرق الملء المتاحة
            filling_modes = [
                mt5.ORDER_FILLING_IOC,
                mt5.ORDER_FILLING_FOK,
                mt5.ORDER_FILLING_RETURN
            ]
            
            # إعداد طلب الإغلاق
            for filling_mode in filling_modes:
                request = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": SYMBOL,
                    'volume': trade['volume'],
                    "type": mt5.ORDER_TYPE_SELL if trade['order_type'] == 'BUY' else mt5.ORDER_TYPE_BUY,
                    "position": ticket,
                    "price": price,
                    "deviation": 20,
                    "magic": MAGIC_NUMBER,
                    "comment": f"Close_{trade['comment']}",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": filling_mode,
                }
                
                # إرسال الطلب
                result = mt5.order_send(request)
                if result is None:
                    logger.error("❌ فشل في إرسال طلب إغلاق الصفقة")
                    continue
                
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    # ✅ تم إغلاق الصفقة بنجاح
                    trade['status'] = 'CLOSED'
                    trade['close_time'] = datetime.now()
                    trade['close_price'] = price
                    
                    # نقل الصفقة إلى المغلقة
                    self.closed_trades.append(trade)
                    del self.open_trades[ticket]
                    
                    logger.info(f"✅ تم إغلاق الصفقة: {ticket}")
                    return True
            
            logger.error("❌ فشل في إغلاق الصفقة بعد محاولة جميع طرق الملء")
            return False
        except Exception as e:
            logger.error(f"❌ خطأ في إغلاق الصفقة: {str(e)}")
            return False
    
    def close_all_trades(self):
        """إغلاق جميع الصفقات"""
        try:
            tickets = list(self.open_trades.keys())
            for ticket in tickets:
                self.close_trade(ticket)
            logger.info("✅ تم إغلاق جميع الصفقات")
        except Exception as e:
            logger.error(f"❌ خطأ في إغلاق جميع الصفقات: {str(e)}")
    
    def sync_open_trades(self):
        """مزامنة الصفقات المفتوحة"""
        try:
            # جلب الصفقات المفتوحة من MT5
            mt5_positions = mt5.positions_get(symbol=SYMBOL)
            if mt5_positions is None:
                return
            
            mt5_ticket_set = {pos.ticket for pos in mt5_positions}
            
            # التحقق من الصفقات المغلقة يدوياً
            for ticket, trade in list(self.open_trades.items()):
                if ticket not in mt5_ticket_set:
                    # الصفقة تم إغلاقها خارجياً
                    logger.info(f"🔄 تم اكتشاف إغلاق خارجي للصفقة: {ticket}")
                    
                    # تحديث الصفقة
                    trade['status'] = 'CLOSED'
                    trade['close_time'] = datetime.now()
                    
                    # جلب معلومات الصفقة من MT5
                    position_history = mt5.history_orders_get(
                        date_from=datetime.now() - timedelta(days=1),
                        date_to=datetime.now()
                    )
                    if position_history is not None:
                        for order in position_history:
                            if order.position_id == ticket:
                                trade['close_price'] = order.price
                                # يمكن إضافة حساب الربح/الخسارة هنا إذا كانت متوفرة
                                break
                    
                    # نقل الصفقة إلى المغلقة
                    self.closed_trades.append(trade)
                    del self.open_trades[ticket]
                    
                    # إرسال إشعار تليجرام
                    self.telegram_bot.send_trade_closed_message(trade)
        except Exception as e:
            logger.error(f"❌ خطأ في مزامنة الصفقات المفتوحة: {str(e)}")
    
    # ✅ **الدالة المحدثة: تنفيذ استراتيجية التداول باستخدام strategy_manager**
    def execute_trading_strategy(self) -> bool:
        """تنفيذ استراتيجية التداول"""
        try:
            # التحقق من وقت التداول
            if not self.is_trading_time():
                return False
            
            # تحديث معلومات الحساب
            self.update_account_info()
            
            # مزامنة الصفقات المفتوحة
            self.sync_open_trades()
            
            # جلب بيانات السوق
            market_data = self.get_market_data(timeframe='M1', count=200)
            if market_data is None or len(market_data) < 50:
                logger.warning("⚠️ بيانات السوق غير كافية")
                return False
            
            # ✅ **التحديث: إنشاء المؤشرات باستخدام feature_engineer**
            # نستخدم feature_engineer لإنشاء المؤشرات من البيانات الخام
            engineered_data = self.feature_engineer.create_features(market_data)
            
            # تحضير الميزات للتنبؤ
            # ✅ **التحديث: التأكد من أن الميزات متوافقة مع strategy_manager**
            # نستخدم الأعمدة الرقمية من البيانات المهندسة كميزات
            feature_columns = engineered_data.select_dtypes(include=[np.number]).columns
            features = engineered_data[feature_columns].tail(100).values  # آخر 100 نقطة
            
            # ✅ **التحديث: تمرير خريطة المؤشرات إلى strategy_manager**
            indicator_mapping = self.feature_engineer.get_indicator_mapping()
            self.strategy_manager.feature_columns = list(feature_columns) # تعيين أسماء الأعمدة
            
            # ✅ **التحديث: استخدام strategy_manager للحصول على إشارة التداول**
            # بدلاً من الاعتماد فقط على online_predictor
            try:
                # ✅ **التحديث: التحقق من وجود استراتيجية نشطة**
                active_strategy = self.strategy_manager.get_active_strategy()
                if active_strategy is None:
                    logger.info("🏗️ لا توجد استراتيجية نشطة، سيتم إنشاء استراتيجية أولية...")
                    init_success = self.strategy_manager.create_initial_strategy()
                    if not init_success:
                        logger.error("❌ فشل في إنشاء الاستراتيجية الأولية")
                        return False
                    active_strategy = self.strategy_manager.get_active_strategy()
                
                # ✅ **التحديث: استخدام analyze_pattern_based_strategy إذا كانت الاستراتيجية من النوع الجديد**
                if hasattr(active_strategy, 'parameters') and 'buy_rules' in active_strategy.parameters:
                    logger.debug("🧠 استخدام استراتيجية مبنية على الأنماط...")
                    signal_data = self.strategy_manager.analyze_pattern_based_strategy(features, indicator_mapping)
                else:
                    # استخدام الإشارة التقليدية إذا لم تكن استراتيجية الأنماط متوفرة
                    logger.debug("🧠 استخدام استراتيجية الإشارة التقليدية...")
                    signal_data = self.strategy_manager.get_ensemble_trading_signal(features)
                
                signal = signal_data.get('signal', 'HOLD')
                confidence = signal_data.get('confidence', 0.0)
                
                # الحصول على معلمات الاستراتيجية النشطة
                if active_strategy:
                    strategy_params = active_strategy.parameters
                    confidence_threshold = strategy_params.get('confidence_threshold', 0.0) # قد تكون 0.0 للسماح بجميع الإشارات
                else:
                    # استخدام قيم افتراضية إذا لم توجد استراتيجية نشطة
                    confidence_threshold = 0.0
                    strategy_params = {}
                
                # ✅ **تم التعديل: طباعة الرسالة فقط إذا كانت الإشارة ليست HOLD**
                if signal != "HOLD":
                    logger.info(f"🧠 إشارة من الاستراتيجية النشطة ({active_strategy.name if active_strategy else 'None'}): {signal}, الثقة: {confidence:.2f}")
                else:
                    # يمكنك اختيار تسجيلها كـ DEBUG إذا أردت تتبعها دون إزعاج
                    logger.debug(f"🧠 (تم تجاهل) إشارة من الاستراتيجية النشطة ({active_strategy.name if active_strategy else 'None'}): {signal}, الثقة: {confidence:.2f}")
            except Exception as strategy_error:
                logger.error(f"❌ خطأ في الحصول على إشارة التداول من strategy_manager: {strategy_error}")
                return False
            
            # تنفيذ الصفقة بناءً على الإشارة
            if signal in ['BUY', 'SELL']: # && confidence >= confidence_threshold: // تم إزالة شرط الثقة لتجربة جميع الإشارات
                # حساب TP/SL الديناميكي باستخدام معلمات الاستراتيجية
                price_info = self.get_current_price()
                if price_info:
                    current_price = price_info['ask'] if signal == 'BUY' else price_info['bid']
                    sl_price, tp_price = self.calculate_dynamic_sl_tp(
                        signal, current_price, features, strategy_params, indicator_mapping # ✅ **التحديث: تمرير خريطة المؤشرات**
                    )
                    
                    # فتح الصفقة
                    final_comment = f"STRATEGY_{signal}_{confidence:.2f}"
                    trade = self.open_trade(
                        order_type=signal,
                        volume=LOT_SIZE,
                        sl_pips=0,  # سيتم حسابها تلقائياً من السعر
                        tp_pips=0,  # سيتم حسابها تلقائياً من السعر
                        comment=final_comment
                    )
                    
                    if trade is not None:
                        # تحديث SL/TP بالسعر المحسوب
                        trade['sl_price'] = sl_price
                        trade['tp_price'] = tp_price
                        
                        # إرسال إشعار تليجرام
                        self.telegram_bot.send_trade_opened_message(trade)
                        return True
                    else:
                        logger.error("❌ فشل في فتح الصفقة")
                        return False
                else:
                    logger.error("❌ فشل في الحصول على السعر الحالي")
                    return False
            else:
                logger.debug(f"⏸️ لا توجد إشارة تداول قوية - الإشارة: {signal}, الثقة: {confidence:.2f}")
                return False
        except Exception as e:
            logger.error(f"❌ خطأ في تنفيذ استراتيجية التداول: {str(e)}")
            return False
    
    def monitor_open_trades(self):
        """مراقبة الصفقات المفتوحة"""
        try:
            # تحديث معلومات الحساب
            self.update_account_info()
            
            # مزامنة الصفقات المفتوحة
            self.sync_open_trades()
            
            # يمكن إضافة منطق مراقبة إضافي هنا
            # مثل تحديث TP/SL الديناميكي أو إغلاق الصفقات بناءً على شروط معينة
            
        except Exception as e:
            logger.error(f"❌ خطأ في مراقبة الصفقات المفتوحة: {str(e)}")
    
    def send_daily_report(self):
        """إرسال تقرير يومي"""
        try:
            # تحديث إحصائيات اليوم
            self.update_daily_stats()
            
            # إعداد رسالة التقرير
            report_message = (
                f"📊 *تقرير نهاية اليوم*\n"
                f"💰 رصيد الافتتاح: ${self.daily_stats['start_balance']:.2f}\n"
                f"💰 الرصيد الحالي: ${self.daily_stats['current_balance']:.2f}\n"
                f"📈 عدد الصفقات: {self.daily_stats['trades_count']}\n"
                f"✅ الصفقات الرابحة: {self.daily_stats['winning_trades']}\n"
                f"❌ الصفقات الخاسرة: {self.daily_stats['losing_trades']}\n"
                f"💵 إجمالي الربح: ${self.daily_stats['total_profit']:.2f}\n"
                f"💸 إجمالي الخسارة: ${self.daily_stats['total_loss']:.2f}"
            )
            
            # إرسال التقرير عبر تليجرام
            self.telegram_bot.send_message(report_message)
            
            logger.info("📤 تم إرسال التقرير اليومي")
        except Exception as e:
            logger.error(f"❌ خطأ في إرسال التقرير اليومي: {str(e)}")
    
    def update_daily_stats(self):
        """تحديث إحصائيات اليوم"""
        try:
            # يمكن تحسين هذا الجزء لحساب الإحصائيات بدقة أكبر
            pass
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث إحصائيات اليوم: {str(e)}")
    
    def trading_loop(self):
        """حلقة التداول الرئيسية"""
        logger.info("🚀 بدء حلقة التداول الرئيسية...")
        last_daily_report = datetime.now().date()
        last_trade_check = time_module.time()
        
        while self.is_running:
            try:
                current_time = time_module.time()
                
                # تنفيذ استراتيجية التداول كل ثانية
                if current_time - last_trade_check >= 1.0:
                    self.execute_trading_strategy()
                    last_trade_check = current_time
                
                # مراقبة الصفقات المفتوحة
                self.monitor_open_trades()
                
                # إرسال التقرير اليومي في نهاية اليوم
                current_date = datetime.now().date()
                if current_date != last_daily_report and datetime.now().time() >= time(23, 55):
                    self.send_daily_report()
                    last_daily_report = current_date
                
                # النوم قليلاً لتجنب الحمل الزائد
                time_module.sleep(0.1)
            except Exception as e:
                logger.error(f"❌ خطأ في حلقة التداول: {str(e)}")
                time_module.sleep(5)
    
    def start_trading(self) -> bool:
        """بدء التداول"""
        try:
            if self.is_running:
                logger.warning("⚠️ التداول قيد التشغيل بالفعل")
                return False
            
            # الاتصال بـ MT5 أولاً
            if not self.connect_to_mt5():
                logger.error("❌ فشل في الاتصال بـ MT5")
                return False
            
            # تحديث معلومات الحساب
            self.update_account_info()
            
            # تهيئة الإحصائيات اليومية
            self.daily_stats['start_balance'] = self.account_info.get('balance', 0.0)
            self.daily_stats['current_balance'] = self.account_info.get('balance', 0.0)
            
            # ✅ **التحديث: تحميل أو إنشاء الاستراتيجيات**
            strategy_load_success = self.strategy_manager.load_strategies()
            if not strategy_load_success:
                logger.warning("⚠️ فشل في تحميل الاستراتيجيات، سيتم استخدام الافتراضية")
                self.strategy_manager.initialize_strategies()
            
            # ✅ **التحديث: التأكد من وجود استراتيجية نشطة**
            if self.strategy_manager.get_active_strategy() is None:
                logger.info("🏗️ إنشاء استراتيجية أولية للتداول...")
                init_success = self.strategy_manager.create_initial_strategy()
                if not init_success:
                    logger.error("❌ فشل في إنشاء الاستراتيجية الأولية")
                    return False
            
            # إرسال رسالة بدء التشغيل عبر تليجرام
            try:
                start_message = (
                    f"🚀 *بدأ التداول*\n"
                    f"🤖 النظام: TradingAI_System\n"
                    f"💱 الرمز: {SYMBOL}\n"
                    f"💰 الرصيد: ${self.account_info.get('balance', 0.0):.2f}"
                )
                self.telegram_bot.send_message(start_message)
            except Exception as e:
                logger.error(f"❌ خطأ في إرسال رسالة بدء التشغيل: {e}")
            
            # تعيين الحالة
            self.is_running = True
            
            # بدء خيط التداول
            self.trading_thread = threading.Thread(target=self.trading_loop, daemon=True)
            self.trading_thread.start()
            
            logger.info("✅ تم بدء التداول بنجاح")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في بدء التداول: {str(e)}")
            return False
    
    def stop_trading(self) -> bool:
        """إيقاف التداول"""
        try:
            if not self.is_running:
                logger.warning("⚠️ التداول غير قيد التشغيل")
                return False
            
            logger.info("⏹️ جاري إيقاف التداول...")
            
            # إغلاق جميع الصفقات
            self.close_all_trades()
            
            # إرسال إشعار الإيقاف
            try:
                stop_message = (
                    f"⏹️ *توقف التداول*\n"
                    f"📊 الرصيد النهائي: ${self.account_info.get('balance', 0.0):.2f}"
                )
                self.telegram_bot.send_message(stop_message)
            except Exception as e:
                logger.error(f"❌ خطأ في إرسال رسالة إيقاف التداول: {e}")
            
            # إيقاف الحلقة
            self.is_running = False
            
            # انتظار انتهاء الخيط
            if self.trading_thread and self.trading_thread.is_alive():
                self.trading_thread.join(timeout=5)
            
            logger.info("✅ تم إيقاف التداول بنجاح")
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في إيقاف التداول: {str(e)}")
            return False
    
    def get_system_status(self) -> Dict[str, Any]:
        """الحصول على حالة النظام"""
        try:
            return {
                'is_running': self.is_running,
                'is_connected': self.is_connected,
                'account_info': self.account_info.copy(),
                'open_trades_count': len(self.open_trades),
                'closed_trades_count': len(self.closed_trades),
                'daily_stats': self.daily_stats.copy(),
                'trading_time': self.is_trading_time()
            }
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على حالة النظام: {str(e)}")
            return {}

# إنشاء نسخة عامة للاستخدام
trading_engine = TradingEngine()

def get_trading_engine() -> TradingEngine:
    """الحصول على نسخة من محرك التداول"""
    return trading_engine

def main():
    """الدالة الرئيسية لاختبار محرك التداول"""
    try:
        logger.info("🧪 جاري اختبار محرك التداول...")
        
        # إنشاء محرك التداول
        engine = get_trading_engine()
        
        # اختبار الاتصال بـ MT5
        if engine.connect_to_mt5():
            logger.info("✅ تم الاتصال بـ MT5 بنجاح")
            
            # اختبار جلب السعر الحالي
            price = engine.get_current_price()
            if price:
                logger.info(f"📈 السعر الحالي: Bid={price['bid']:.5f}, Ask={price['ask']:.5f}")
            
            # اختبار جلب بيانات السوق
            market_data = engine.get_market_data(count=50)
            if market_data is not None:
                logger.info(f"📊 بيانات السوق: {len(market_data)} نقطة")
            
            # قطع الاتصال
            engine.disconnect_from_mt5()
            logger.info("🔌 تم قطع الاتصال بـ MT5")
        else:
            logger.error("❌ فشل في الاتصال بـ MT5")
        
        return True
    except Exception as e:
        logger.error(f"❌ خطأ في اختبار محرك التداول: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)