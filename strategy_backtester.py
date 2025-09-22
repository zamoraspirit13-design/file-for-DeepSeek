# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple, Any
import time
import warnings
warnings.filterwarnings('ignore')

# ✅ Import required configurations and components
from config.mt5_config import SYMBOL, LOT_SIZE, POINT_VALUE_PER_LOT, DATA_LOOKBACK_DAYS, DATA_TIMEFRAME
from config.trading_config import INITIAL_TEST_TRADE
from src.data_processing.data_fetcher import get_data_fetcher
from src.backtesting.trade_recorder import TradeRecorder
from src.trading.strategy_manager import get_strategy_manager
from src.utils.logger import get_logger

# ✅ **الإصلاح الأساسي: إضافة استيراد MT5**
try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None
    print("⚠️ MetaTrader5 غير مثبت")

# ✅ **إضافة الاستيراد المطلوب**
from src.data_processing.feature_engineering import get_feature_engineer

logger = get_logger(__name__)

class StrategyBacktester:
    """اختبار خلفي يستخدم استراتيجية فعلية لإنشاء الصفقات"""

    def __init__(self):
        self.data_fetcher = get_data_fetcher()
        self.strategy_manager = get_strategy_manager()
        self.trade_recorder = TradeRecorder()
        self.historical_data = None
        self.is_running = False
        self.backtest_results = {}
        self._account_balance = None
        # ✅ **إضافة مهندس الميزات**
        self.feature_engineer = get_feature_engineer()
        self.feature_mapping = {}

    @property
    def account_balance(self) -> float:
        """الحصول على رصيد الحساب الفعلي مع التهيئة الكسولة"""
        if self._account_balance is None:
            self._account_balance = self.get_account_balance()
        return self._account_balance

    def get_account_balance(self) -> float:
        """الحصول على رصيد الحساب الفعلي من MT5"""
        try:
            if mt5 and mt5.initialize():
                account_info = mt5.account_info()
                if account_info:
                    balance = account_info.balance
                    logger.info(f"💰 رصيد الحساب الفعلي: ${balance:,.2f}")
                    return balance
                else:
                    logger.warning("⚠️ فشل في الحصول على رصيد الحساب من MT5، استخدام القيمة الافتراضية")
                    return 10000.0
            else:
                logger.warning("⚠️ MT5 غير مهيأ، استخدام القيمة الافتراضية")
                return 10000.0
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على رصيد الحساب من MT5: {str(e)}")
            return 10000.0

    def load_historical_data(self, days_back: int = DATA_LOOKBACK_DAYS) -> bool:
        """تحميل البيانات التاريخية"""
        try:
            logger.info("📥 جاري تحميل البيانات التاريخية...")
            self.historical_data = self.data_fetcher.get_historical_data(
                timeframe=getattr(mt5, f"TIMEFRAME_{DATA_TIMEFRAME}", mt5.TIMEFRAME_M1) if mt5 else None,
                days_back=days_back
            )

            if self.historical_data is None or len(self.historical_data) == 0:
                logger.error("❌ فشل في تحميل البيانات التاريخية")
                return False

            logger.info(f"✅ تم تحميل {len(self.historical_data)} نقطة بيانات")
            
            # ✅ **تحضير الميزات مع خريطة المؤشرات**
            features_array, self.feature_mapping = self.feature_engineer.prepare_features_for_analysis(self.historical_data)
            logger.info(f"📊 تم إنشاء خريطة مؤشرات تحتوي على {len(self.feature_mapping)} مؤشر")
            
            return True

        except Exception as e:
            logger.error(f"❌ خطأ في تحميل البيانات التاريخية: {str(e)}")
            return False

    def simulate_strategy_trades(self) -> List[Dict[str, Any]]:
        """محاكاة الصفقات بناءً على إشارات الاستراتيجية الحالية"""
        try:
            trades = []
            if self.historical_data is None or len(self.historical_data) == 0:
                logger.error("❌ لا توجد بيانات تاريخية متاحة لمحاكاة الاستراتيجية")
                return trades

            # الحصول على الاستراتيجية النشطة
            active_strategy = self.strategy_manager.get_active_strategy()
            if not active_strategy:
                logger.error("❌ لا توجد استراتيجية نشطة للاختبار الخلفي")
                return trades

            logger.info(f"🚀 جاري بدء محاكاة الصفقات باستخدام الاستراتيجية: {active_strategy.name}")

            total_points = len(self.historical_data)
            # ✅ **التحديث: زيادة نقطة البدء لتجنب NaN في المؤشرات**
            start_index = max(200, int(total_points * 0.1)) # البدء من 200 أو 10% من البيانات
            for i in range(start_index, total_points): 
                if not self.is_running:
                    break

                current_time = self.historical_data.index[i]
                current_row = self.historical_data.iloc[i]
                
                # استخراج الميزات - يجب أن تتطابق مع ما تنتجه feature_engineering
                # ✅ **التحديث: استخدام الأعمدة الرقمية فقط**
                feature_columns = self.historical_data.select_dtypes(include=[np.number]).columns
                features = current_row[feature_columns].values

                # ✅ **التحسين: استخدام خريطة المؤشرات من feature_engineering**
                indicator_mapping = self.feature_mapping

                # ✅ **التحديث: التأكد من أن الميزات متوافقة مع strategy_manager**
                # تمرير أسماء الأعمدة إلى strategy_manager
                self.strategy_manager.feature_columns = list(feature_columns)

                # ✅ **التحديث: الحصول على TP/SL الديناميكي من الاستراتيجية**
                dynamic_sl_tp = self.strategy_manager.get_dynamic_sl_tp(
                    features=features.reshape(1, -1),
                    indicator_mapping=indicator_mapping
                )
                
                # ✅ **التحديث: تطبيق استراتيجية التداول المبنية على الأنماط**
                signal_data = self.strategy_manager.analyze_pattern_based_strategy(
                    features=features.reshape(1, -1),
                    indicator_mapping=indicator_mapping
                )
                signal = signal_data.get('signal', 'HOLD')
                confidence = signal_data.get('confidence', 0.0)

                # الحصول على معلمات الاستراتيجية
                strategy_params = active_strategy.parameters if hasattr(active_strategy, 'parameters') else {}
                # ✅ **التحديث: استخدام عتبة الثقة من الاستراتيجية أو قيمة افتراضية منخفضة**
                confidence_threshold = strategy_params.get('confidence_threshold', 0.0) 
                
                # ✅ **استخدام TP/SL الديناميكي**
                stop_loss_pips = dynamic_sl_tp.get('stop_loss_pips', 25)
                take_profit_pips = dynamic_sl_tp.get('take_profit_pips', 30)

                # فتح صفقة إذا كانت الإشارة قوية
                # ✅ **التحديث: السماح بجميع الإشارات للاختبار**
                if signal in ['BUY', 'SELL']: # and confidence >= confidence_threshold:
                    # إنشاء الصفقة
                    entry_price = float(current_row['close']) # ✅ **التحويل إلى float**
                    # ✅ **التحديث: الحصول على قيمة النقطة من البيانات**
                    point_value = self.data_fetcher.point if hasattr(self.data_fetcher, 'point') and self.data_fetcher.point > 0 else 0.01
                    
                    # ✅ **التحديث: حساب الأسعار بشكل صحيح**
                    if signal == 'BUY':
                        sl_price = entry_price - (stop_loss_pips * point_value)
                        tp_price = entry_price + (take_profit_pips * point_value)
                    else: # SELL
                        sl_price = entry_price + (stop_loss_pips * point_value)
                        tp_price = entry_price - (take_profit_pips * point_value)

                    trade_id = f"ST_{int(time.time() * 1000000)}_{i}"

                    # ✅ **حفظ بيانات المؤشرات وقت الدخول**
                    indicators_data = self.feature_engineer.get_indicators_at_entry(self.historical_data, current_time)

                    trade = {
                        'trade_id': trade_id,
                        'symbol': SYMBOL,
                        'type': signal,
                        'entry_time': current_time.isoformat() if isinstance(current_time, (pd.Timestamp, datetime)) else current_time,
                        'entry_price': entry_price,
                        'sl_price': float(sl_price), # ✅ **التحويل إلى float**
                        'tp_price': float(tp_price), # ✅ **التحويل إلى float**
                        'sl_pips': stop_loss_pips,
                        'tp_pips': take_profit_pips,
                        'lot_size': LOT_SIZE,
                        'status': 'OPEN',
                        'exit_time': None,
                        'exit_price': None,
                        'profit': 0.0, # ✅ **التحويل إلى float**
                        'is_won': False,
                        'close_reason': None,
                        'confidence': float(confidence), # ✅ **التحويل إلى float**
                        # ✅ **بيانات المؤشرات**
                        'indicators_at_entry': indicators_data
                    }

                    # محاكاة نتيجة الصفقة
                    exit_trade = self.simulate_trade_outcome(trade, i)
                    if exit_trade:
                        trades.append(exit_trade)
                        
                        # ✅ **تسجيل الصفقة في قاعدة البيانات**
                        try:
                            self.trade_recorder.record_trade(exit_trade)
                            # ✅ **تسجيل المؤشرات**
                            self.trade_recorder.record_technical_indicators(trade_id, indicators_data, current_time)
                        except Exception as record_error:
                            logger.warning(f"⚠️ خطأ في تسجيل الصفقة {trade_id}: {record_error}")
                        
                # تحديث التقدم كل 5000 نقطة
                if (i + 1) % 5000 == 0:
                    logger.info(f"📊 تمت محاكاة الصفقات حتى النقطة {i + 1} من أصل {total_points}")

            logger.info(f"✅ تمت محاكاة {len(trades)} صفقة باستخدام الاستراتيجية الحالية")
            return trades

        except Exception as e:
            logger.error(f"❌ خطأ في محاكاة صفقات الاستراتيجية: {str(e)}")
            return []

    def simulate_trade_outcome(self, trade: Dict[str, Any], entry_index: int) -> Optional[Dict[str, Any]]:
        """محاكاة نتيجة الصفقة"""
        try:
            if trade is None:
                return None

            # ✅ **التحديث: التأكد من أن الوقت هو datetime**
            entry_time_str = trade['entry_time']
            if isinstance(entry_time_str, str):
                entry_time = pd.to_datetime(entry_time_str)
            else:
                entry_time = entry_time_str
                
            entry_price = float(trade['entry_price']) # ✅ **التحويل إلى float**
            sl_price = float(trade['sl_price']) # ✅ **التحويل إلى float**
            tp_price = float(trade['tp_price']) # ✅ **التحويل إلى float**
            trade_type = trade['type']

            # البحث عن إغلاق الصفقة في البيانات المستقبلية
            # ✅ **التحديث: زيادة مدة الصفقة**
            max_duration = 480 # 8 ساعات
            end_index = min(entry_index + max_duration, len(self.historical_data))

            for i in range(entry_index + 1, end_index):
                future_row = self.historical_data.iloc[i]
                future_time = self.historical_data.index[i]
                future_high = float(future_row['high']) # ✅ **التحويل إلى float**
                future_low = float(future_row['low']) # ✅ **التحويل إلى float**
                future_close = float(future_row['close']) # ✅ **التحويل إلى float**

                sl_hit = False
                tp_hit = False

                if trade_type == 'BUY':
                    if future_low <= sl_price:
                        sl_hit = True
                        exit_price = sl_price
                    elif future_high >= tp_price:
                        tp_hit = True
                        exit_price = tp_price
                    elif i == end_index - 1:
                        exit_price = future_close
                else: # SELL
                    if future_high >= sl_price:
                        sl_hit = True
                        exit_price = sl_price
                    elif future_low <= tp_price:
                        tp_hit = True
                        exit_price = tp_price
                    elif i == end_index - 1:
                        exit_price = future_close

                if sl_hit or tp_hit or i == end_index - 1:
                    # ✅ **التحديث: الحصول على قيمة النقطة من البيانات**
                    point_value = self.data_fetcher.point if hasattr(self.data_fetcher, 'point') and self.data_fetcher.point > 0 else 0.01
                    if trade_type == 'BUY':
                        profit_pips = (exit_price - entry_price) / point_value
                    else:
                        profit_pips = (entry_price - exit_price) / point_value

                    # ✅ **التحديث: حساب الربح بشكل صحيح**
                    profit_usd = profit_pips * POINT_VALUE_PER_LOT * trade['lot_size']

                    # ✅ **التحديث: التأكد من أن الأوقات هي isoformat**
                    trade['exit_time'] = future_time.isoformat() if isinstance(future_time, (pd.Timestamp, datetime)) else future_time
                    trade['exit_price'] = float(exit_price) # ✅ **التحويل إلى float**
                    trade['profit'] = float(profit_usd) # ✅ **التحويل إلى float**
                    trade['is_won'] = profit_usd > 0
                    trade['status'] = 'CLOSED'

                    if sl_hit:
                        trade['close_reason'] = 'STOP_LOSS'
                    elif tp_hit:
                        trade['close_reason'] = 'TAKE_PROFIT'
                    else:
                        trade['close_reason'] = 'TIME_EXPIRED' # ✅ **تحديث السبب**

                    return trade

            logger.warning(f"⚠️ الصفقة {trade['trade_id']} لم تُغلق خلال الفترة المحددة")
            return None

        except Exception as e:
            logger.error(f"❌ خطأ في محاكاة نتيجة الصفقة: {str(e)}")
            return None

    def run_backtest(self) -> Dict[str, Any]:
        """تشغيل الاختبار الخلفي الكامل للاستراتيجية"""
        try:
            logger.info("🔬 جاري بدء الاختبار الخلفي للاستراتيجية...")
            start_time = time.time()
            
            self.is_running = True
            
            if not self.load_historical_data():
                logger.error("❌ فشل في تحميل البيانات لاختبار الاستراتيجية")
                self.is_running = False
                return {}

            trades = self.simulate_strategy_trades()
            
            if len(trades) == 0:
                logger.error("❌ لم يتم إنشاء أي صفقات في الاختبار الخلفي للاستراتيجية")
                self.is_running = False
                return {}

            results = self.analyze_backtest_results(trades)
            results['execution_time'] = time.time() - start_time
            results['total_trades'] = len(trades)
            # ✅ **التحديث: التأكد من أن اسم الاستراتيجية متاح**
            active_strategy = self.strategy_manager.get_active_strategy()
            results['strategy_used'] = active_strategy.name if active_strategy else 'مجهول'
            results['feature_mapping'] = self.feature_mapping  # ✅ **إضافة خريطة المؤشرات**
            results['starting_balance'] = float(self.account_balance) # ✅ **التحويل إلى float**
            results['ending_balance'] = float(self.account_balance + results.get('total_profit', 0.0)) # ✅ **التحويل إلى float**
            
            self.backtest_results = results
            self.is_running = False
            
            formatted_time = self._format_duration(results['execution_time'])
            logger.info(f"✅ تم إكمال الاختبار الخلفي للاستراتيجية في {formatted_time}")
            logger.info("ℹ️  ملاحظة: هذا الاختبار يستخدم الاستراتيجية الحالية لإنشاء صفقات حقيقية.")
            
            return results

        except Exception as e:
            logger.error(f"❌ خطأ أثناء الاختبار الخلفي للاستراتيجية: {str(e)}")
            self.is_running = False
            return {}

    def analyze_backtest_results(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """تحليل نتائج الاختبار الخلفي"""
        try:
            if len(trades) == 0:
                return {}

            valid_profits = []
            winning_trades = []
            losing_trades = []
            
            for trade in trades:
                try:
                    profit = float(trade['profit']) # ✅ **التحويل إلى float**
                    valid_profits.append(profit)
                    if profit > 0:
                        winning_trades.append(trade)
                    else:
                        losing_trades.append(trade)
                except (ValueError, TypeError, KeyError) as e:
                    logger.warning(f"⚠️ ربح غير رقمي في الصفقة: {trade.get('trade_id', 'مجهول')}, الربح: {trade.get('profit')}, الخطأ: {e}")

            if not valid_profits:
                logger.error("❌ لا توجد أرباح رقمية صالحة للتحليل")
                return {}

            total_profit = sum(valid_profits)
            avg_profit = np.mean(valid_profits) if valid_profits else 0
            win_rate = (len(winning_trades) / len(trades)) * 100 if trades else 0
            profit_std = np.std(valid_profits) if len(valid_profits) > 1 else 0

            max_profit = max(valid_profits) if valid_profits else 0
            max_loss = min(valid_profits) if valid_profits else 0

            sharpe_ratio = (avg_profit / profit_std) * np.sqrt(252 * 24 * 60) if profit_std > 0 else 0 # ✅ **تحديث حساب Sharpe**

            sl_closes = len([t for t in trades if t.get('close_reason') == 'STOP_LOSS'])
            tp_closes = len([t for t in trades if t.get('close_reason') == 'TAKE_PROFIT'])
            manual_closes = len([t for t in trades if t.get('close_reason') == 'TIME_EXPIRED']) # ✅ **تحديث السبب**

            winning_profits = [float(t['profit']) for t in winning_trades] # ✅ **التحويل إلى float**
            losing_losses = [abs(float(t['profit'])) for t in losing_trades if float(t['profit']) <= 0] # ✅ **التحويل إلى float**

            profit_factor = (sum(winning_profits) / sum(losing_losses)) if losing_losses and sum(losing_losses) != 0 else float('inf')
            recovery_factor = total_profit / abs(max_loss) if max_loss < 0 else float('inf')
            ulcer_index = self._calculate_ulcer_index(valid_profits)

            analysis = {
                'total_trades': len(trades),
                'winning_trades': len(winning_trades),
                'losing_trades': len(losing_trades),
                'win_rate': float(win_rate), # ✅ **التحويل إلى float**
                'total_profit': float(total_profit), # ✅ **التحويل إلى float**
                'average_profit': float(avg_profit), # ✅ **التحويل إلى float**
                'profit_std': float(profit_std), # ✅ **التحويل إلى float**
                'max_profit': float(max_profit), # ✅ **التحويل إلى float**
                'max_loss': float(max_loss), # ✅ **التحويل إلى float**
                'sharpe_ratio': float(sharpe_ratio), # ✅ **التحويل إلى float**
                'sl_closes': sl_closes,
                'tp_closes': tp_closes,
                'manual_closes': manual_closes,
                'profit_factor': float(profit_factor), # ✅ **التحويل إلى float**
                'recovery_factor': float(recovery_factor), # ✅ **التحويل إلى float**
                'ulcer_index': float(ulcer_index), # ✅ **التحويل إلى float**
                'trades': trades,
                'feature_mapping': self.feature_mapping,  # ✅ **إضافة خريطة المؤشرات**
                'starting_balance': float(self.account_balance), # ✅ **التحويل إلى float**
                'ending_balance': float(self.account_balance + total_profit) # ✅ **التحويل إلى float**
            }

            logger.info(f"📈 تحليل الاختبار الخلفي للاستراتيجية:")
            logger.info(f"   إجمالي الصفقات: {analysis['total_trades']}")
            logger.info(f"   معدل الربح: {analysis['win_rate']:.2f}%")
            logger.info(f"   إجمالي الربح: ${analysis['total_profit']:.2f}")
            logger.info(f"   متوسط الربح: ${analysis['average_profit']:.2f}")
            logger.info(f"   عامل الربح: {analysis['profit_factor']:.2f}")
            logger.info(f"   أقصى خسارة: ${abs(analysis['max_loss']):.2f}")
            logger.info(f"   نسبة شارب: {analysis['sharpe_ratio']:.2f}")

            return analysis

        except Exception as e:
            logger.error(f"❌ خطأ في تحليل نتائج الاختبار الخلفي: {str(e)}")
            return {}

    def _calculate_ulcer_index(self, profits: List[float]) -> float:
        """حساب مؤشر التقرح"""
        try:
            if len(profits) == 0:
                return 0.0 # ✅ **التحويل إلى float**

            equity_curve = np.cumsum(profits)
            running_max = np.maximum.accumulate(equity_curve)
            drawdown = ((equity_curve - running_max) / (running_max + 1e-10)) * 100
            ulcer_index = np.sqrt(np.mean(drawdown ** 2))
            return float(ulcer_index) # ✅ **التحويل إلى float**

        except Exception as e:
            logger.error(f"❌ خطأ في حساب مؤشر التقرح: {str(e)}")
            return 0.0 # ✅ **التحويل إلى float**

    def _format_duration(self, seconds: float) -> str:
        """تنسيق المدة بالثواني إلى سلسلة قابلة للقراءة"""
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours > 0:
            return f"{int(hours)}س {int(minutes)}د {int(seconds)}ث"
        elif minutes > 0:
            return f"{int(minutes)}د {int(seconds)}ث"
        else:
            return f"{seconds:.2f}ث"

    def save_backtest_results(self, results: Dict[str, Any], filename: Optional[str] = None) -> bool:
        """حفظ نتائج الاختبار الخلفي"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"data/backtest_results/strategy_backtest_{timestamp}.json"

            import json
            import os
            os.makedirs(os.path.dirname(filename), exist_ok=True)

            import copy
            serializable_results = copy.deepcopy(results)
            
            if 'trades' in serializable_results:
                for trade in serializable_results['trades']:
                    if 'entry_time' in trade and trade['entry_time'] is not None:
                        if isinstance(trade['entry_time'], (pd.Timestamp, datetime)):
                            trade['entry_time'] = trade['entry_time'].isoformat()
                    if 'exit_time' in trade and trade['exit_time'] is not None:
                        if isinstance(trade['exit_time'], (pd.Timestamp, datetime)):
                            trade['exit_time'] = trade['exit_time'].isoformat()
                    # ✅ **التحديث: التأكد من أن القيم الرقمية قابلة للتسلسل**
                    for key in ['profit', 'entry_price', 'exit_price', 'sl_price', 'tp_price', 'confidence']:
                        if key in trade and trade[key] is not None:
                            try:
                                trade[key] = float(trade[key])
                            except (ValueError, TypeError):
                                pass # اتركها كما هي إذا لم تتمكن من التحويل

            def make_serializable(obj):
                if isinstance(obj, dict):
                    return {k: make_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [make_serializable(item) for item in obj]
                elif isinstance(obj, (pd.Timestamp, datetime)):
                    return obj.isoformat()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, (np.bool_, bool)):
                    return bool(obj)
                elif pd.isna(obj):
                    return None
                else:
                    try:
                        json.dumps(obj)
                        return obj
                    except (TypeError, ValueError):
                        logger.debug(f"⚠️ لا يمكن تسلسل الكائن {type(obj)}، تحويله إلى سلسلة")
                        return str(obj) if obj is not None else None

            serializable_results = make_serializable(serializable_results)

            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(serializable_results, f, indent=2, ensure_ascii=False, default=str)

            logger.info(f"💾 تم حفظ نتائج الاختبار الخلفي للاستراتيجية في: {filename}")
            return True

        except Exception as e:
            logger.error(f"❌ خطأ في حفظ نتائج الاختبار الخلفي للاستراتيجية: {str(e)}")
            return False

    def stop_backtest(self):
        """إيقاف الاختبار الخلفي"""
        self.is_running = False
        logger.info("⏹️ تم إيقاف الاختبار الخلفي للاستراتيجية")

# ✅ **تصحيح إنشاء النسخة العامة**
strategy_backtester = StrategyBacktester()

def get_strategy_backtester() -> StrategyBacktester:
    """الحصول على نسخة من الاختبار الخلفي للاستراتيجية"""
    return strategy_backtester