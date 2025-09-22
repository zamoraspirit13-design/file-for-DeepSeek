# src/backtesting/random_backtester.py
# -*- coding: utf-8 -*-
"""
الاختبار الخلفي العشوائي
Random Backtester
مسؤول عن إنشاء صفقات عشوائية واختبار الأداء
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import logging
from typing import Dict, List, Optional, Tuple, Any
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
import json
import os
import copy

warnings.filterwarnings('ignore')

# ✅ **إصلاح الاستيراد الصحيح**
try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None
    print("⚠️ MetaTrader5 غير مثبت")

from config.trading_config import (
    SYMBOL, LOT_SIZE, STOP_LOSS_PIPS, TAKE_PROFIT_PIPS,
    MAX_DAILY_LOSS_PERCENT, MAX_CONCURRENT_TRADES,
    TRADING_HOURS_START, TRADING_HOURS_END,
    MIN_TRADES # ✅ **MAX_TRADES تمت إزالته**
)
from src.backtesting.trade_recorder import TradeRecorder # ✅ **استيراد الكلاس مباشرة**
from src.data_processing.data_fetcher import get_data_fetcher
from src.data_processing.feature_engineering import get_feature_engineer
from src.utils.logger import get_logger

logger = get_logger(__name__)

class RandomBacktester:
    """الاختبار الخلفي العشوائي"""
    
    def __init__(self):
        self.historical_data = None
        self.is_running = False
        self.feature_engineer = get_feature_engineer()
        self.trade_recorder = TradeRecorder() # ✅ **إنشاء نسخة مباشرة**
        self.data_fetcher = get_data_fetcher()
        self.account_balance = 10000.0 # رصيد افتراضي
        self.processed_features = None
        self.indicator_mapping = {} # خريطة المؤشرات
        self.trades_generated = 0 # ✅ **إضافة عداد للصفقات**
        
    def load_historical_data(self, days: int = 60) -> bool:
        """تحميل البيانات التاريخية"""
        try:
            logger.info(f"📥 جاري تحميل البيانات التاريخية لآخر {days} يوم...")
            
            # جلب البيانات من MT5 (أو من ملف إذا لم يكن MT5 متوفر)
            if mt5 and self.data_fetcher and self.data_fetcher.is_connected:
                # تحديد التاريخ من وإلى
                to_date = datetime.now()
                from_date = to_date - timedelta(days=days)
                
                # جلب البيانات
                rates = mt5.copy_rates_range(
                    SYMBOL, 
                    mt5.TIMEFRAME_M1, 
                    from_date, 
                    to_date
                )
                
                if rates is None or len(rates) == 0:
                    logger.error("❌ فشل في جلب البيانات من MT5")
                    return False
                
                # تحويل إلى DataFrame
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                df.set_index('time', inplace=True)
                
                self.historical_data = df
                logger.info(f"✅ تم تحميل {len(df)} نقطة بيانات")
                return True
            else:
                # محاولة تحميل من ملف محلي
                data_path = "data/historical/raw_data/gold_data_60days.csv"
                if os.path.exists(data_path):
                    self.historical_data = pd.read_csv(data_path, index_col=0, parse_dates=True)
                    logger.info(f"✅ تم تحميل البيانات من الملف: {len(self.historical_data)} نقطة")
                    return True
                else:
                    logger.error("❌ لا توجد بيانات تاريخية متوفرة")
                    return False
                    
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل البيانات التاريخية: {str(e)}")
            return False

    def get_account_balance_from_mt5(self) -> float:
        """الحصول على رصيد الحساب من MT5"""
        try:
            if mt5 and self.data_fetcher and self.data_fetcher.is_connected:
                account_info = mt5.account_info()
                if account_info:
                    balance = account_info.balance
                    logger.info(f"💰 رصيد الحساب من MT5: ${balance:.2f}")
                    return balance
                else:
                    logger.warning("⚠️ فشل في الحصول على معلومات الحساب من MT5")
            else:
                logger.warning("⚠️ MT5 أو data_fetcher غير متصل")
                
            # استخدام قيمة افتراضية إذا فشل الحصول من MT5
            logger.warning("⚠️ استخدام قيمة رصيد افتراضية: $10000.00")
            return 10000.0
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على رصيد الحساب من MT5: {str(e)}")
            return 10000.0

    def generate_random_trade(self, timestamp: datetime) -> Optional[Dict[str, Any]]:
        """إنشاء صفقة عشوائية مع بيانات المؤشرات"""
        try:
            if self.historical_data is None:
                return None
                
            if timestamp not in self.historical_data.index:
                return None
                
            row = self.historical_data.loc[timestamp]
            
            # ✅ **الحصول على بيانات المؤشرات وقت الدخول**
            entry_indicators = self.feature_engineer.get_indicators_at_entry(self.historical_data, timestamp)
            
            # إنشاء قيم TP و SL عشوائية
            # ✅ **تحسين TP/SL العشوائي ليكون أكثر واقعية**
            sl_pips = random.randint(10, 50) # بين 10 و 50 نقطة
            tp_pips = random.randint(20, 100) # بين 20 و 100 نقطة
            # التأكد من أن TP أكبر من SL بشكل معقول
            if tp_pips <= sl_pips:
                tp_pips = sl_pips + random.randint(10, 30)
            
            # تحديد نوع الصفقة عشوائيًا
            trade_type = random.choice(['BUY', 'SELL'])
            
            # تحديد السعر (استخدام السعر المفتوح لل đơn simplicity)
            entry_price = float(row['open'])
            
            # تحديد الأرباح والخسائر عشوائيًا (لإعطاء نموذج للتعلم)
            # ✅ **تحديث الحساب العشوائي ليكون أكثر واقعية**
            point_value = 0.01 # قيمة النقطة للذهب
            sl_price_diff = sl_pips * point_value
            tp_price_diff = tp_pips * point_value
            
            if trade_type == 'BUY':
                sl_price = entry_price - sl_price_diff
                tp_price = entry_price + tp_price_diff
            else:
                sl_price = entry_price + sl_price_diff
                tp_price = entry_price - tp_price_diff
            
            # تحديد نتيجة الصفقة عشوائيًا (لكن مبنية على TP/SL)
            # ✅ **تحديث الحساب العشوائي ليكون أكثر واقعية**
            # نستخدم سعر الإغلاق التالي أو سعر عشوائي بين TP و SL
            # لنفترض أن الصفقة تُغلق عند سعر عشوائي بين الدخول و TP/SL
            # هذا مجرد مثال، ويمكن تحسينه لاحقًا
            # ✅ **تحديث: استخدام فترة زمنية عشوائية أطول**
            trade_duration_minutes = random.randint(5, 240) # بين 5 دقائق و 4 ساعات
            exit_time = timestamp + timedelta(minutes=trade_duration_minutes)
            
            # البحث عن سعر الإغلاق في وقت الإغلاق
            if exit_time in self.historical_data.index:
                exit_row = self.historical_data.loc[exit_time]
                exit_price = float(exit_row['close'])
            else:
                # إذا لم يكن الوقت موجودًا، نأخذ أقرب وقت
                try:
                    nearest_index = self.historical_data.index.get_indexer([exit_time], method='nearest')[0]
                    exit_price = float(self.historical_data.iloc[nearest_index]['close'])
                except Exception as e:
                    logger.debug(f"⚠️ خطأ في العثور على سعر الإغلاق: {e}")
                    # إذا فشل ذلك، نستخدم سعر الدخول
                    exit_price = entry_price
            
            # تحديد ما إذا كانت الصفقة رابحة أم خاسرة بناءً على TP و SL
            # ✅ **تحديث الحساب العشوائي ليكون أكثر واقعية**
            is_won = False
            if trade_type == 'BUY':
                if exit_price >= tp_price:
                    is_won = True
                    exit_price = tp_price # تحديد سعر الإغلاق عند TP
                elif exit_price <= sl_price:
                    is_won = False
                    exit_price = sl_price # تحديد سعر الإغلاق عند SL
                else:
                    # إذا تم الإغلاق بين TP و SL، نحدد عشوائيًا
                    is_won = random.choice([True, False])
            else: # SELL
                if exit_price <= tp_price:
                    is_won = True
                    exit_price = tp_price
                elif exit_price >= sl_price:
                    is_won = False
                    exit_price = sl_price
                else:
                    # إذا تم الإغلاق بين TP و SL، نحدد عشوائيًا
                    is_won = random.choice([True, False])
            
            # حساب الربح أو الخسارة
            # ✅ **تحديث الحساب العشوائي ليكون أكثر واقعية**
            lot_size = LOT_SIZE
            pip_value = 10.0 # قيمة النقطة للذهب بالدولار لكل لوت
            price_diff = abs(exit_price - entry_price)
            profit_pips = price_diff / point_value
            profit = profit_pips * pip_value * lot_size
            
            if not is_won:
                profit = -profit # خسارة
            
            # إنشاء معرف فريد للصفقة
            trade_id = f"random_{timestamp.strftime('%Y%m%d_%H%M%S')}_{random.randint(1000, 9999)}"
            
            # ✅ **تحسين: جمع بيانات الشموع أثناء الصفقة**
            # نجمع بيانات الشموع من وقت الدخول حتى وقت الإغلاق
            candle_data_during_trade = {}
            try:
                # تحديد النطاق الزمني
                trade_period_data = self.historical_data[
                    (self.historical_data.index >= timestamp) & 
                    (self.historical_data.index <= exit_time)
                ]
                if not trade_period_data.empty:
                    # جمع بيانات الشموع (يمكن توسيع هذا لاحقًا)
                    candle_data_during_trade = {
                        'high_during_trade': float(trade_period_data['high'].max()),
                        'low_during_trade': float(trade_period_data['low'].min()),
                        'close_at_exit': exit_price,
                        'duration_minutes': trade_duration_minutes,
                        'candle_count': len(trade_period_data)
                    }
            except Exception as e:
                logger.debug(f"⚠️ خطأ في جمع بيانات الشموع أثناء الصفقة: {e}")

            trade = {
                'trade_id': trade_id,
                'type': trade_type,
                'entry_time': timestamp.isoformat(),
                'entry_price': entry_price,
                'exit_time': exit_time.isoformat(),
                'exit_price': exit_price,
                'sl_pips': sl_pips,
                'tp_pips': tp_pips,
                'profit': profit,
                'is_won': is_won,
                'lot_size': lot_size,
                # ✅ **إضافة بيانات المؤشرات وقت الدخول**
                'entry_indicators': entry_indicators,
                # ✅ **إضافة بيانات الشموع أثناء الصفقة**
                'candle_data_during_trade': candle_data_during_trade
            }
            
            return trade
            
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء صفقة عشوائية: {str(e)}")
            return None

    def execute_single_backtest(self, trade_count: int) -> List[Dict[str, Any]]:
        """تنفيذ الاختبار الخلفي الفردي"""
        try:
            logger.info(f"🎲 جاري إنشاء {trade_count} صفقة عشوائية...")
            
            if self.historical_data is None:
                if not self.load_historical_data():
                    logger.error("❌ فشل في تحميل البيانات للاختبار الخلفي")
                    return []
            
            if len(self.historical_data) < 100:
                logger.error("❌ بيانات غير كافية للاختبار الخلفي")
                return []
            
            # ✅ **معالجة البيانات وإنشاء المؤشرات**
            logger.info("🧮 جاري معالجة البيانات وإنشاء المؤشرات...")
            self.processed_features, self.indicator_mapping = self.feature_engineer.prepare_features_for_analysis(self.historical_data)
            logger.info(f"✅ تم إنشاء {len(self.indicator_mapping)} مؤشر")
            
            # تحديد نطاق التوقيت للصفقات العشوائية
            # نستخدم 80% من البيانات الأولى، ونحتفظ بـ 20% للإغلاق الصحيح
            data_length = len(self.historical_data)
            train_length = int(data_length * 0.8)
            available_timestamps = self.historical_data.index[:train_length]
            
            if len(available_timestamps) < trade_count:
                logger.warning(f"⚠️ عدد النقاط الزمنية المتاحة ({len(available_timestamps)}) أقل من عدد الصفقات المطلوب ({trade_count})")
                trade_count = len(available_timestamps)
            
            # اختيار أوقات عشوائية للصفقات
            selected_timestamps = random.sample(list(available_timestamps), trade_count)
            
            # إنشاء الصفقات بشكل متوازي
            trades = []
            successful_trades = 0
            
            # استخدام تعدد الخيوط لتسريع العملية
            with ThreadPoolExecutor(max_workers=4) as executor:
                # إرسال المهام
                future_to_timestamp = {
                    executor.submit(self.generate_random_trade, ts): ts 
                    for ts in selected_timestamps
                }
                
                # جمع النتائج
                for future in as_completed(future_to_timestamp):
                    trade = future.result()
                    if trade:
                        trades.append(trade)
                        successful_trades += 1
                        self.trades_generated += 1 # ✅ **تحديث العداد**
                        
                        # عرض التقدم كل 1000 صفقة
                        if successful_trades % 1000 == 0:
                            logger.info(f"📊 تم إنشاء {successful_trades}/{trade_count} صفقة")
            
            if len(trades) == 0:
                logger.error("❌ لم يتم إنشاء أي صفقة في الاختبار الخلفي")
                return []
            
            logger.info(f"✅ تم إنشاء {len(trades)} صفقة عشوائية بنجاح")
            return trades
            
        except Exception as e:
            logger.error(f"❌ خطأ في تنفيذ الاختبار الخلفي الفردي: {str(e)}")
            return []

    def run_backtest(self, trade_count: int = 15000) -> Dict[str, Any]: # ✅ **رفع الحد الافتراضي**
        """تنفيذ الاختبار الخلفي"""
        try:
            logger.info("🧪 جاري تنفيذ الاختبار الخلفي العشوائي...")
            start_time = time.time()
            self.is_running = True
            self.trades_generated = 0 # ✅ **إعادة تعيين العداد**
            
            # ✅ **إزالة الحد الأقصى واعتماد العدد المطلوب فقط**
            # تم حذف السطور التي كانت تستخدم MAX_TRADES
            
            # تنفيذ الاختبار
            trades = self.execute_single_backtest(trade_count)
            
            if len(trades) == 0:
                logger.error("❌ فشل في إنشاء أي صفقة")
                self.is_running = False
                return {}
            
            # ✅ **تحليل النتائج**
            total_profit = sum(trade['profit'] for trade in trades)
            winning_trades = sum(1 for trade in trades if trade['is_won'])
            losing_trades = len(trades) - winning_trades
            win_rate = winning_trades / len(trades) * 100 if len(trades) > 0 else 0
            
            # حساب رأس المال المبدئي (إما من MT5 أو افتراضي)
            initial_balance = self.get_account_balance_from_mt5()
            
            # حساب العوائد
            total_return = (total_profit / initial_balance) * 100 if initial_balance > 0 else 0
            
            # حساب Profit Factor (إجمالي الأرباح / إجمالي الخسائر)
            total_winning = sum(trade['profit'] for trade in trades if trade['profit'] > 0)
            total_losing = abs(sum(trade['profit'] for trade in trades if trade['profit'] < 0))
            profit_factor = total_winning / total_losing if total_losing > 0 else float('inf')
            
            # حساب الانحراف المعياري للأرباح
            profits = [trade['profit'] for trade in trades]
            profit_std = np.std(profits) if len(profits) > 1 else 0
            
            results = {
                'total_trades': len(trades),
                'winning_trades': winning_trades,
                'losing_trades': losing_trades,
                'win_rate': win_rate,
                'total_profit': total_profit,
                'total_return_percent': total_return,
                'profit_factor': profit_factor,
                'profit_std': profit_std,
                'starting_balance': initial_balance,
                'ending_balance': initial_balance + total_profit,
                'trades': trades,
                'execution_time': time.time() - start_time
            }
            
            logger.info(f"✅ تم إنشاء {len(trades)} صفقة في الاختبار الخلفي")
            logger.info(f"📊 نتائج الاختبار الخلفي:")
            logger.info(f"   إجمالي الصفقات: {len(trades)}")
            logger.info(f"   الصفقات الرابحة: {winning_trades}")
            logger.info(f"   الصفقات الخاسرة: {losing_trades}")
            logger.info(f"   معدل الربح: {win_rate:.2f}%")
            logger.info(f"   إجمالي الربح: ${total_profit:.2f}")
            logger.info(f"   العائد الكلي: {total_return:.2f}%")
            logger.info(f"   عامل الربح: {profit_factor:.2f}")
            
            self.is_running = False
            return results
            
        except Exception as e:
            logger.error(f"❌ خطأ في تنفيذ الاختبار الخلفي: {str(e)}")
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
                    profit = float(trade['profit'])
                    valid_profits.append(profit)
                    if profit > 0:
                        winning_trades.append(trade)
                    elif profit <= 0:
                        losing_trades.append(trade)
                except (ValueError, TypeError):
                    logger.warning(f"⚠️ ربح الصفقة غير رقمي: {trade.get('trade_id', 'مجهول')}, الربح: {trade.get('profit')}")

            if not valid_profits:
                logger.error("❌ لا توجد أرباح رقمية صالحة للتحليل")
                return {}

            total_profit = sum(valid_profits)
            winning_trades_count = len(winning_trades)
            losing_trades_count = len(losing_trades)
            win_rate = (winning_trades_count / len(trades)) * 100 if len(trades) > 0 else 0

            # حساب Profit Factor
            total_winning = sum(p for p in valid_profits if p > 0)
            total_losing = abs(sum(p for p in valid_profits if p < 0))
            profit_factor = total_winning / total_losing if total_losing > 0 else float('inf')

            # حساب الانحراف المعياري
            profit_std = np.std(valid_profits) if len(valid_profits) > 1 else 0

            # حساب أقصى انخفاض (Drawdown) - مبسط
            profits = [float(t['profit']) for t in trades]
            equity_curve = np.cumsum(profits)
            running_max = np.maximum.accumulate(equity_curve)
            drawdown = ((equity_curve - running_max) / (running_max + 1e-10)) * 100
            max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0

            # حساب مؤشر التقرح (Ulcer Index) - مبسط
            ulcer_index = np.sqrt(np.mean(drawdown ** 2)) if len(drawdown) > 0 else 0

            analysis = {
                'total_trades': len(trades),
                'winning_trades': winning_trades_count,
                'losing_trades': losing_trades_count,
                'win_rate': win_rate,
                'total_profit': total_profit,
                'profit_factor': profit_factor,
                'profit_std': profit_std,
                'max_drawdown': max_drawdown,
                'ulcer_index': ulcer_index,
                'avg_win': np.mean([p for p in valid_profits if p > 0]) if any(p > 0 for p in valid_profits) else 0,
                'avg_loss': np.mean([p for p in valid_profits if p < 0]) if any(p < 0 for p in valid_profits) else 0,
            }

            return analysis

        except Exception as e:
            logger.error(f"❌ خطأ في تحليل نتائج الاختبار الخلفي: {str(e)}")
            return {}

    def get_progress(self) -> Dict[str, Any]:
        """الحصول على تقدم الاختبار الخلفي"""
        return {
            'is_running': self.is_running,
            'trades_generated': self.trades_generated,
            'estimated_completion': None
        }

    def _safe_format_array(self, arr: np.ndarray, max_items: int = 10, decimal_places: int = 5) -> str:
        """تنسيق مصفوفة numpy للتسجيل الآمن"""
        try:
            if len(arr) == 0:
                return "[]"
            
            rounded_list = np.round(arr, decimals=decimal_places).tolist()
            if len(rounded_list) > max_items:
                displayed = rounded_list[:max_items]
                return f"[{', '.join(map(str, displayed))}, ... ({len(rounded_list)} عنصر إجمالاً)]"
            else:
                return str(rounded_list)
        except Exception as e:
            logger.debug(f"⚠️ خطأ في تنسيق المصفوفة: {e}")
            return "[Error formatting array]"

    # ✅ **تحديث دالة train_from_backtest_trades**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب نموذج Random Backtester على بيانات الصفقات من الاختبار الخلفي.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لنموذج Random Backtester على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب نموذج Random Backtester")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            features_list = []
            labels_list = []

            # ✅ **إزالة الحد الأقصى للصفقات**
            # تم حذف السطور التي كانت تحد عدد الصفقات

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
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لنموذج Random Backtester")
                 return False

            X = np.array(features_list)
            y = np.array(labels_list)

            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب Random Backtester من الصفقات")

            # ✅ **التحديث عبر الإنترنت**
            # مثال بسيط على التحديث (يجب تعديل هذا حسب منطق التحديث الفعلي للنموذج)
            # هذا يفترض أن لديك دالة update في الكلاس
            update_info = self.update(X, y)
            if update_info:
                logger.info("✅ تم تحديث نموذج Random Backtester بنجاح من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت تحديث نموذج Random Backtester: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تحديث نموذج Random Backtester من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تحديث نموذج Random Backtester: {end_time - start_time:.2f} ثانية")
                return False

        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لنموذج Random Backtester: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت train_from_backtest_trades لنموذج Random Backtester: {end_time - start_time:.2f} ثانية")

    # ✅ **إضافة دالة update مثال (يجب تعديلها حسب الحاجة)**
    def update(self, X: np.ndarray, y: np.ndarray) -> bool:
        """دالة مثال لتحديث النموذج عبر الإنترنت.
        يجب تعديل هذه الدالة حسب المنطق الفعلي للنموذج."""
        try:
            # هذا مجرد مثال بسيط، يجب استبداله بالمنطق الفعلي
            logger.info(f"🔄 تحديث النموذج باستخدام {X.shape[0]} عينة")
            # هنا يمكنك وضع منطق التحديث الفعلي للنموذج
            # مثلاً: إعادة التدريب الجزئي، أو تحديث الأوزان، إلخ.
            return True
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث النموذج: {str(e)}")
            return False

# ✅ **تصحيح إنشاء النسخة العامة**
backtester = RandomBacktester()

def get_backtester() -> RandomBacktester:
    """الحصول على نسخة من الاختبار الخلفي العشوائي"""
    return backtester