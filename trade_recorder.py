# src/backtesting/trade_recorder.py
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging
import os
from typing import Dict, List, Optional, Any
import sqlite3
from contextlib import contextmanager

from config.mt5_config import MAGIC_NUMBER, SYMBOL
from src.utils.logger import get_logger

logger = get_logger(__name__)

class TradeRecorder:
    """مسجل الصفقات المتقدم لتسجيل وتحليل الصفقات"""

    def __init__(self, db_path: str = "data/backtest_results/trades.db"):
        self.db_path = db_path
        self.ensure_database_exists()

    def ensure_database_exists(self):
        """التأكد من وجود قاعدة البيانات وإنشاؤها إذا لم تكن موجودة"""
        try:
            # إنشاء المجلدات إذا لم تكن موجودة
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

            with self.get_db_connection() as conn:
                # إنشاء جدول الصفقات - تمت إضافة عمود 'confidence'
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        trade_id TEXT UNIQUE NOT NULL,
                        symbol TEXT NOT NULL,
                        trade_type TEXT NOT NULL,
                        entry_time TEXT NOT NULL,
                        entry_price REAL NOT NULL,
                        exit_time TEXT,
                        exit_price REAL,
                        sl_price REAL,
                        tp_price REAL,
                        sl_pips REAL,
                        tp_pips REAL,
                        lot_size REAL NOT NULL,
                        status TEXT NOT NULL,
                        profit REAL,
                        is_won BOOLEAN,
                        close_reason TEXT,
                        confidence REAL, -- ✅ **إضافة العمود الجديد**
                        magic_number INTEGER,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                ''')

                # إنشاء جدول المؤشرات الفنية
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS technical_indicators (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        trade_id TEXT NOT NULL,
                        indicator_name TEXT NOT NULL,
                        indicator_value REAL,
                        timestamp TEXT,
                        FOREIGN KEY (trade_id) REFERENCES trades (trade_id)
                    )
                ''')

                # إنشاء جدول الأداء
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS performance_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        metric_name TEXT NOT NULL,
                        metric_value REAL,
                        timestamp TEXT NOT NULL,
                        session_id TEXT
                    )
                ''')

                conn.commit()

            logger.info("💾 تم إنشاء قاعدة البيانات بنجاح")

        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء قاعدة البيانات: {str(e)}")

    @contextmanager
    def get_db_connection(self):
        """مدير سياق لاتصال قاعدة البيانات"""
        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row  # للوصول إلى الأعمدة بالاسم
            yield conn
        except Exception as e:
            if conn:
                conn.rollback()
            raise e
        finally:
            if conn:
                conn.close()

    def record_trade(self, trade_data: Dict[str, Any]) -> bool:
        """تسجيل صفقة جديدة في قاعدة البيانات"""
        try:
            with self.get_db_connection() as conn:
                # تحويل التواريخ إلى نصوص
                entry_time_str = trade_data['entry_time'].isoformat() if hasattr(trade_data['entry_time'], 'isoformat') else str(trade_data['entry_time'])
                exit_time_str = trade_data.get('exit_time')
                if exit_time_str and hasattr(exit_time_str, 'isoformat'):
                    exit_time_str = exit_time_str.isoformat()
                elif exit_time_str:
                    exit_time_str = str(exit_time_str)

                # ✅ **التحديث: التأكد من أن القيم الرقمية صحيحة**
                def safe_float(value, default=0.0):
                    try:
                        return float(value) if value is not None else default
                    except (ValueError, TypeError):
                        return default

                def safe_bool(value, default=False):
                    if isinstance(value, bool):
                        return value
                    if isinstance(value, (int, float)):
                        return bool(value)
                    if isinstance(value, str):
                        return value.lower() in ['true', '1', 'yes']
                    return default

                # إدخال الصفقة - تمت إضافة 'confidence'
                conn.execute('''
                    INSERT OR REPLACE INTO trades 
                    (trade_id, symbol, trade_type, entry_time, entry_price, exit_time, exit_price,
                     sl_price, tp_price, sl_pips, tp_pips, lot_size, status, profit, is_won, 
                     close_reason, confidence, magic_number, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    str(trade_data['trade_id']),
                    str(trade_data.get('symbol', SYMBOL)),
                    str(trade_data['type']),
                    entry_time_str,
                    safe_float(trade_data.get('entry_price')),
                    exit_time_str,
                    safe_float(trade_data.get('exit_price')),
                    safe_float(trade_data.get('sl_price')),
                    safe_float(trade_data.get('tp_price')),
                    safe_float(trade_data.get('sl_pips')),
                    safe_float(trade_data.get('tp_pips')),
                    safe_float(trade_data.get('lot_size', 0.01)),
                    str(trade_data.get('status', 'UNKNOWN')),
                    safe_float(trade_data.get('profit')),
                    safe_bool(trade_data.get('is_won')),
                    str(trade_data.get('close_reason', 'UNKNOWN')),
                    safe_float(trade_data.get('confidence', 0.0)), # ✅ **إضافة confidence**
                    int(MAGIC_NUMBER),
                    datetime.now().isoformat(),
                    datetime.now().isoformat()
                ))

                conn.commit()

            logger.debug(f"📝 تم تسجيل الصفقة: {trade_data['trade_id']}")
            return True

        except Exception as e:
            logger.error(f"❌ خطأ في تسجيل الصفقة {trade_data.get('trade_id', 'UNKNOWN')}: {str(e)}")
            return False

    def record_technical_indicators(self, trade_id: str, indicators: Dict[str, float], timestamp: Optional[datetime] = None) -> bool:
        """تسجيل المؤشرات الفنية للصفقة"""
        try:
            if timestamp is None:
                timestamp = datetime.now()

            with self.get_db_connection() as conn:
                for indicator_name, indicator_value in indicators.items():
                    # ✅ **التحديث: التأكد من أن القيم رقمية**
                    try:
                        value = float(indicator_value)
                    except (ValueError, TypeError):
                        logger.debug(f"⚠️ قيمة غير رقمية للمؤشر {indicator_name}: {indicator_value}")
                        continue # تجاهل المؤشرات غير الرقمية

                    conn.execute('''
                        INSERT INTO technical_indicators 
                        (trade_id, indicator_name, indicator_value, timestamp)
                        VALUES (?, ?, ?, ?)
                    ''', (
                        str(trade_id),
                        str(indicator_name),
                        value,
                        timestamp.isoformat()
                    ))

                conn.commit()

            logger.debug(f"📊 تم تسجيل {len(indicators)} مؤشر فني للصفقة: {trade_id}")
            return True

        except Exception as e:
            logger.error(f"❌ خطأ في تسجيل المؤشرات الفنية للصفقة {trade_id}: {str(e)}")
            return False

    def update_trade(self, trade_id: str, update_data: Dict[str, Any]) -> bool: # ✅ **تصحيح اسم المتغير**
        """تحديث بيانات صفقة موجودة"""
        try:
            with self.get_db_connection() as conn:
                # تحويل التواريخ إلى نصوص
                if 'exit_time' in update_data and update_data['exit_time']:
                    if hasattr(update_data['exit_time'], 'isoformat'):
                        update_data['exit_time'] = update_data['exit_time'].isoformat()
                    else:
                        update_data['exit_time'] = str(update_data['exit_time'])

                # ✅ **التحديث: التأكد من أن القيم الرقمية صحيحة**
                def safe_float(value, default=None):
                    try:
                        return float(value) if value is not None else default
                    except (ValueError, TypeError):
                        return default

                def safe_bool(value, default=None):
                    if isinstance(value, bool):
                        return value
                    if isinstance(value, (int, float)):
                        return bool(value)
                    if isinstance(value, str):
                        return value.lower() in ['true', '1', 'yes']
                    return default

                # تحويل القيم الرقمية
                for key in ['profit', 'exit_price', 'sl_price', 'tp_price', 'sl_pips', 'tp_pips', 'confidence']:
                    if key in update_data:
                        update_data[key] = safe_float(update_data[key])

                for key in ['is_won']:
                    if key in update_data:
                        update_data[key] = safe_bool(update_data[key])

                # بناء استعلام التحديث الديناميكي
                set_clause = ", ".join([f"{key} = ?" for key in update_data.keys()])
                values = list(update_data.values()) + [datetime.now().isoformat(), str(trade_id)]

                conn.execute(f'''
                    UPDATE trades 
                    SET {set_clause}, updated_at = ?
                    WHERE trade_id = ?
                ''', values)

                conn.commit()

            logger.debug(f"🔄 تم تحديث الصفقة: {trade_id}")
            return True

        except Exception as e:
            logger.error(f"❌ خطأ في تحديث الصفقة {trade_id}: {str(e)}")
            return False

    def get_trade(self, trade_id: str) -> Optional[Dict[str, Any]]:
        """الحصول على بيانات صفقة محددة"""
        try:
            with self.get_db_connection() as conn:
                cursor = conn.execute('''
                    SELECT * FROM trades WHERE trade_id = ?
                ''', (str(trade_id),))

                row = cursor.fetchone()
                if row:
                    return dict(row)
                else:
                    return None

        except Exception as e:
            logger.error(f"❌ خطأ في جلب الصفقة {trade_id}: {str(e)}")
            return None

    def get_trades_by_status(self, status: str) -> List[Dict[str, Any]]:
        """الحصول على الصفقات حسب الحالة"""
        try:
            with self.get_db_connection() as conn:
                cursor = conn.execute('''
                    SELECT * FROM trades WHERE status = ? ORDER BY entry_time DESC
                ''', (str(status),))

                return [dict(row) for row in cursor.fetchall()]

        except Exception as e:
            logger.error(f"❌ خطأ في جلب الصفقات بالحالة {status}: {str(e)}")
            return []

    def get_trades_by_date_range(self, start_date: datetime, end_date: datetime) -> List[Dict[str, Any]]:
        """الحصول على الصفقات ضمن نطاق زمني"""
        try:
            with self.get_db_connection() as conn:
                cursor = conn.execute('''
                    SELECT * FROM trades 
                    WHERE entry_time >= ? AND entry_time <= ? 
                    ORDER BY entry_time DESC
                ''', (start_date.isoformat(), end_date.isoformat()))

                return [dict(row) for row in cursor.fetchall()]

        except Exception as e:
            logger.error(f"❌ خطأ في جلب الصفقات حسب التاريخ: {str(e)}")
            return []

    def get_all_trades(self) -> List[Dict[str, Any]]:
        """الحصول على جميع الصفقات"""
        try:
            with self.get_db_connection() as conn:
                cursor = conn.execute('''
                    SELECT * FROM trades ORDER BY entry_time DESC
                ''')

                return [dict(row) for row in cursor.fetchall()]

        except Exception as e:
            logger.error(f"❌ خطأ في جلب جميع الصفقات: {str(e)}")
            return []

    def get_trade_indicators(self, trade_id: str) -> Dict[str, float]:
        """الحصول على المؤشرات الفنية لصفقة محددة"""
        try:
            with self.get_db_connection() as conn:
                cursor = conn.execute('''
                    SELECT indicator_name, indicator_value FROM technical_indicators 
                    WHERE trade_id = ?
                ''', (str(trade_id),))

                indicators = {}
                for row in cursor.fetchall():
                    # ✅ **التحديث: التأكد من أن القيمة رقمية**
                    try:
                        indicators[row['indicator_name']] = float(row['indicator_value'])
                    except (ValueError, TypeError):
                        logger.debug(f"⚠️ قيمة غير رقمية للمؤشر {row['indicator_name']}: {row['indicator_value']}")
                        continue

                return indicators

        except Exception as e:
            logger.error(f"❌ خطأ في جلب المؤشرات للصفقة {trade_id}: {str(e)}")
            return {}

    def delete_trade(self, trade_id: str) -> bool:
        """حذف صفقة محددة"""
        try:
            with self.get_db_connection() as conn:
                conn.execute('DELETE FROM trades WHERE trade_id = ?', (str(trade_id),))
                conn.execute('DELETE FROM technical_indicators WHERE trade_id = ?', (str(trade_id),))
                conn.commit()

            logger.debug(f"🗑️ تم حذف الصفقة: {trade_id}")
            return True

        except Exception as e:
            logger.error(f"❌ خطأ في حذف الصفقة {trade_id}: {str(e)}")
            return False

    def export_trades_to_csv(self, filename: str, date_range: Optional[tuple] = None) -> bool:
        """تصدير الصفقات إلى ملف CSV"""
        try:
            trades = self.get_all_trades() if not date_range else self.get_trades_by_date_range(*date_range)

            if len(trades) == 0:
                logger.warning("⚠️ لا توجد صفقات للتصدير")
                return False

            # تحويل إلى DataFrame
            df = pd.DataFrame(trades)

            # ✅ **التحديث: التأكد من أن المجلد موجود**
            os.makedirs(os.path.dirname(filename), exist_ok=True)

            # حفظ إلى ملف CSV
            df.to_csv(filename, index=False, encoding='utf-8')

            logger.info(f"📤 تم تصدير {len(trades)} صفقة إلى: {filename}")
            return True

        except Exception as e:
            logger.error(f"❌ خطأ في تصدير الصفقات إلى CSV: {str(e)}")
            return False

    def get_statistics(self) -> Dict[str, Any]:
        """الحصول على إحصائيات عامة للصفقات"""
        try:
            with self.get_db_connection() as conn:
                # عدد الصفقات الإجمالي
                cursor = conn.execute('SELECT COUNT(*) as total FROM trades')
                total_trades = cursor.fetchone()['total']

                # عدد الصفقات المفتوحة
                cursor = conn.execute('SELECT COUNT(*) as open_count FROM trades WHERE status = ?', ('OPEN',))
                open_trades = cursor.fetchone()['open_count']

                # عدد الصفقات المغلقة
                cursor = conn.execute('SELECT COUNT(*) as closed_count FROM trades WHERE status = ?', ('CLOSED',))
                closed_trades = cursor.fetchone()['closed_count']

                # إجمالي الربح
                cursor = conn.execute('SELECT SUM(profit) as total_profit FROM trades WHERE status = ?', ('CLOSED',))
                total_profit = cursor.fetchone()['total_profit'] or 0

                # معدل الربح
                if closed_trades > 0:
                    cursor = conn.execute('''
                        SELECT COUNT(*) as winning_count FROM trades 
                        WHERE status = ? AND is_won = 1
                    ''', ('CLOSED',))
                    winning_trades = cursor.fetchone()['winning_count']
                    win_rate = (winning_trades / closed_trades) * 100
                else:
                    win_rate = 0

                # الصفقة الأربح والأكثر خسارة
                cursor = conn.execute('''
                    SELECT MAX(profit) as max_profit, MIN(profit) as max_loss 
                    FROM trades WHERE status = ?
                ''', ('CLOSED',))
                profit_row = cursor.fetchone()
                max_profit = profit_row['max_profit'] or 0
                max_loss = profit_row['max_loss'] or 0

                stats = {
                    'total_trades': int(total_trades),
                    'open_trades': int(open_trades),
                    'closed_trades': int(closed_trades),
                    'total_profit': float(total_profit),
                    'win_rate': float(win_rate),
                    'max_profit': float(max_profit),
                    'max_loss': float(max_loss),
                    'last_updated': datetime.now().isoformat()
                }

                return stats

        except Exception as e:
            logger.error(f"❌ خطأ في جلب الإحصائيات: {str(e)}")
            return {}

    def clear_old_trades(self, days_old: int = 30) -> bool:
        """حذف الصفقات القديمة"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days_old)

            with self.get_db_connection() as conn:
                # حذف المؤشرات الفنية القديمة
                conn.execute('''
                    DELETE FROM technical_indicators 
                    WHERE trade_id IN (
                        SELECT trade_id FROM trades 
                        WHERE created_at < ?
                    )
                ''', (cutoff_date.isoformat(),))

                # حذف الصفقات القديمة
                conn.execute('''
                    DELETE FROM trades 
                    WHERE created_at < ?
                ''', (cutoff_date.isoformat(),))

                conn.commit()

            logger.info(f"🧹 تم حذف الصفقات الأقدم من {days_old} يوم")
            return True

        except Exception as e:
            logger.error(f"❌ خطأ في حذف الصفقات القديمة: {str(e)}")
            return False

    # ✅ **إضافة الدالة المفقودة المطلوبة من main.py**
    def save_trades(self, trades_list: List[Dict[str, Any]]) -> bool:
        """
        حفظ قائمة من الصفقات في قاعدة البيانات.
        اسم بديل لتوحيد الواجهة مع دوال أخرى قد تستخدمها main.py.
        """
        try:
            success_count = 0
            total_trades = len(trades_list) if trades_list else 0

            if total_trades == 0:
                logger.warning("⚠️ لا توجد صفقات لحفظها")
                return True

            # ✅ **التحديث: استخدام معاملة واحدة لتحسين الأداء**
            with self.get_db_connection() as conn:
                for trade in trades_list:
                    try:
                        # تحويل التواريخ إلى نصوص
                        entry_time_str = trade['entry_time'].isoformat() if hasattr(trade['entry_time'], 'isoformat') else str(trade['entry_time'])
                        exit_time_str = trade.get('exit_time')
                        if exit_time_str and hasattr(exit_time_str, 'isoformat'):
                            exit_time_str = exit_time_str.isoformat()
                        elif exit_time_str:
                            exit_time_str = str(exit_time_str)

                        # ✅ **التحديث: التأكد من أن القيم الرقمية صحيحة**
                        def safe_float(value, default=0.0):
                            try:
                                return float(value) if value is not None else default
                            except (ValueError, TypeError):
                                return default

                        def safe_bool(value, default=False):
                            if isinstance(value, bool):
                                return value
                            if isinstance(value, (int, float)):
                                return bool(value)
                            if isinstance(value, str):
                                return value.lower() in ['true', '1', 'yes']
                            return default

                        # إدخال الصفقة - تمت إضافة 'confidence'
                        conn.execute('''
                            INSERT OR REPLACE INTO trades 
                            (trade_id, symbol, trade_type, entry_time, entry_price, exit_time, exit_price,
                             sl_price, tp_price, sl_pips, tp_pips, lot_size, status, profit, is_won, 
                             close_reason, confidence, magic_number, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''', (
                            str(trade['trade_id']),
                            str(trade.get('symbol', SYMBOL)),
                            str(trade['type']),
                            entry_time_str,
                            safe_float(trade.get('entry_price')),
                            exit_time_str,
                            safe_float(trade.get('exit_price')),
                            safe_float(trade.get('sl_price')),
                            safe_float(trade.get('tp_price')),
                            safe_float(trade.get('sl_pips')),
                            safe_float(trade.get('tp_pips')),
                            safe_float(trade.get('lot_size', 0.01)),
                            str(trade.get('status', 'UNKNOWN')),
                            safe_float(trade.get('profit')),
                            safe_bool(trade.get('is_won')),
                            str(trade.get('close_reason', 'UNKNOWN')),
                            safe_float(trade.get('confidence', 0.0)), # ✅ **إضافة confidence**
                            int(MAGIC_NUMBER),
                            datetime.now().isoformat(),
                            datetime.now().isoformat()
                        ))
                        success_count += 1
                    except Exception as e:
                        logger.warning(f"⚠️ خطأ في حفظ الصفقة {trade.get('trade_id', 'UNKNOWN')}: {e}")
                        continue # تجاهل الصفقات المعطوبة

                conn.commit()

            logger.info(f"💾 تم حفظ {success_count}/{total_trades} صفقة في قاعدة البيانات.")
            return success_count > 0 # ✅ **التحديث: إرجاع True إذا تم حفظ صفقة واحدة على الأقل**

        except Exception as e:
            logger.error(f"❌ خطأ في حفظ قائمة الصفقات: {str(e)}")
            return False

# إنشاء نسخة عامة للاستخدام
trade_recorder = TradeRecorder()

def get_trade_recorder() -> TradeRecorder:
    """الحصول على نسخة من مسجل الصفقات"""
    return trade_recorder