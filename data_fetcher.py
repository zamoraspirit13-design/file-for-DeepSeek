# src/data_processing/data_fetcher.py

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import time
from typing import Optional, Dict, Any
import pytz

from config.mt5_config import MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, SYMBOL
from config.trading_config import CAIRO_TZ
from src.utils.logger import get_logger

logger = get_logger(__name__)

class MT5DataFetcher:
    """مجلب البيانات المتقدم من MT5 مع إدارة الاتصال وإعادة المحاولة"""
    
    def __init__(self):
        self.is_connected = False
        self.symbol_info = None
        self.point = 0.0
        self.digits = 0
        self.max_retries = 3 # ✅ **إضافة عدد محاولات إعادة الاتصال**
        self.retry_delay = 5 # ✅ **إضافة تأخير بين المحاولات**
        
    def connect(self) -> bool:
        """الاتصال بـ MT5 مع إعادة المحاولة التلقائية"""
        for attempt in range(self.max_retries):
            try:
                if not mt5.initialize():
                    logger.error("❌ فشل تهيئة MT5")
                    if attempt < self.max_retries - 1:
                        logger.info(f"🔄 محاولة إعادة الاتصال ({attempt + 1}/{self.max_retries})...")
                        time.sleep(self.retry_delay)
                        continue
                    return False
                    
                # تسجيل الدخول
                authorized = mt5.login(
                    login=MT5_LOGIN,
                    password=MT5_PASSWORD,
                    server=MT5_SERVER
                )
                
                if not authorized:
                    logger.error("❌ فشل تسجيل الدخول إلى MT5")
                    if attempt < self.max_retries - 1:
                        logger.info(f"🔄 محاولة إعادة الاتصال ({attempt + 1}/{self.max_retries})...")
                        time.sleep(self.retry_delay)
                        continue
                    return False
                    
                # التحقق من الرمز
                self.symbol_info = mt5.symbol_info(SYMBOL)
                if self.symbol_info is None:
                    logger.error(f"❌ الرمز {SYMBOL} غير متوفر")
                    if attempt < self.max_retries - 1:
                        logger.info(f"🔄 محاولة إعادة الاتصال ({attempt + 1}/{self.max_retries})...")
                        time.sleep(self.retry_delay)
                        continue
                    return False
                    
                if not self.symbol_info.visible:
                    if not mt5.symbol_select(SYMBOL, True):
                        logger.error(f"❌ فشل في اختيار الرمز {SYMBOL}")
                        if attempt < self.max_retries - 1:
                            logger.info(f"🔄 محاولة إعادة الاتصال ({attempt + 1}/{self.max_retries})...")
                            time.sleep(self.retry_delay)
                            continue
                        return False
                    
                self.point = self.symbol_info.point
                self.digits = self.symbol_info.digits
                
                self.is_connected = True
                logger.info(f"✅ تم الاتصال بنجاح بـ MT5 - الرمز: {SYMBOL}")
                return True
                
            except Exception as e:
                logger.error(f"❌ خطأ في الاتصال بـ MT5 (المحاولة {attempt + 1}): {str(e)}")
                if attempt < self.max_retries - 1:
                    logger.info(f"🔄 محاولة إعادة الاتصال ({attempt + 1}/{self.max_retries})...")
                    time.sleep(self.retry_delay)
                else:
                    self.is_connected = False
                    return False
        return False
    
    def disconnect(self):
        """قطع الاتصال بـ MT5"""
        try:
            if mt5 and self.is_connected:
                mt5.shutdown()
            self.is_connected = False
            logger.info("🔌 تم قطع الاتصال بـ MT5")
        except Exception as e:
            logger.error(f"❌ خطأ في قطع الاتصال: {str(e)}")
    
    def reconnect(self) -> bool:
        """إعادة الاتصال التلقائية"""
        logger.info("🔄 محاولة إعادة الاتصال بـ MT5...")
        self.disconnect()
        time.sleep(self.retry_delay)
        return self.connect()
    
    def get_account_info(self) -> Optional[Dict[str, Any]]:
        """جلب معلومات الحساب"""
        if not self.is_connected:
            if not self.connect():
                return None
                
        try:
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("❌ فشل في جلب معلومات الحساب")
                # محاولة إعادة الاتصال
                if self.reconnect():
                    account_info = mt5.account_info()
                    if account_info is None:
                        return None
                else:
                    return None
                
            return {
                'balance': account_info.balance,
                'equity': account_info.equity,
                'margin': account_info.margin,
                'free_margin': account_info.margin_free,
                'margin_level': account_info.margin_level,
                'currency': account_info.currency,
                'leverage': account_info.leverage
            }
        except Exception as e:
            logger.error(f"❌ خطأ في جلب معلومات الحساب: {str(e)}")
            # محاولة إعادة الاتصال
            if self.reconnect():
                return self.get_account_info()
            return None
    
    def get_historical_data(self, days_back: int = 60, timeframe: str = 'M1') -> Optional[pd.DataFrame]:
        """جلب البيانات التاريخية"""
        if not self.is_connected:
            if not self.connect():
                return None
                
        try:
            # تحويل إطار الزمني
            timeframe_map = {
                'M1': mt5.TIMEFRAME_M1,
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'M30': mt5.TIMEFRAME_M30,
                'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4,
                'D1': mt5.TIMEFRAME_D1,
                'W1': mt5.TIMEFRAME_W1
            }
            
            mt5_timeframe = timeframe_map.get(timeframe, mt5.TIMEFRAME_M1)
            
            # حساب التواريخ
            to_date = datetime.now(CAIRO_TZ)
            from_date = to_date - timedelta(days=days_back)
            
            # جلب البيانات
            rates = mt5.copy_rates_range(SYMBOL, mt5_timeframe, from_date, to_date)
            
            if rates is None or len(rates) == 0:
                logger.error("❌ فشل في جلب البيانات التاريخية")
                # محاولة إعادة الاتصال
                if self.reconnect():
                    rates = mt5.copy_rates_range(SYMBOL, mt5_timeframe, from_date, to_date)
                    if rates is None or len(rates) == 0:
                        return None
                else:
                    return None
                
            # تحويل إلى DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df = df.set_index('time')
            
            # ✅ **التحديث: التأكد من أن أسماء الأعمدة موحدة**
            expected_columns = ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']
            if len(df.columns) == len(expected_columns):
                df.columns = expected_columns
            else:
                logger.warning(f"⚠️ أسماء أعمدة البيانات غير متوقعة: {df.columns.tolist()}")
            
            # ✅ **التحديث: التأكد من أن الفهرس هو DatetimeIndex**
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
                
            logger.info(f"📊 تم جلب {len(df)} نقطة بيانات تاريخية")
            return df
            
        except Exception as e:
            logger.error(f"❌ خطأ في جلب البيانات التاريخية: {str(e)}")
            # محاولة إعادة الاتصال
            if self.reconnect():
                return self.get_historical_data(days_back, timeframe)
            return None
    
    def get_current_price(self) -> Optional[Dict[str, float]]:
        """جلب السعر الحالي"""
        if not self.is_connected:
            if not self.connect():
                return None
                
        try:
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                logger.error("❌ فشل في جلب السعر الحالي")
                # محاولة إعادة الاتصال
                if self.reconnect():
                    tick = mt5.symbol_info_tick(SYMBOL)
                    if tick is None:
                        return None
                else:
                    return None
                
            return {
                'bid': tick.bid,
                'ask': tick.ask,
                'last': tick.last,
                'volume': tick.volume,
                'time': datetime.fromtimestamp(tick.time)
            }
        except Exception as e:
            logger.error(f"❌ خطأ في جلب السعر الحالي: {str(e)}")
            # محاولة إعادة الاتصال
            if self.reconnect():
                return self.get_current_price()
            return None
    
    def get_market_depth(self) -> Optional[Dict[str, Any]]:
        """جلب عمق السوق"""
        if not self.is_connected:
            if not self.connect():
                return None
                
        try:
            book = mt5.market_book_get(SYMBOL)
            if book is None:
                logger.error("❌ فشل في جلب عمق السوق")
                # محاولة إعادة الاتصال
                if self.reconnect():
                    book = mt5.market_book_get(SYMBOL)
                    if book is None:
                        return None
                else:
                    return None
                
            return {
                'bids': [{'price': item.price, 'volume': item.volume} for item in book if item.type == 1],
                'asks': [{'price': item.price, 'volume': item.volume} for item in book if item.type == 2],
                'timestamp': datetime.now()
            }
        except Exception as e:
            logger.error(f"❌ خطأ في جلب عمق السوق: {str(e)}")
            # محاولة إعادة الاتصال
            if self.reconnect():
                return self.get_market_depth()
            return None
    
    def is_market_open(self) -> bool:
        """التحقق من فتح السوق"""
        if not self.is_connected:
            if not self.connect():
                return False
                
        try:
            symbol_info = mt5.symbol_info(SYMBOL)
            if symbol_info is None:
                # محاولة إعادة الاتصال
                if self.reconnect():
                    symbol_info = mt5.symbol_info(SYMBOL)
                    if symbol_info is None:
                        return False
                else:
                    return False
            return symbol_info.trade_mode != mt5.SYMBOL_TRADE_MODE_DISABLED
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من حالة السوق: {str(e)}")
            # محاولة إعادة الاتصال
            if self.reconnect():
                return self.is_market_open()
            return False
    
    def get_symbol_info(self) -> Optional[Dict[str, Any]]:
        """جلب معلومات الرمز"""
        if not self.is_connected:
            if not self.connect():
                return None
                
        try:
            symbol_info = mt5.symbol_info(SYMBOL)
            if symbol_info is None:
                # محاولة إعادة الاتصال
                if self.reconnect():
                    symbol_info = mt5.symbol_info(SYMBOL)
                    if symbol_info is None:
                        return None
                else:
                    return None
                
            return {
                'symbol': symbol_info.name,
                'digits': symbol_info.digits,
                'point': symbol_info.point,
                'spread': symbol_info.spread,
                'bid': symbol_info.bid,
                'ask': symbol_info.ask,
                'volume_min': symbol_info.volume_min,
                'volume_max': symbol_info.volume_max,
                'volume_step': symbol_info.volume_step,
                'swap_long': symbol_info.swap_long,
                'swap_short': symbol_info.swap_short,
                'trade_mode': symbol_info.trade_mode
            }
        except Exception as e:
            logger.error(f"❌ خطأ في جلب معلومات الرمز: {str(e)}")
            # محاولة إعادة الاتصال
            if self.reconnect():
                return self.get_symbol_info()
            return None

# إنشاء نسخة عامة للاستخدام
data_fetcher = MT5DataFetcher()

def get_data_fetcher() -> MT5DataFetcher:
    """الحصول على نسخة من مجلب البيانات"""
    return data_fetcher