# scripts/start_trading.py
# -*- coding: utf-8 -*-

"""
سكريبت بدء التداول
Trading Start Script
مسؤول عن تهيئة وتشغيل نظام التداول الذكي
"""

import os
import sys
import logging
from datetime import datetime, time
import time as time_module
import signal
import threading
from typing import Dict, List, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# إضافة المسار الجذر للمشروع
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# استيراد الأدوات المساعدة
from src.utils.logger import setup_logger, get_logger
from src.utils.helpers import get_performance_timer

# إعداد المسجل
logger = setup_logger("trading_script", "logs/trading_logs/trading_script.log")
performance_timer = get_performance_timer()

class TradingScript:
    """سكريبت التداول الرئيسي"""
    
    def __init__(self):
        self.is_running = False
        self.shutdown_event = threading.Event()
        self.trading_engine = None
        self.strategy_manager = None
        self.risk_manager = None
        self.telegram_bot = None
        self.health_monitor = None
        self.performance_dashboard = None
        self.online_predictor = None
        
    def setup_signal_handlers(self):
        """إعداد معالجات الإشارات"""
        try:
            signal.signal(signal.SIGINT, self.signal_handler)
            signal.signal(signal.SIGTERM, self.signal_handler)
            logger.info("📡 تم إعداد معالجات الإشارات")
        except Exception as e:
            logger.error(f"❌ خطأ في إعداد معالجات الإشارات: {str(e)}")
    
    def signal_handler(self, signum, frame):
        """معالج الإشارات"""
        logger.info(f"📡 تم استقبال إشارة {signum} - جاري إيقاف النظام...")
        self.shutdown()
    
    def initialize_components(self) -> bool:
        """تهيئة المكونات"""
        try:
            logger.info("🚀 جاري تهيئة مكونات التداول...")
            performance_timer.start()
            
            # محاولة استيراد وتهيئة كل مكون
            components = [
                ('محرك التداول', 'src.trading.trading_engine', 'get_trading_engine'),
                ('مدير الاستراتيجيات', 'src.trading.strategy_manager', 'get_strategy_manager'),
                ('مدير المخاطر', 'src.trading.risk_management', 'get_risk_manager'),
                ('بوت تليجرام', 'src.monitoring.telegram_bot', 'get_telegram_bot'),
                ('مراقب الصحة', 'src.monitoring.health_monitor', 'get_health_monitor'),
                ('لوحة الأداء', 'src.monitoring.performance_dashboard', 'get_performance_dashboard'),
                ('التنبؤ المباشر', 'src.ai_models.online_learning.online_models', 'get_online_trading_predictor')
            ]
            
            initialized_components = 0
            
            for component_name, module_path, function_name in components:
                try:
                    # استيراد الوحدة
                    module = __import__(module_path, fromlist=[function_name])
                    
                    # استيراد الدالة
                    get_function = getattr(module, function_name)
                    
                    # الحصول على النسخة
                    component_instance = get_function()
                    
                    # تعيين المكون
                    setattr(self, component_name.split()[0].replace('ال', ''), component_instance)
                    initialized_components += 1
                    
                    logger.info(f"✅ تم تهيئة {component_name} بنجاح")
                    
                except ImportError as e:
                    logger.warning(f"⚠️ فشل في استيراد {component_name}: {str(e)}")
                except AttributeError as e:
                    logger.warning(f"⚠️ الدالة {function_name} غير موجودة في {module_path}: {str(e)}")
                except Exception as e:
                    logger.warning(f"⚠️ خطأ في تهيئة {component_name}: {str(e)}")
            
            performance_timer.stop()
            elapsed_time = performance_timer.get_elapsed_time()
            
            if initialized_components > 0:
                logger.info(f"✅ تم تهيئة {initialized_components} من أصل {len(components)} مكون في {elapsed_time:.2f} ثانية")
                return True
            else:
                logger.error(f"❌ فشل في تهيئة أي مكون من {len(components)} مكون بعد {elapsed_time:.2f} ثانية")
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في تهيئة المكونات: {str(e)}")
            return False
    
    def connect_to_mt5(self) -> bool:
        """الاتصال بـ MT5"""
        try:
            if self.trading_engine is None:
                logger.error("❌ محرك التداول غير متوفر")
                return False
            
            logger.info("🔗 جاري الاتصال بـ MT5...")
            connected = self.trading_engine.connect_to_mt5()
            
            if connected:
                logger.info("✅ تم الاتصال بـ MT5 بنجاح")
                return True
            else:
                logger.error("❌ فشل في الاتصال بـ MT5")
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في الاتصال بـ MT5: {str(e)}")
            return False
    
    def disconnect_from_mt5(self):
        """قطع الاتصال بـ MT5"""
        try:
            if self.trading_engine is not None:
                logger.info("🔌 جاري قطع الاتصال بـ MT5...")
                self.trading_engine.disconnect_from_mt5()
                logger.info("✅ تم قطع الاتصال بـ MT5")
        except Exception as e:
            logger.error(f"❌ خطأ في قطع الاتصال بـ MT5: {str(e)}")
    
    def start_trading_engine(self) -> bool:
        """بدء محرك التداول"""
        try:
            if self.trading_engine is None:
                logger.error("❌ محرك التداول غير متوفر")
                return False
            
            logger.info("🎮 جاري بدء محرك التداول...")
            
            # التحقق من الاتصال بـ MT5
            if not self.trading_engine.is_connected:
                if not self.connect_to_mt5():
                    return False
            
            # بدء التداول (إذا كانت الدالة متوفرة)
            if hasattr(self.trading_engine, 'start_trading'):
                started = self.trading_engine.start_trading()
                if started:
                    self.is_running = True
                    logger.info("✅ تم بدء محرك التداول بنجاح")
                    return True
                else:
                    logger.error("❌ فشل في بدء محرك التداول")
                    return False
            else:
                # إذا لم تكن الدالة متوفرة، نعتبر أن المحرك بدأ
                self.is_running = True
                logger.info("✅ محرك التداول جاهز (لا توجد دالة start_trading)")
                return True
                
        except Exception as e:
            logger.error(f"❌ خطأ في بدء محرك التداول: {str(e)}")
            return False
    
    def stop_trading_engine(self) -> bool:
        """إيقاف محرك التداول"""
        try:
            if self.trading_engine is None:
                logger.error("❌ محرك التداول غير متوفر")
                return False
            
            logger.info("⏹️ جاري إيقاف محرك التداول...")
            
            # إغلاق جميع الصفقات (إذا كانت الدالة متوفرة)
            if hasattr(self.trading_engine, 'close_all_trades'):
                self.trading_engine.close_all_trades()
            
            # إيقاف التداول (إذا كانت الدالة متوفرة)
            if hasattr(self.trading_engine, 'stop_trading'):
                stopped = self.trading_engine.stop_trading()
                if stopped:
                    logger.info("✅ تم إيقاف محرك التداول بنجاح")
                else:
                    logger.warning("⚠️ فشل في إيقاف محرك التداول")
            else:
                logger.info("✅ محرك التداول متوقف (لا توجد دالة stop_trading)")
            
            self.is_running = False
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في إيقاف محرك التداول: {str(e)}")
            return False
    
    def send_startup_message(self):
        """إرسال رسالة بدء التشغيل"""
        try:
            if self.telegram_bot is not None:
                startup_message = (
                    f"🚀 *بدأ تشغيل نظام التداول*\n\n"
                    f"🕒 التاريخ والوقت: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`\n"
                    f"📊 المكونات المهيأة: `{self._get_initialized_components_count()}`\n"
                    f"🔗 اتصال MT5: `{'متصل' if self.trading_engine and self.trading_engine.is_connected else 'غير متصل'}`"
                )
                self.telegram_bot.send_message(startup_message)
                logger.info("📤 تم إرسال رسالة بدء التشغيل إلى تليجرام")
        except Exception as e:
            logger.error(f"❌ خطأ في إرسال رسالة بدء التشغيل: {str(e)}")
    
    def send_shutdown_message(self):
        """إرسال رسالة إيقاف التشغيل"""
        try:
            if self.telegram_bot is not None:
                shutdown_message = (
                    f"⏹️ *توقف نظام التداول*\n\n"
                    f"🕒 التاريخ والوقت: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`\n"
                    f"📊 المكونات المهيأة: `{self._get_initialized_components_count()}`\n"
                    f"🔗 اتصال MT5: `{'متصل' if self.trading_engine and self.trading_engine.is_connected else 'غير متصل'}`"
                )
                self.telegram_bot.send_message(shutdown_message)
                logger.info("📤 تم إرسال رسالة إيقاف التشغيل إلى تليجرام")
        except Exception as e:
            logger.error(f"❌ خطأ في إرسال رسالة إيقاف التشغيل: {str(e)}")
    
    def _get_initialized_components_count(self) -> int:
        """الحصول على عدد المكونات المهيأة"""
        count = 0
        components = [
            self.trading_engine,
            self.strategy_manager,
            self.risk_manager,
            self.telegram_bot,
            self.health_monitor,
            self.performance_dashboard,
            self.online_predictor
        ]
        for component in components:
            if component is not None:
                count += 1
        return count
    
    def execute_trading_cycle(self) -> bool:
        """تنفيذ دورة التداول"""
        try:
            if not self.is_running:
                return False
            
            # تنفيذ استراتيجية التداول (إذا كانت الدالة متوفرة)
            if self.trading_engine is not None and hasattr(self.trading_engine, 'execute_trading_strategy'):
                success = self.trading_engine.execute_trading_strategy()
                if success:
                    logger.info("✅ تم تنفيذ دورة التداول بنجاح")
                else:
                    logger.warning("⚠️ فشل في تنفيذ دورة التداول")
                return success
            else:
                logger.debug("⏸️ لا توجد دالة تنفيذ استراتيجية التداول")
                return True
                
        except Exception as e:
            logger.error(f"❌ خطأ في تنفيذ دورة التداول: {str(e)}")
            return False
    
    def monitor_system_health(self):
        """مراقبة صحة النظام"""
        try:
            # تحديث معلومات الحساب (إذا كانت الدالة متوفرة)
            if self.trading_engine is not None and hasattr(self.trading_engine, 'update_account_info'):
                self.trading_engine.update_account_info()
            
            # مراقبة الصحة (إذا كانت الدالة متوفرة)
            if self.health_monitor is not None and hasattr(self.health_monitor, 'get_current_health_status'):
                health_status = self.health_monitor.get_current_health_status()
                if health_status:
                    logger.debug(f"🏥 حالة الصحة: {health_status.get('overall_status', 'UNKNOWN')}")
            
            # تحديث لوحة الأداء (إذا كانت الدالة متوفرة)
            if self.performance_dashboard is not None and hasattr(self.performance_dashboard, 'update_system_health'):
                self.performance_dashboard.update_system_health({})
                
        except Exception as e:
            logger.error(f"❌ خطأ في مراقبة صحة النظام: {str(e)}")
    
    def trading_loop(self):
        """حلقة التداول الرئيسية"""
        logger.info("🔄 بدء حلقة التداول الرئيسية...")
        
        last_health_check = time_module.time()
        last_trade_execution = time_module.time()
        
        while self.is_running and not self.shutdown_event.is_set():
            try:
                current_time = time_module.time()
                
                # تنفيذ استراتيجية التداول كل ثانية
                if current_time - last_trade_execution >= 1.0:
                    self.execute_trading_cycle()
                    last_trade_execution = current_time
                
                # مراقبة صحة النظام كل 30 ثانية
                if current_time - last_health_check >= 30.0:
                    self.monitor_system_health()
                    last_health_check = current_time
                
                # النوم قليلاً لتجنب الحمل الزائد
                self.shutdown_event.wait(0.1)
                
            except Exception as e:
                logger.error(f"❌ خطأ في حلقة التداول: {str(e)}")
                time_module.sleep(5)
    
    def start_trading_thread(self):
        """بدء خيط التداول"""
        try:
            if not self.is_running:
                logger.error("❌ النظام غير قيد التشغيل")
                return False
            
            # إنشاء وبدء خيط التداول
            self.trading_thread = threading.Thread(target=self.trading_loop, daemon=True)
            self.trading_thread.start()
            
            logger.info("🧵 تم بدء خيط التداول بنجاح")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في بدء خيط التداول: {str(e)}")
            return False

    # ✅ **إضافة دالة لتنفيذ الدورة الكاملة للنظام**
    def execute_full_trading_cycle(self) -> bool:
        """تنفيذ الدورة الكاملة للنظام"""
        try:
            logger.info("🔄 جاري تنفيذ الدورة الكاملة للنظام...")
            
            # 1. التأكد من تهيئة المكونات
            if not self.initialize_components():
                logger.error("❌ فشل في تهيئة المكونات")
                return False
            
            # 2. الاتصال بـ MT5
            if not self.connect_to_mt5():
                logger.error("❌ فشل في الاتصال بـ MT5")
                return False
            
            # 3. استيراد المكونات المطلوبة
            try:
                from src.backtesting.random_backtester import get_backtester
                from src.backtesting.strategy_backtester import get_strategy_backtester
                from src.backtesting.performance_analyzer import get_performance_analyzer
                from src.trading.strategy_manager import get_strategy_manager
                
                random_backtester = get_backtester()
                strategy_backtester = get_strategy_backtester()
                performance_analyzer = get_performance_analyzer()
                strategy_manager = get_strategy_manager()
            except Exception as e:
                logger.error(f"❌ خطأ في استيراد المكونات: {str(e)}")
                return False
            
            # 4. تحميل البيانات التاريخية
            logger.info("📥 جاري تحميل البيانات التاريخية...")
            if not random_backtester.load_historical_data():
                logger.error("❌ فشل في تحميل البيانات التاريخية")
                return False
            
            # 5. تنفيذ الاختبار العشوائي
            logger.info("🎲 جاري تنفيذ الاختبار العشوائي...")
            random_results = random_backtester.run_backtest(trade_count=10000)  # 10,000 صفقة كما طلبت
            
            if not random_results or len(random_results.get('trades', [])) == 0:
                logger.error("❌ فشل في الاختبار العشوائي")
                return False
            
            logger.info(f"✅ تم تنفيذ الاختبار العشوائي - {len(random_results['trades'])} صفقة")
            
            # 6. تحليل نتائج الاختبار العشوائي
            logger.info("📊 جاري تحليل نتائج الاختبار العشوائي...")
            random_analysis = performance_analyzer.generate_performance_report(random_results['trades'])
            
            if not random_analysis:
                logger.error("❌ فشل في تحليل نتائج الاختبار العشوائي")
                return False
            
            # 7. إنشاء استراتيجية من تحليل الأنماط
            logger.info("🏗️ جاري إنشاء استراتيجية من تحليل الأنماط...")
            pattern_analysis = random_analysis.get('pattern_analysis', {})
            
            if not pattern_analysis:
                logger.error("❌ لا توجد بيانات تحليل أنماط لإنشاء الاستراتيجية")
                return False
            
            strategy_created = strategy_manager.create_strategy_from_patterns(
                pattern_analysis, 
                "initial_pattern_strategy"
            )
            
            if not strategy_created:
                logger.error("❌ فشل في إنشاء الاستراتيجية من الأنماط")
                return False
            
            logger.info("✅ تم إنشاء الاستراتيجية بنجاح")
            
            # 8. تفعيل الاستراتيجية
            strategy_manager.activate_strategy("initial_pattern_strategy")
            
            # 9. حفظ الاستراتيجيات
            strategy_manager.save_strategies()
            
            # 10. بدء محرك التداول
            if not self.start_trading_engine():
                logger.error("❌ فشل في بدء محرك التداول")
                return False
            
            # 11. إرسال رسالة بدء التشغيل
            self.send_startup_message()
            
            logger.info("✅ تم تنفيذ الدورة الكاملة للنظام بنجاح")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في تنفيذ الدورة الكاملة: {str(e)}")
            return False

    def shutdown(self):
        """إيقاف النظام"""
        try:
            logger.info("⏹️ جاري إيقاف نظام التداول...")
            
            # تعيين حدث الإيقاف
            self.shutdown_event.set()
            self.is_running = False
            
            # إيقاف محرك التداول
            self.stop_trading_engine()
            
            # قطع الاتصال بـ MT5
            self.disconnect_from_mt5()
            
            # إرسال رسالة إيقاف التشغيل
            self.send_shutdown_message()
            
            # انتظار إيقاف الخيوط
            if hasattr(self, 'trading_thread') and self.trading_thread is not None:
                self.trading_thread.join(timeout=5)
            
            logger.info("✅ تم إيقاف نظام التداول بنجاح")
            
        except Exception as e:
            logger.error(f"❌ خطأ في إيقاف النظام: {str(e)}")
    
    def run(self):
        """تشغيل النظام"""
        try:
            logger.info("🚀 بدء تشغيل سكريبت التداول...")
            logger.info(f"📅 التاريخ والوقت: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # إعداد معالجات الإشارات
            self.setup_signal_handlers()
            
            # تنفيذ الدورة الكاملة
            if not self.execute_full_trading_cycle():
                logger.error("❌ فشل في تنفيذ الدورة الكاملة")
                self.shutdown()
                return False
            
            # بدء خيط التداول
            if not self.start_trading_thread():
                logger.error("❌ فشل في بدء خيط التداول")
                self.shutdown()
                return False
            
            logger.info("✅ النظام قيد التشغيل - اضغط Ctrl+C للإيقاف")
            
            # الانتظار حتى الإيقاف
            try:
                while self.is_running:
                    time_module.sleep(1)
            except KeyboardInterrupt:
                logger.info("📡 تم استقبال إشارة إيقاف من المستخدم")
            
            # إيقاف النظام
            self.shutdown()
            
            logger.info("👋 وداعاً! تم إيقاف سكريبت التداول")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في تشغيل النظام: {str(e)}")
            self.shutdown()
            return False

# تعريف الكائن TradingSystem للاستيراد من main.py
class TradingSystem:
    """كائن نظام التداول للاستيراد من main.py"""
    
    def __init__(self):
        self.script = TradingScript()
    
    def run(self) -> bool:
        """تشغيل نظام التداول"""
        return self.script.run()

# تعريف الدالة الرئيسية للاستيراد
def main() -> bool:
    """الدالة الرئيسية لسكريبت التداول"""
    try:
        # إنشاء وتشغيل سكريبت التداول
        trading_script = TradingScript()
        success = trading_script.run()
        return success
    except Exception as e:
        logger.error(f"❌ خطأ في الدالة الرئيسية: {str(e)}")
        return False

# التأكد من أن هذا هو الملف الرئيسي قبل التشغيل
if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)