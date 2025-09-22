# src/monitoring/health_monitor.py

import psutil
import logging
import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import threading
from collections import deque
import warnings
warnings.filterwarnings('ignore')

from config.mt5_config import MT5_LOGIN
from src.monitoring.telegram_bot import get_telegram_bot
from src.utils.logger import get_logger

logger = get_logger(__name__)

class SystemHealthMonitor:
    """مراقب صحة النظام"""
    
    def __init__(self):
        self.is_monitoring = False
        self.monitor_thread = None
        self.health_history = deque(maxlen=1000)
        self.alert_thresholds = {
            'cpu_usage': 90,  # نسبة CPU
            'memory_usage': 90,  # نسبة الذاكرة
            'disk_usage': 95,  # نسبة القرص
            'temperature': 80,  # درجة الحرارة (إذا كانت متوفرة)
            'mt5_connection_timeout': 30,  # ثواني
            'telegram_connection_timeout': 30  # ثواني
        }
        self.system_metrics = {
            'start_time': datetime.now(),
            'restart_count': 0,
            'alert_count': 0
        }
        self.last_alert_time = datetime.now() - timedelta(minutes=5)  # تأخير التنبيهات
        self.telegram_bot = get_telegram_bot()
        
    def start_monitoring(self, interval_seconds: int = 60) -> bool:
        """بدء مراقبة الصحة"""
        try:
            if self.is_monitoring:
                logger.warning("⚠️ المراقبة قيد التشغيل بالفعل")
                return False
            
            self.is_monitoring = True
            self.monitor_thread = threading.Thread(
                target=self._monitoring_loop,
                args=(interval_seconds,),
                daemon=True
            )
            self.monitor_thread.start()
            
            logger.info(f"🏥 تم بدء مراقبة صحة النظام كل {interval_seconds} ثانية")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في بدء مراقبة الصحة: {str(e)}")
            return False
    
    def stop_monitoring(self) -> bool:
        """إيقاف مراقبة الصحة"""
        try:
            if not self.is_monitoring:
                logger.warning("⚠️ المراقبة غير قيد التشغيل")
                return False
            
            self.is_monitoring = False
            if self.monitor_thread:
                self.monitor_thread.join(timeout=5)
            
            logger.info("⏹️ تم إيقاف مراقبة صحة النظام")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في إيقاف مراقبة الصحة: {str(e)}")
            return False
    
    def _monitoring_loop(self, interval_seconds: int):
        """حلقة المراقبة"""
        while self.is_monitoring:
            try:
                # جمع مقاييس الصحة
                health_metrics = self.collect_health_metrics()
                
                # تخزين التاريخ
                self.health_history.append({
                    'timestamp': datetime.now().isoformat(),
                    'metrics': health_metrics
                })
                
                # التحقق من التنبيهات
                self._check_alerts(health_metrics)
                
                # الانتظار حتى الدورة التالية
                time.sleep(interval_seconds)
                
            except Exception as e:
                logger.error(f"❌ خطأ في حلقة المراقبة: {str(e)}")
                time.sleep(interval_seconds)
    
    def collect_health_metrics(self) -> Dict[str, Any]:
        """جمع مقاييس صحة النظام"""
        try:
            # جمع معلومات النظام
            cpu_percent = psutil.cpu_percent(interval=1)
            memory_info = psutil.virtual_memory()
            disk_info = psutil.disk_usage('/')
            
            # جمع معلومات الشبكة
            net_io = psutil.net_io_counters()
            
            # جمع معلومات العمليات
            processes = psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent'])
            process_count = len(list(processes))
            
            # حساب وقت التشغيل
            uptime = datetime.now() - self.system_metrics['start_time']
            
            health_metrics = {
                'timestamp': datetime.now().isoformat(),
                'cpu': {
                    'usage_percent': cpu_percent,
                    'count': psutil.cpu_count(),
                    'freq_current': psutil.cpu_freq().current if psutil.cpu_freq() else 0
                },
                'memory': {
                    'total_gb': memory_info.total / (1024**3),
                    'available_gb': memory_info.available / (1024**3),
                    'used_gb': memory_info.used / (1024**3),
                    'usage_percent': memory_info.percent
                },
                'disk': {
                    'total_gb': disk_info.total / (1024**3),
                    'used_gb': disk_info.used / (1024**3),
                    'free_gb': disk_info.free / (1024**3),
                    'usage_percent': (disk_info.used / disk_info.total) * 100
                },
                'network': {
                    'bytes_sent_mb': net_io.bytes_sent / (1024**2),
                    'bytes_recv_mb': net_io.bytes_recv / (1024**2),
                    'packets_sent': net_io.packets_sent,
                    'packets_recv': net_io.packets_recv
                },
                'processes': {
                    'count': process_count,
                    'system_load': psutil.getloadavg() if hasattr(psutil, 'getloadavg') else [0, 0, 0]
                },
                'system': {
                    'uptime_hours': uptime.total_seconds() / 3600,
                    'boot_time': datetime.fromtimestamp(psutil.boot_time()).isoformat(),
                    'platform': psutil.OS_NAME if hasattr(psutil, 'OS_NAME') else 'Unknown'
                }
            }
            
            return health_metrics
            
        except Exception as e:
            logger.error(f"❌ خطأ في جمع مقاييس الصحة: {str(e)}")
            return {}
    
    def _check_alerts(self, health_metrics: Dict[str, Any]):
        """التحقق من التنبيهات"""
        try:
            alerts = []
            
            # التحقق من استخدام CPU
            cpu_usage = health_metrics.get('cpu', {}).get('usage_percent', 0)
            if cpu_usage > self.alert_thresholds['cpu_usage']:
                alerts.append(f"استخدام CPU عالي: {cpu_usage:.1f}%")
            
            # التحقق من استخدام الذاكرة
            memory_usage = health_metrics.get('memory', {}).get('usage_percent', 0)
            if memory_usage > self.alert_thresholds['memory_usage']:
                alerts.append(f"استخدام الذاكرة عالي: {memory_usage:.1f}%")
            
            # التحقق من استخدام القرص
            disk_usage = health_metrics.get('disk', {}).get('usage_percent', 0)
            if disk_usage > self.alert_thresholds['disk_usage']:
                alerts.append(f"استخدام القرص عالي: {disk_usage:.1f}%")
            
            # إرسال التنبيهات إذا وجدت
            if alerts and self._should_send_alert():
                self._send_alerts(alerts)
                self.last_alert_time = datetime.now()
                self.system_metrics['alert_count'] += 1
                
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من التنبيهات: {str(e)}")
    
    def _should_send_alert(self) -> bool:
        """التحقق من وجوب إرسال تنبيه"""
        try:
            # التأكد من مرور 5 دقائق على الأقل بين التنبيهات
            time_since_last_alert = datetime.now() - self.last_alert_time
            return time_since_last_alert.total_seconds() >= 300  # 5 دقائق
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من وجوب التنبيه: {str(e)}")
            return True
    
    def _send_alerts(self, alerts: List[str]):
        """إرسال التنبيهات"""
        try:
            alert_message = "⚠️ *تنبيهات صحة النظام*\n\n"
            for alert in alerts:
                alert_message += f"• {alert}\n"
            
            alert_message += f"\n⏰ الوقت: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"
            
            # إرسال عبر تليجرام
            self.telegram_bot.send_message(alert_message)
            
            logger.warning(f"🚨 تم إرسال تنبيهات الصحة: {alerts}")
            
        except Exception as e:
            logger.error(f"❌ خطأ في إرسال التنبيهات: {str(e)}")
    
    def get_current_health_status(self) -> Dict[str, Any]:
        """الحصول على حالة الصحة الحالية"""
        try:
            health_metrics = self.collect_health_metrics()
            
            # تحديد حالة النظام العامة
            cpu_usage = health_metrics.get('cpu', {}).get('usage_percent', 0)
            memory_usage = health_metrics.get('memory', {}).get('usage_percent', 0)
            disk_usage = health_metrics.get('disk', {}).get('usage_percent', 0)
            
            if cpu_usage > 95 or memory_usage > 95 or disk_usage > 98:
                overall_status = 'CRITICAL'
            elif cpu_usage > 85 or memory_usage > 85 or disk_usage > 90:
                overall_status = 'WARNING'
            else:
                overall_status = 'HEALTHY'
            
            health_status = {
                'overall_status': overall_status,
                'metrics': health_metrics,
                'timestamp': datetime.now().isoformat(),
                'system_metrics': self.system_metrics.copy()
            }
            
            return health_status
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على حالة الصحة: {str(e)}")
            return {}
    
    def get_health_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """الحصول على تاريخ الصحة"""
        try:
            return list(self.health_history)[-limit:] if self.health_history else []
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على تاريخ الصحة: {str(e)}")
            return []
    
    def get_system_resources_usage(self) -> Dict[str, float]:
        """الحصول على استخدام موارد النظام"""
        try:
            health_metrics = self.collect_health_metrics()
            
            resources_usage = {
                'cpu_percent': health_metrics.get('cpu', {}).get('usage_percent', 0),
                'memory_percent': health_metrics.get('memory', {}).get('usage_percent', 0),
                'disk_percent': health_metrics.get('disk', {}).get('usage_percent', 0),
                'network_bytes_sent_mb': health_metrics.get('network', {}).get('bytes_sent_mb', 0),
                'network_bytes_recv_mb': health_metrics.get('network', {}).get('bytes_recv_mb', 0)
            }
            
            return resources_usage
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على استخدام الموارد: {str(e)}")
            return {}
    
    def get_process_info(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """الحصول على معلومات العمليات"""
        try:
            processes = []
            for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent']):
                try:
                    processes.append({
                        'pid': proc.info['pid'],
                        'name': proc.info['name'],
                        'cpu_percent': proc.info['cpu_percent'] or 0,
                        'memory_percent': proc.info['memory_percent'] or 0
                    })
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            
            # فرز حسب استخدام CPU
            processes.sort(key=lambda x: x['cpu_percent'], reverse=True)
            return processes[:top_n]
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على معلومات العمليات: {str(e)}")
            return []
    
    def restart_system_monitoring(self) -> bool:
        """إعادة تشغيل مراقبة النظام"""
        try:
            # إيقاف المراقبة الحالية
            self.stop_monitoring()
            
            # تحديث إحصائيات النظام
            self.system_metrics['restart_count'] += 1
            self.system_metrics['start_time'] = datetime.now()
            
            # بدء المراقبة الجديدة
            success = self.start_monitoring()
            
            if success:
                logger.info("🔄 تم إعادة تشغيل مراقبة النظام")
                return True
            else:
                logger.error("❌ فشل في إعادة تشغيل مراقبة النظام")
                return False
                
        except Exception as e:
            logger.error(f"❌ خطأ في إعادة تشغيل المراقبة: {str(e)}")
            return False
    
    def set_alert_thresholds(self, thresholds: Dict[str, float]):
        """تعيين عتبات التنبيه"""
        try:
            self.alert_thresholds.update(thresholds)
            logger.info(f"⚙️ تم تحديث عتبات التنبيه: {thresholds}")
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث عتبات التنبيه: {str(e)}")
    
    def get_alert_thresholds(self) -> Dict[str, float]:
        """الحصول على عتبات التنبيه"""
        try:
            return self.alert_thresholds.copy()
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على عتبات التنبيه: {str(e)}")
            return {}
    
    def generate_health_report(self) -> Dict[str, Any]:
        """توليد تقرير صحة النظام"""
        try:
            current_health = self.get_current_health_status()
            health_history = self.get_health_history(24)  # آخر 24 ساعة
            process_info = self.get_process_info(5)
            resources_usage = self.get_system_resources_usage()
            
            report = {
                'generated_at': datetime.now().isoformat(),
                'current_status': current_health,
                'resources_usage': resources_usage,
                'top_processes': process_info,
                'recent_history': health_history[-10:] if health_history else [],
                'system_metrics': self.system_metrics.copy(),
                'alert_thresholds': self.alert_thresholds.copy()
            }
            
            return report
            
        except Exception as e:
            logger.error(f"❌ خطأ في توليد تقرير الصحة: {str(e)}")
            return {}
    
    def check_mt5_connection_health(self, mt5_instance: Any) -> Dict[str, Any]:
        """التحقق من صحة اتصال MT5"""
        try:
            connection_status = {
                'connected': False,
                'login': MT5_LOGIN,
                'server': 'Unknown',
                'connection_time': None,
                'last_error': None
            }
            
            # التحقق من الاتصال
            if hasattr(mt5_instance, 'initialize') and mt5_instance.initialize():
                connection_status['connected'] = True
                
                # جلب معلومات الحساب
                account_info = mt5_instance.account_info()
                if account_info:
                    connection_status['server'] = getattr(account_info, 'server', 'Unknown')
                    connection_status['connection_time'] = datetime.now().isoformat()
            
            return connection_status
            
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من اتصال MT5: {str(e)}")
            return {
                'connected': False,
                'login': MT5_LOGIN,
                'server': 'Unknown',
                'last_error': str(e)
            }
    
    def check_telegram_connection_health(self) -> Dict[str, Any]:
        """التحقق من صحة اتصال تليجرام"""
        try:
            connection_status = {
                'connected': False,
                'bot_username': 'Unknown',
                'last_test_time': None,
                'last_error': None
            }
            
            # اختبار الاتصال
            if self.telegram_bot.test_connection():
                connection_status['connected'] = True
                connection_status['last_test_time'] = datetime.now().isoformat()
                
                # جلب معلومات البوت
                chat_info = self.telegram_bot.get_chat_info()
                if chat_info:
                    connection_status['bot_username'] = chat_info.get('username', 'Unknown')
            
            return connection_status
            
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من اتصال تليجرام: {str(e)}")
            return {
                'connected': False,
                'bot_username': 'Unknown',
                'last_error': str(e)
            }

# إنشاء نسخة عامة للاستخدام
health_monitor = SystemHealthMonitor()

def get_health_monitor() -> SystemHealthMonitor:
    """الحصول على نسخة من مراقب الصحة"""
    return health_monitor