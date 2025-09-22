# src/monitoring/performance_dashboard.py

import pandas as pd
import numpy as np
import json
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

from config.model_config import MODEL_SAVE_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

class PerformanceDashboard:
    """لوحة أداء التداول"""
    
    def __init__(self):
        self.dashboard_data = {
            'trading_performance': [],
            'model_performance': [],
            'risk_metrics': [],
            'system_health': []
        }
        self.performance_history = []
        self.metrics_cache = {}
        
        # إنشاء مجلد البيانات
        self.dashboard_dir = os.path.join(MODEL_SAVE_PATH, "dashboard")
        os.makedirs(self.dashboard_dir, exist_ok=True)
        
    def update_trading_performance(self, trade_data: Dict[str, Any]):
        """تحديث أداء التداول"""
        try:
            performance_record = {
                'timestamp': datetime.now().isoformat(),
                'trade_id': trade_data.get('ticket'),
                'symbol': trade_data.get('symbol'),
                'order_type': trade_data.get('order_type'),
                'volume': trade_data.get('volume'),
                'entry_price': trade_data.get('price'),
                'exit_price': trade_data.get('close_price'),
                'profit': trade_data.get('profit', 0),
                'sl': trade_data.get('sl'),
                'tp': trade_data.get('tp'),
                'duration': self._calculate_trade_duration(trade_data),
                'status': trade_data.get('status')
            }
            
            self.dashboard_data['trading_performance'].append(performance_record)
            
            # تحديث التاريخ
            self.performance_history.append({
                'type': 'trading_performance',
                'data': performance_record,
                'timestamp': datetime.now().isoformat()
            })
            
            logger.debug(f"📊 تم تحديث أداء الصفقة: {trade_data.get('ticket')}")
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث أداء التداول: {str(e)}")
    
    def _calculate_trade_duration(self, trade_data: Dict[str, Any]) -> Optional[float]:
        """حساب مدة الصفقة بالساعات"""
        try:
            open_time = trade_data.get('open_time')
            close_time = trade_data.get('close_time')
            
            if open_time and close_time:
                if isinstance(open_time, str):
                    open_time = datetime.fromisoformat(open_time.replace('Z', '+00:00'))
                if isinstance(close_time, str):
                    close_time = datetime.fromisoformat(close_time.replace('Z', '+00:00'))
                
                duration = close_time - open_time
                return duration.total_seconds() / 3600  # تحويل إلى ساعات
            return None
        except Exception as e:
            logger.error(f"❌ خطأ في حساب مدة الصفقة: {str(e)}")
            return None
    
    def update_model_performance(self, model_name: str, performance_metrics: Dict[str, Any]):
        """تحديث أداء النموذج"""
        try:
            model_record = {
                'timestamp': datetime.now().isoformat(),
                'model_name': model_name,
                'metrics': performance_metrics,
                'version': performance_metrics.get('version', 1)
            }
            
            self.dashboard_data['model_performance'].append(model_record)
            
            # تحديث التاريخ
            self.performance_history.append({
                'type': 'model_performance',
                'data': model_record,
                'timestamp': datetime.now().isoformat()
            })
            
            # تحديث الكاش
            self.metrics_cache[model_name] = performance_metrics
            
            logger.debug(f"🤖 تم تحديث أداء النموذج: {model_name}")
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث أداء النموذج: {str(e)}")
    
    def update_risk_metrics(self, risk_data: Dict[str, Any]):
        """تحديث مقاييس المخاطر"""
        try:
            risk_record = {
                'timestamp': datetime.now().isoformat(),
                'daily_loss': risk_data.get('daily_loss', 0),
                'daily_trades': risk_data.get('daily_trades', 0),
                'consecutive_losses': risk_data.get('consecutive_losses', 0),
                'open_positions': risk_data.get('open_positions', 0),
                'margin_level': risk_data.get('margin_level', 0),
                'account_balance': risk_data.get('account_balance', 0),
                'equity': risk_data.get('equity', 0)
            }
            
            self.dashboard_data['risk_metrics'].append(risk_record)
            
            # تحديث التاريخ
            self.performance_history.append({
                'type': 'risk_metrics',
                'data': risk_record,
                'timestamp': datetime.now().isoformat()
            })
            
            logger.debug("🛡️ تم تحديث مقاييس المخاطر")
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث مقاييس المخاطر: {str(e)}")
    
    def update_system_health(self, health_data: Dict[str, Any]):
        """تحديث حالة النظام"""
        try:
            health_record = {
                'timestamp': datetime.now().isoformat(),
                'cpu_usage': health_data.get('cpu_usage', 0),
                'memory_usage': health_data.get('memory_usage', 0),
                'disk_usage': health_data.get('disk_usage', 0),
                'mt5_connected': health_data.get('mt5_connected', False),
                'telegram_connected': health_data.get('telegram_connected', False),
                'open_positions': health_data.get('open_positions', 0),
                'uptime': health_data.get('uptime', 0)
            }
            
            self.dashboard_data['system_health'].append(health_record)
            
            # تحديث التاريخ
            self.performance_history.append({
                'type': 'system_health',
                'data': health_record,
                'timestamp': datetime.now().isoformat()
            })
            
            logger.debug("🏥 تم تحديث حالة النظام")
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحديث حالة النظام: {str(e)}")
    
    def get_trading_statistics(self, period_hours: int = 24) -> Dict[str, Any]:
        """الحصول على إحصائيات التداول"""
        try:
            # تصفية البيانات حسب الفترة
            cutoff_time = datetime.now() - timedelta(hours=period_hours)
            recent_trades = [
                trade for trade in self.dashboard_data['trading_performance']
                if datetime.fromisoformat(trade['timestamp'].replace('Z', '+00:00')) >= cutoff_time
            ]
            
            if not recent_trades:
                return {}
            
            # حساب الإحصائيات
            profits = [trade['profit'] for trade in recent_trades if trade['profit'] is not None]
            winning_trades = [p for p in profits if p > 0]
            losing_trades = [p for p in profits if p <= 0]
            
            total_trades = len(recent_trades)
            win_rate = (len(winning_trades) / total_trades * 100) if total_trades > 0 else 0
            total_profit = sum(profits)
            avg_profit = np.mean(profits) if profits else 0
            profit_factor = (sum(winning_trades) / abs(sum(losing_trades))) if losing_trades else float('inf')
            
            # حساب التوقيت
            durations = [trade['duration'] for trade in recent_trades if trade['duration'] is not None]
            avg_duration = np.mean(durations) if durations else 0
            
            statistics = {
                'period_hours': period_hours,
                'total_trades': total_trades,
                'winning_trades': len(winning_trades),
                'losing_trades': len(losing_trades),
                'win_rate': win_rate,
                'total_profit': total_profit,
                'average_profit': avg_profit,
                'profit_factor': profit_factor,
                'average_duration_hours': avg_duration,
                'max_profit': max(profits) if profits else 0,
                'max_loss': min(profits) if profits else 0,
                'standard_deviation': np.std(profits) if profits else 0
            }
            
            return statistics
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب إحصائيات التداول: {str(e)}")
            return {}
    
    def get_model_performance_summary(self) -> Dict[str, Any]:
        """الحصول على ملخص أداء النماذج"""
        try:
            model_summary = {}
            
            for model_record in self.dashboard_data['model_performance']:
                model_name = model_record['model_name']
                metrics = model_record['metrics']
                
                if model_name not in model_summary:
                    model_summary[model_name] = {
                        'latest_metrics': metrics,
                        'history': [],
                        'versions': []
                    }
                
                model_summary[model_name]['history'].append({
                    'timestamp': model_record['timestamp'],
                    'metrics': metrics
                })
                
                version = metrics.get('version', 1)
                if version not in model_summary[model_name]['versions']:
                    model_summary[model_name]['versions'].append(version)
            
            return model_summary
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على ملخص أداء النماذج: {str(e)}")
            return {}
    
    def get_risk_summary(self) -> Dict[str, Any]:
        """الحصول على ملخص المخاطر"""
        try:
            if not self.dashboard_data['risk_metrics']:
                return {}
            
            latest_risk = self.dashboard_data['risk_metrics'][-1]
            
            # حساب الاتجاهات
            recent_risks = self.dashboard_data['risk_metrics'][-10:] if len(self.dashboard_data['risk_metrics']) >= 10 else self.dashboard_data['risk_metrics']
            
            risk_summary = {
                'current': latest_risk,
                'trends': {
                    'daily_loss_trend': self._calculate_trend([r['daily_loss'] for r in recent_risks]),
                    'daily_trades_trend': self._calculate_trend([r['daily_trades'] for r in recent_risks]),
                    'margin_level_trend': self._calculate_trend([r['margin_level'] for r in recent_risks])
                },
                'limits': {
                    'daily_loss_limit': 0.05,  # 5% من الرصيد
                    'max_daily_trades': 100,
                    'max_open_positions': 10
                }
            }
            
            return risk_summary
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على ملخص المخاطر: {str(e)}")
            return {}
    
    def _calculate_trend(self, values: List[float]) -> str:
        """حساب الاتجاه من قائمة القيم"""
        try:
            if len(values) < 2:
                return 'stable'
            
            # حساب الانحدار الخطي البسيط
            x = np.arange(len(values))
            slope = np.polyfit(x, values, 1)[0]
            
            if slope > 0.1:
                return 'increasing'
            elif slope < -0.1:
                return 'decreasing'
            else:
                return 'stable'
                
        except Exception as e:
            logger.error(f"❌ خطأ في حساب الاتجاه: {str(e)}")
            return 'unknown'
    
    def get_system_health_summary(self) -> Dict[str, Any]:
        """الحصول على ملخص حالة النظام"""
        try:
            if not self.dashboard_data['system_health']:
                return {}
            
            latest_health = self.dashboard_data['system_health'][-1]
            
            # حساب المتوسطات
            recent_health = self.dashboard_data['system_health'][-10:] if len(self.dashboard_data['system_health']) >= 10 else self.dashboard_data['system_health']
            
            health_summary = {
                'current': latest_health,
                'averages': {
                    'cpu_usage': np.mean([h['cpu_usage'] for h in recent_health]),
                    'memory_usage': np.mean([h['memory_usage'] for h in recent_health]),
                    'disk_usage': np.mean([h['disk_usage'] for h in recent_health])
                },
                'status': self._determine_system_status(latest_health),
                'alerts': self._generate_health_alerts(latest_health)
            }
            
            return health_summary
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على ملخص حالة النظام: {str(e)}")
            return {}
    
    def _determine_system_status(self, health_data: Dict[str, Any]) -> str:
        """تحديد حالة النظام"""
        try:
            if not health_data['mt5_connected']:
                return 'CRITICAL'
            elif health_data['cpu_usage'] > 90 or health_data['memory_usage'] > 90:
                return 'WARNING'
            elif health_data['margin_level'] < 100:
                return 'WARNING'
            else:
                return 'HEALTHY'
        except Exception as e:
            logger.error(f"❌ خطأ في تحديد حالة النظام: {str(e)}")
            return 'UNKNOWN'
    
    def _generate_health_alerts(self, health_data: Dict[str, Any]) -> List[str]:
        """توليد تنبيهات الصحة"""
        try:
            alerts = []
            
            if not health_data['mt5_connected']:
                alerts.append('اتصال MT5 مقطوع')
            
            if health_data['cpu_usage'] > 90:
                alerts.append('استخدام CPU عالي')
            
            if health_data['memory_usage'] > 90:
                alerts.append('استخدام الذاكرة عالي')
            
            if health_data['margin_level'] < 100:
                alerts.append('مستوى الهامش منخفض')
            
            return alerts
        except Exception as e:
            logger.error(f"❌ خطأ في توليد تنبيهات الصحة: {str(e)}")
            return []
    
    def generate_performance_report(self, period_hours: int = 24) -> Dict[str, Any]:
        """توليد تقرير الأداء الشامل"""
        try:
            report = {
                'generated_at': datetime.now().isoformat(),
                'period_hours': period_hours,
                'trading_statistics': self.get_trading_statistics(period_hours),
                'model_performance': self.get_model_performance_summary(),
                'risk_summary': self.get_risk_summary(),
                'system_health': self.get_system_health_summary(),
                'summary': self._generate_executive_summary(period_hours)
            }
            
            return report
            
        except Exception as e:
            logger.error(f"❌ خطأ في توليد تقرير الأداء: {str(e)}")
            return {}
    
    def _generate_executive_summary(self, period_hours: int) -> Dict[str, Any]:
        """توليد ملخص تنفيذي"""
        try:
            trading_stats = self.get_trading_statistics(period_hours)
            risk_summary = self.get_risk_summary()
            health_summary = self.get_system_health_summary()
            
            summary = {
                'overall_performance': 'GOOD' if trading_stats.get('win_rate', 0) > 50 else 'POOR',
                'risk_level': 'LOW' if risk_summary.get('current', {}).get('daily_loss', 0) < 100 else 'HIGH',
                'system_status': health_summary.get('status', 'UNKNOWN'),
                'key_metrics': {
                    'win_rate': trading_stats.get('win_rate', 0),
                    'total_profit': trading_stats.get('total_profit', 0),
                    'daily_trades': risk_summary.get('current', {}).get('daily_trades', 0),
                    'margin_level': risk_summary.get('current', {}).get('margin_level', 0)
                }
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"❌ خطأ في توليد الملخص التنفيذي: {str(e)}")
            return {}
    
    def save_dashboard_data(self) -> bool:
        """حفظ بيانات لوحة الأداء"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(self.dashboard_dir, f"dashboard_data_{timestamp}.json")
            
            # تحويل التواريخ إلى نصوص قابلة لل序列化
            serializable_data = self._make_serializable(self.dashboard_data)
            
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(serializable_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"💾 تم حفظ بيانات لوحة الأداء في: {filename}")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ بيانات لوحة الأداء: {str(e)}")
            return False
    
    def _make_serializable(self, data: Any) -> Any:
        """جعل البيانات قابلة لل序列化"""
        try:
            if isinstance(data, dict):
                return {key: self._make_serializable(value) for key, value in data.items()}
            elif isinstance(data, list):
                return [self._make_serializable(item) for item in data]
            elif isinstance(data, datetime):
                return data.isoformat()
            elif isinstance(data, np.ndarray):
                return data.tolist()
            elif isinstance(data, np.integer):
                return int(data)
            elif isinstance(data, np.floating):
                return float(data)
            else:
                return data
        except Exception as e:
            logger.error(f"❌ خطأ في جعل البيانات قابلة لل序列化: {str(e)}")
            return data
    
    def load_dashboard_data(self, filename: Optional[str] = None) -> bool:
        """تحميل بيانات لوحة الأداء"""
        try:
            if filename is None:
                # البحث عن أحدث ملف
                files = [f for f in os.listdir(self.dashboard_dir) if f.startswith('dashboard_data_') and f.endswith('.json')]
                if not files:
                    logger.info("📁 لا توجد ملفات بيانات لوحة أداء سابقة")
                    return True
                
                files.sort(reverse=True)
                filename = os.path.join(self.dashboard_dir, files[0])
            
            with open(filename, 'r', encoding='utf-8') as f:
                loaded_data = json.load(f)
            
            self.dashboard_data = loaded_data
            logger.info(f"✅ تم تحميل بيانات لوحة الأداء من: {filename}")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل بيانات لوحة الأداء: {str(e)}")
            return False
    
    def get_performance_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """الحصول على تاريخ الأداء"""
        try:
            return self.performance_history[-limit:] if self.performance_history else []
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على تاريخ الأداء: {str(e)}")
            return []
    
    def clear_old_data(self, days_old: int = 30) -> bool:
        """حذف البيانات القديمة"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days_old)
            cleared_count = 0
            
            for key in self.dashboard_data:
                original_length = len(self.dashboard_data[key])
                self.dashboard_data[key] = [
                    record for record in self.dashboard_data[key]
                    if datetime.fromisoformat(record['timestamp'].replace('Z', '+00:00')) >= cutoff_date
                ]
                cleared_count += original_length - len(self.dashboard_data[key])
            
            logger.info(f"🧹 تم حذف {cleared_count} سجل قديم من لوحة الأداء")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في حذف البيانات القديمة: {str(e)}")
            return False

# إنشاء نسخة عامة للاستخدام
performance_dashboard = PerformanceDashboard()

def get_performance_dashboard() -> PerformanceDashboard:
    """الحصول على نسخة من لوحة الأداء"""
    return performance_dashboard