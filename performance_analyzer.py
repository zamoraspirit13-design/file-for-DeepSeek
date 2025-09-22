# src/backtesting/performance_analyzer.py
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from config.model_config import DEVICE
from src.utils.logger import get_logger

logger = get_logger(__name__)

class PerformanceAnalyzer:
    """محلل أداء متقدم للصفقات والاختبارات الخلفية"""
    
    def __init__(self):
        self.metrics = {}
        self.equity_curve = []
        self.drawdown_curve = []
        
    def analyze_backtest_results(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        تحليل نتائج الاختبار الخلفي (لضمان التوافق مع main.py)
        تُعيد توجيه المكالمة إلى generate_performance_report
        """
        logger.debug("🔁 تم استدعاء analyze_backtest_results، إعادة توجيه إلى generate_performance_report")
        return self.generate_performance_report(trades)
        
    def calculate_basic_metrics(self, trades: List[Dict[str, Any]]) -> Dict[str, float]:
        """حساب المقاييس الأساسية للأداء"""
        try:
            if len(trades) == 0:
                return {}
            
            profits = [trade['profit'] for trade in trades]
            winning_trades = [t for t in trades if t['profit'] > 0]
            losing_trades = [t for t in trades if t['profit'] <= 0]
            
            # مقاييس أساسية
            total_trades = len(trades)
            winning_trades_count = len(winning_trades)
            losing_trades_count = len(losing_trades)
            
            win_rate = (winning_trades_count / total_trades) * 100 if total_trades > 0 else 0
            total_profit = sum(profits)
            avg_profit = np.mean(profits) if profits else 0
            avg_win = np.mean([t['profit'] for t in winning_trades]) if winning_trades else 0
            avg_loss = np.mean([t['profit'] for t in losing_trades]) if losing_trades else 0
            
            # مقاييس متقدمة
            profit_factor = abs(sum([t['profit'] for t in winning_trades]) / sum([abs(t['profit']) for t in losing_trades])) if losing_trades else float('inf')
            profit_std = np.std(profits) if profits else 0
            sharpe_ratio = (avg_profit / profit_std) * np.sqrt(252) if profit_std > 0 else 0
            
            # أقصى ربح وأقصى خسارة
            max_profit = max(profits) if profits else 0
            max_loss = min(profits) if profits else 0
            
            # معدل العائد
            return_on_investment = (total_profit / 10000) * 100 if total_profit != 0 else 0  # افتراض رأس مال 10000 دولار
            
            # عامل التعافي
            recovery_factor = total_profit / abs(max_loss) if max_loss < 0 else float('inf')
            
            # معدل الخسارة المطلقة
            ulcer_index = self._calculate_ulcer_index(profits)
            
            metrics = {
                'total_trades': total_trades,
                'winning_trades': winning_trades_count,
                'losing_trades': losing_trades_count,
                'win_rate': win_rate,
                'total_profit': total_profit,
                'average_profit': avg_profit,
                'average_win': avg_win,
                'average_loss': avg_loss,
                'profit_factor': profit_factor,
                'sharpe_ratio': sharpe_ratio,
                'max_profit': max_profit,
                'max_loss': max_loss,
                'return_on_investment': return_on_investment,
                'recovery_factor': recovery_factor,
                'ulcer_index': ulcer_index,
                'profit_std': profit_std
            }
            
            self.metrics = metrics
            return metrics
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب المقاييس الأساسية: {str(e)}")
            return {}
    
    def _calculate_ulcer_index(self, profits: List[float]) -> float:
        """حساب مؤشر التقرح (Ulcer Index)"""
        try:
            if len(profits) == 0:
                return 0
            
            # حساب منحنى الأسهم
            equity_curve = np.cumsum(profits)
            running_max = np.maximum.accumulate(equity_curve)
            
            # حساب الانخفاض النسبي
            drawdown = ((equity_curve - running_max) / (running_max + 1e-10)) * 100
            
            # حساب مؤشر التقرح
            ulcer_index = np.sqrt(np.mean(drawdown ** 2))
            return ulcer_index
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب مؤشر التقرح: {str(e)}")
            return 0
    
    def calculate_advanced_metrics(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """حساب مقاييس متقدمة للأداء"""
        try:
            if len(trades) == 0:
                return {}
            
            # ترتيب الصفقات حسب الوقت
            sorted_trades = sorted(trades, key=lambda x: x['entry_time'])
            
            # حساب منحنى الأسهم
            equity_curve = self._calculate_equity_curve(sorted_trades)
            
            # حساب الانخفاض الأقصى
            max_drawdown, max_drawdown_duration = self._calculate_max_drawdown(equity_curve)
            
            # حساب معدل الانعكاس
            def calculate_consecutive_wins_losses(trade_results):
                max_consecutive_wins = 0
                max_consecutive_losses = 0
                current_wins = 0
                current_losses = 0
                
                for is_win in trade_results:
                    if is_win:
                        current_wins += 1
                        current_losses = 0
                        max_consecutive_wins = max(max_consecutive_wins, current_wins)
                    else:
                        current_losses += 1
                        current_wins = 0
                        max_consecutive_losses = max(max_consecutive_losses, current_losses)
                
                return max_consecutive_wins, max_consecutive_losses
            
            trade_results = [t['profit'] > 0 for t in sorted_trades]
            max_consecutive_wins, max_consecutive_losses = calculate_consecutive_wins_losses(trade_results)
            
            # حساب توزيع الأرباح
            profits = [t['profit'] for t in sorted_trades]
            profit_distribution = {
                'mean': np.mean(profits),
                'median': np.median(profits),
                'std': np.std(profits),
                'skewness': stats.skew(profits) if len(profits) > 1 else 0,
                'kurtosis': stats.kurtosis(profits) if len(profits) > 1 else 0
            }
            
            # حساب أسباب الإغلاق
            close_reasons = {}
            for trade in sorted_trades:
                reason = trade.get('close_reason', 'UNKNOWN')
                close_reasons[reason] = close_reasons.get(reason, 0) + 1
            
            # حساب أداء حسب الوقت
            hourly_performance = self._calculate_hourly_performance(sorted_trades)
            
            advanced_metrics = {
                'equity_curve': equity_curve,
                'max_drawdown': max_drawdown,
                'max_drawdown_duration': max_drawdown_duration,
                'max_consecutive_wins': max_consecutive_wins,
                'max_consecutive_losses': max_consecutive_losses,
                'profit_distribution': profit_distribution,
                'close_reasons': close_reasons,
                'hourly_performance': hourly_performance
            }
            
            return advanced_metrics
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب المقاييس المتقدمة: {str(e)}")
            return {}
    
    def _calculate_equity_curve(self, trades: List[Dict[str, Any]]) -> List[float]:
        """حساب منحنى الأسهم"""
        try:
            equity_curve = []
            current_equity = 0
            
            for trade in trades:
                current_equity += trade['profit']
                equity_curve.append(current_equity)
            
            self.equity_curve = equity_curve
            return equity_curve
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب منحنى الأسهم: {str(e)}")
            return []
    
    def _calculate_max_drawdown(self, equity_curve: List[float]) -> Tuple[float, int]:
        """حساب الانخفاض الأقصى"""
        try:
            if len(equity_curve) == 0:
                return 0, 0
            
            peak = equity_curve[0]
            max_drawdown = 0
            max_duration = 0
            current_duration = 0
            
            for equity in equity_curve:
                if equity > peak:
                    peak = equity
                    current_duration = 0
                else:
                    current_duration += 1
                    drawdown = (peak - equity) / (peak + 1e-10) * 100
                    if drawdown > max_drawdown:
                        max_drawdown = drawdown
                        max_duration = current_duration
            
            return max_drawdown, max_duration
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب الانخفاض الأقصى: {str(e)}")
            return 0, 0
    
    def _calculate_hourly_performance(self, trades: List[Dict[str, Any]]) -> Dict[int, Dict[str, float]]:
        """حساب الأداء حسب الساعة"""
        try:
            hourly_stats = {}
            
            for trade in trades:
                # التأكد من أن 'entry_time' هو datetime
                entry_time = trade.get('entry_time')
                if not isinstance(entry_time, datetime):
                    logger.warning(f"⚠️ 'entry_time' ليس datetime: {entry_time}")
                    continue # تجاهل الصفقات ذات التوقيت غير الصحيح
                
                hour = entry_time.hour
                profit = trade['profit']
                
                if hour not in hourly_stats:
                    hourly_stats[hour] = {
                        'profits': [],
                        'total_trades': 0,
                        'winning_trades': 0
                    }
                
                hourly_stats[hour]['profits'].append(profit)
                hourly_stats[hour]['total_trades'] += 1
                if profit > 0:
                    hourly_stats[hour]['winning_trades'] += 1
            
            # حساب الإحصائيات لكل ساعة
            for hour in hourly_stats:
                profits = hourly_stats[hour]['profits']
                hourly_stats[hour]['total_profit'] = sum(profits)
                hourly_stats[hour]['avg_profit'] = np.mean(profits) if profits else 0
                hourly_stats[hour]['win_rate'] = (hourly_stats[hour]['winning_trades'] / hourly_stats[hour]['total_trades']) * 100 if hourly_stats[hour]['total_trades'] > 0 else 0
                hourly_stats[hour]['std_dev'] = np.std(profits) if len(profits) > 1 else 0
            
            return hourly_stats
            
        except Exception as e:
            logger.error(f"❌ خطأ في حساب الأداء حسب الساعة: {str(e)}")
            return {}
    
    def generate_performance_report(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """توليد تقرير أداء شامل"""
        try:
            logger.info("📋 جاري إنشاء تقرير الأداء...")
            
            # حساب المقاييس الأساسية
            basic_metrics = self.calculate_basic_metrics(trades)
            
            # حساب المقاييس المتقدمة
            advanced_metrics = self.calculate_advanced_metrics(trades)
            
            # تحليل الأنماط
            pattern_analysis = self.analyze_winning_patterns(trades)
            
            # استخراج قواعد التداول بدون عتبات
            trading_rules = self.extract_trading_rules_no_threshold(trades)
            
            # حساب TP/SL الديناميكي
            dynamic_sl_tp = self.calculate_dynamic_sl_tp(trades)
            
            # دمج جميع المقاييس
            performance_report = {
                'timestamp': datetime.now().isoformat(),
                'basic_metrics': basic_metrics,
                'advanced_metrics': advanced_metrics,
                'pattern_analysis': pattern_analysis,
                'trading_rules': trading_rules,
                'dynamic_sl_tp': dynamic_sl_tp,
                'total_analysis_time': len(trades)
            }
            
            logger.info("✅ تم إنشاء تقرير الأداء بنجاح")
            return performance_report
            
        except Exception as e:
            logger.error(f"❌ خطأ في إنشاء تقرير الأداء: {str(e)}")
            return {}
    
    def plot_performance_charts(self, trades: List[Dict[str, Any]], save_path: Optional[str] = None) -> bool:
        """رسم مخططات الأداء"""
        try:
            if len(trades) == 0:
                return False
            
            # ترتيب الصفقات حسب الوقت
            sorted_trades = sorted(trades, key=lambda x: x['entry_time'])
            
            # حساب منحنى الأسهم
            equity_curve = self._calculate_equity_curve(sorted_trades)
            
            # إنشاء الرسوم البيانية
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('📈 تحليل أداء الاختبار الخلفي', fontsize=16, fontweight='bold')
            
            # 1. منحنى الأسهم
            axes[0, 0].plot(equity_curve, color='blue', linewidth=1.5)
            axes[0, 0].set_title('منحنى الأسهم', fontweight='bold')
            axes[0, 0].set_xlabel('رقم الصفقة')
            axes[0, 0].set_ylabel('الربح التراكمي ($)')
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. توزيع الأرباح
            profits = [t['profit'] for t in sorted_trades]
            axes[0, 1].hist(profits, bins=50, alpha=0.7, color='green', edgecolor='black')
            axes[0, 1].set_title('توزيع الأرباح', fontweight='bold')
            axes[0, 1].set_xlabel('الربح ($)') 
            axes[0, 1].set_ylabel('عدد الصفقات')
            axes[0, 1].grid(True, alpha=0.3)
            
            # 3. معدل الربح حسب الوقت
            win_rates = []
            trade_numbers = []
            for i in range(10, len(sorted_trades), 10):
                recent_trades = sorted_trades[max(0, i-100):i]
                win_rate = len([t for t in recent_trades if t['profit'] > 0]) / len(recent_trades) * 100
                win_rates.append(win_rate)
                trade_numbers.append(i)
            
            axes[1, 0].plot(trade_numbers, win_rates, color='orange', linewidth=2)
            axes[1, 0].set_title('معدل الربح المتحرك (100 صفقة)', fontweight='bold')
            axes[1, 0].set_xlabel('رقم الصفقة')
            axes[1, 0].set_ylabel('معدل الربح (%)')
            axes[1, 0].grid(True, alpha=0.3)
            
            # 4. أسباب الإغلاق
            close_reasons = {}
            for trade in sorted_trades:
                reason = trade.get('close_reason', 'UNKNOWN')
                close_reasons[reason] = close_reasons.get(reason, 0) + 1
            
            reasons = list(close_reasons.keys())
            counts = list(close_reasons.values())
            axes[1, 1].pie(counts, labels=reasons, autopct='%1.1f%%', startangle=90)
            axes[1, 1].set_title('توزيع أسباب إغلاق الصفقات', fontweight='bold')
            
            plt.tight_layout()
            
            # حفظ الرسم البياني إذا تم تحديد مسار
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"📊 تم حفظ الرسم البياني في: {save_path}")
            
            plt.show()
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في رسم مخططات الأداء: {str(e)}")
            return False

    def analyze_winning_patterns(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """تحليل الأنماط في الصفقات الرابحة مع تصفية المؤشرات غير المفيدة"""
        try:
            if len(trades) == 0:
                return {}

            # فصل الصفقات حسب النوع
            buy_trades = [t for t in trades if t.get('type') == 'BUY']
            sell_trades = [t for t in trades if t.get('type') == 'SELL']
            
            # تحليل منفصل لكل نوع
            buy_patterns = self._analyze_trade_patterns(buy_trades, 'BUY')
            sell_patterns = self._analyze_trade_patterns(sell_trades, 'SELL')
            
            return {
                'buy_patterns': buy_patterns,
                'sell_patterns': sell_patterns,
                'total_buy_trades': len(buy_trades),
                'total_sell_trades': len(sell_trades)
            }
            
        except Exception as e:
            logger.error(f"❌ Error analyzing winning patterns: {str(e)}")
            return {}

    def _analyze_trade_patterns(self, trades: List[Dict[str, Any]], trade_type: str) -> Dict[str, Any]:
        """تحليل أنماط صفقات محددة"""
        try:
            if len(trades) == 0:
                return {}

            # فصل الصفقات الرابحة والخاسرة
            winning_trades = [t for t in trades if t.get('profit', 0) > 0]
            losing_trades = [t for t in trades if t.get('profit', 0) <= 0]
            
            logger.info(f"📊 {trade_type} - Total: {len(trades)}, Winning: {len(winning_trades)}, Losing: {len(losing_trades)}")

            # تحليل المؤشرات في الصفقات الرابحة
            winning_indicators = self._extract_indicator_patterns(winning_trades)
            losing_indicators = self._extract_indicator_patterns(losing_trades)
            
            # مقارنة الأنماط
            pattern_differences = self._compare_patterns_no_threshold(winning_indicators, losing_indicators)
            
            return {
                'total_trades': len(trades),
                'winning_trades': len(winning_trades),
                'losing_trades': len(losing_trades),
                'win_rate': len(winning_trades) / len(trades) * 100 if trades else 0,
                'average_profit': float(np.mean([t.get('profit', 0) for t in trades])) if trades else 0,
                'winning_indicators': winning_indicators,
                'losing_indicators': losing_indicators,
                'pattern_differences': pattern_differences
            }
            
        except Exception as e:
            logger.error(f"❌ Error analyzing {trade_type} patterns: {str(e)}")
            return {}

    def _extract_indicator_patterns(self, trades: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        """استخراج أنماط المؤشرات من الصفقات مع تصفية المؤشرات عديمة الفائدة"""
        try:
            if len(trades) == 0:
                return {}

            indicator_stats = {}
            
            for trade in trades:
                # الاعتماد فقط على 'indicators_at_entry'
                indicators = trade.get('indicators_at_entry', {})
                
                if not indicators:
                    continue
                    
                for indicator, value in indicators.items():
                    try:
                        numeric_value = float(value)
                        
                        # استبعاد أي مؤشر يحتوي على 'spread' أو 'volume' في اسمه، بغض النظر عن الحالة
                        exclude_keywords = ['spread', 'volume', 'tick', 'time', 'open', 'high', 'low', 'close']
                        if any(keyword in indicator.lower() for keyword in exclude_keywords):
                            logger.debug(f"🗑️ تم استبعاد المؤشر '{indicator}' في _extract_indicator_patterns")
                            continue
                        
                        if indicator not in indicator_stats:
                            indicator_stats[indicator] = {'values': [], 'count': 0}
                        
                        indicator_stats[indicator]['values'].append(numeric_value)
                        indicator_stats[indicator]['count'] += 1
                        
                    except (ValueError, TypeError):
                        continue  # تجاهل المؤشرات غير الرقمية

            final_stats = {}
            for indicator, data in indicator_stats.items():
                if data['values']:
                    values = data['values']
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values))
                    min_val = float(np.min(values))
                    max_val = float(np.max(values))
                    
                    # استبعاد المؤشرات ذات التغير الضئيل جداً
                    if std_val < 1e-10: # قيمة صغيرة جداً ولكن ليست صفر
                        logger.debug(f"🗑️ تم استبعاد المؤشر '{indicator}' بسبب تغير ضئيل (std={std_val}).")
                        continue

                    final_stats[indicator] = {
                        'mean': mean_val,
                        'median': float(np.median(values)),
                        'std': std_val,
                        'min': min_val,
                        'max': max_val,
                        'count': data['count']
                    }

            return final_stats
            
        except Exception as e:
            logger.error(f"❌ Error extracting indicator patterns: {str(e)}")
            return {}

    def _compare_patterns_no_threshold(self, winning_patterns: Dict[str, Dict[str, float]], 
                                      losing_patterns: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """مقارنة أنماط الصفقات الرابحة مقابل الخاسرة بدون عتبة"""
        try:
            differences = {}
            
            # مقارنة كل مؤشر
            all_indicators = set(winning_patterns.keys()) | set(losing_patterns.keys())
            
            for indicator in all_indicators:
                winning_stats = winning_patterns.get(indicator, {})
                losing_stats = losing_patterns.get(indicator, {})
                
                if winning_stats and losing_stats:
                    # حساب الفرق في المتوسطات
                    winning_mean = winning_stats.get('mean', 0)
                    losing_mean = losing_stats.get('mean', 0)
                    
                    # حساب الانحراف المعياري المشترك
                    winning_std = winning_stats.get('std', 1)
                    losing_std = losing_stats.get('std', 1)
                    pooled_std = np.sqrt((winning_std**2 + losing_std**2) / 2)
                    
                    # حساب حجم التأثير (Effect Size)
                    effect_size = abs(winning_mean - losing_mean) / (pooled_std + 1e-10)
                    
                    abs_diff = abs(winning_mean - losing_mean)
                    
                    differences[indicator] = {
                        'mean_difference': winning_mean - losing_mean,
                        'winning_mean': winning_mean,
                        'losing_mean': losing_mean,
                        'absolute_difference': abs_diff,
                        'effect_size': effect_size,
                        'winning_std': winning_std,
                        'losing_std': losing_std
                    }
            
            # ترتيب المؤشرات حسب الفرق المطلق
            sorted_differences = dict(sorted(differences.items(), 
                                           key=lambda x: x[1].get('absolute_difference', 0), 
                                           reverse=True))
            
            return sorted_differences
            
        except Exception as e:
            logger.error(f"❌ Error comparing patterns: {str(e)}")
            return {}

    def extract_trading_rules_no_threshold(self, trades: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        استخراج قواعد التداول من الصفقات الرابحة فقط، بدون عتبات.
        يعتمد فقط على المتوسط والانحراف المعياري للمؤشرات.
        """
        try:
            if len(trades) == 0:
                logger.warning("⚠️ لا توجد صفقات لإنشاء القواعد")
                return {"buy_rules": [], "sell_rules": []}

            # فصل الصفقات حسب النوع والربح
            buy_winning = [t for t in trades if t.get('type') == 'BUY' and t.get('profit', 0) > 0]
            sell_winning = [t for t in trades if t.get('type') == 'SELL' and t.get('profit', 0) > 0]
            
            logger.info(f"📊 صفقات شراء رابحة: {len(buy_winning)}, صفقات بيع رابحة: {len(sell_winning)}")
            
            # استخراج القواعد من الصفقات الرابحة فقط
            buy_rules = self._generate_rules_from_trades_no_threshold(buy_winning, 'BUY')
            sell_rules = self._generate_rules_from_trades_no_threshold(sell_winning, 'SELL')
            
            logger.info(f"🎯 تم استخراج {len(buy_rules)} قاعدة شراء و {len(sell_rules)} قاعدة بيع (بدون عتبات)")
            
            return {
                "buy_rules": buy_rules,
                "sell_rules": sell_rules
            }
            
        except Exception as e:
            logger.error(f"❌ Error extracting trading rules: {str(e)}")
            return {"buy_rules": [], "sell_rules": []}

    def _generate_rules_from_trades_no_threshold(self, trades: List[Dict[str, Any]], trade_type: str) -> List[Dict[str, Any]]:
        """
        توليد قواعد من الصفقات الرابحة فقط، بدون عتبات.
        يعتمد فقط على المتوسط والانحراف المعياري للمؤشرات.
        """
        try:
            if len(trades) == 0:
                logger.warning(f"⚠️ لا توجد صفقات {trade_type} رابحة لإنشاء القواعد")
                return []

            # جمع جميع المؤشرات من الصفقات الرابحة
            indicator_values = {}
            
            # تسجيل عدد الصفقات التي تحتوي على مؤشرات
            trades_with_indicators = 0
            
            for trade in trades:
                indicators = trade.get('indicators_at_entry', {})
                if indicators:
                    trades_with_indicators += 1
                    for indicator, value in indicators.items():
                        try:
                            numeric_value = float(value)
                            # استبعاد المؤشرات غير المفيدة بشكل أقل صرامة
                            exclude_keywords = ['spread', 'volume', 'tick', 'time']
                            if any(keyword in indicator.lower() for keyword in exclude_keywords):
                                continue
                            
                            if indicator not in indicator_values:
                                indicator_values[indicator] = []
                            indicator_values[indicator].append(numeric_value)
                        except (ValueError, TypeError):
                            continue

            logger.info(f"📊 {trade_type} - الصفقات ذات المؤشرات: {trades_with_indicators} من أصل {len(trades)}")
            logger.info(f"📊 المؤشرات المكتشفة: {list(indicator_values.keys())}")

            # إنشاء القواعد لكل مؤشر
            rules = []
            
            for indicator, values in indicator_values.items():
                if len(values) < 2:  # تقليل الحد الأدنى للعينة
                    logger.debug(f"🗑️ تجاهل المؤشر {indicator} بسبب قلة العينات: {len(values)}")
                    continue
                    
                mean_val = np.mean(values)
                std_val = np.std(values)
                
                # تحديد المشغل بناءً على نوع الصفقة والمتوسط
                if trade_type == 'BUY':
                    # للشراء، نفضل القيم المنخفضة نسبياً
                    operator = "<"
                    # نستخدم المتوسط + انحراف قليلاً كحد أدنى للقواعد
                    threshold_value = mean_val + (0.1 * std_val)  # تقليل الانحراف
                else:  # SELL
                    # للبيع، نفضل القيم العالية نسبياً
                    operator = ">"
                    # نستخدم المتوسط - انحراف قليلاً كحد أدنى للقواعد
                    threshold_value = mean_val - (0.1 * std_val)  # تقليل الانحراف
                
                rule = {
                    "indicator": indicator,
                    "operator": operator,
                    "value": float(threshold_value),
                    "sample_size": len(values),
                    "mean_value": float(mean_val),
                    "std_value": float(std_val)
                }
                rules.append(rule)
                logger.debug(f"✅ إنشاء قاعدة {trade_type}: {indicator} {operator} {threshold_value:.6f}")
            
            # ترتيب القواعد حسب عدد القيم (الأكثر استخداماً أولاً)
            rules.sort(key=lambda x: x['sample_size'], reverse=True)
            
            # أخذ أفضل 25 مؤشر (زيادة العدد)
            final_rules = rules[:25]
            logger.info(f"📊 تم إنشاء {len(final_rules)} قاعدة {trade_type} نهائية")
            
            return final_rules
            
        except Exception as e:
            logger.error(f"❌ Error generating rules for {trade_type} (no threshold): {str(e)}")
            return []

    def calculate_dynamic_sl_tp(self, trades: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        حساب TP/SL الديناميكي بناءً على ATR أو مؤشرات أخرى
        """
        try:
            if len(trades) == 0:
                return {"sl_atr_multiplier": 1.5, "tp_atr_multiplier": 2.0}

            atr_values = []
            profit_factors = []
            
            for trade in trades:
                # جمع قيم ATR من الصفقات
                indicators = trade.get('indicators_at_entry', {})
                if 'atr' in indicators:
                    try:
                        atr_values.append(float(indicators['atr']))
                    except (ValueError, TypeError):
                        pass
                elif 'atr_14' in indicators:  # محاولة البحث عن أسماء بديلة
                    try:
                        atr_values.append(float(indicators['atr_14']))
                    except (ValueError, TypeError):
                        pass
                
                # جمع عوامل الربح
                profit = trade.get('profit', 0)
                if profit != 0:
                    profit_factors.append(abs(profit))
            
            # حساب المضاعفات الديناميكية
            if atr_values:
                avg_atr = np.mean(atr_values)
                std_atr = np.std(atr_values)
                
                # TP = 2 × ATR ± تعديل حسب الأداء
                tp_multiplier = 2.0
                sl_multiplier = 1.5
                
                # تعديل حسب الأداء العام
                if profit_factors:
                    avg_profit = np.mean(profit_factors)
                    if avg_profit > 0:
                        # إذا كانت الأرباح جيدة، نزيد TP قليلاً
                        tp_multiplier = min(3.0, tp_multiplier + (avg_profit / 100))
                
                logger.info(f"📊 ATR متوسط: {avg_atr:.6f}, TP Multiplier: {tp_multiplier:.2f}, SL Multiplier: {sl_multiplier:.2f}")
                
                return {
                    "sl_atr_multiplier": float(sl_multiplier),
                    "tp_atr_multiplier": float(tp_multiplier)
                }
            else:
                # قيم افتراضية إذا لم يكن هناك ATR
                logger.warning("⚠️ لم يتم العثور على ATR، استخدام قيم افتراضية")
                return {"sl_atr_multiplier": 1.5, "tp_atr_multiplier": 2.0}
                
        except Exception as e:
            logger.error(f"❌ Error calculating dynamic SL/TP: {str(e)}")
            return {"sl_atr_multiplier": 1.5, "tp_atr_multiplier": 2.0}

# إنشاء نسخة عامة للاستخدام
analyzer = PerformanceAnalyzer()

def get_performance_analyzer() -> PerformanceAnalyzer:
    """الحصول على نسخة من محلل الأداء"""
    return analyzer