# src/monitoring/telegram_bot.py
# -*- coding: utf-8 -*-
"""
بوت تليجرام للإشعارات والمراقبة
Telegram Bot for Notifications and Monitoring
"""

import requests
import logging
import time
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
import threading
from queue import Queue, Empty
import urllib.parse

from config.telegram_config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, TELEGRAM_MESSAGE_DELAY, TELEGRAM_RETRY_ATTEMPTS, TELEGRAM_RETRY_DELAY
from src.utils.logger import get_logger

logger = get_logger(__name__)

# تعريف الإيموجيز
EMOJIS = {
    'start': '🚀',
    'stop': '⏹️',
    'trade': '📊',
    'buy': '📈',
    'sell': '📉',
    'hold': '⏸️',
    'win': '✅',
    'loss': '❌',
    'info': 'ℹ️',
    'warning': '⚠️',
    'error': '💥',
    'success': '🎉',
    'clock': '🕒',
    'money': '💰',
    'settings': '⚙️',
    'backtest': '🔬',
    'train': '🤖',
    'update': '🔄',
    'model': '🧠',
    'data': '📥',
    'report': '📋',
    'performance': '📈',
    'risk': '🛡️',
    'connection': '🔌',
    'health': '❤️',
    'log': '📝'
}

class TelegramBot:
    """بوت تليجرام للإشعارات والمراقبة"""

    def __init__(self):
        self.token = TELEGRAM_TOKEN
        self.chat_id = TELEGRAM_CHAT_ID
        # ✅ **التحديث: إصلاح عنوان URL**
        self.base_url = f"https://api.telegram.org/bot{self.token}"
        self.message_queue = Queue()
        self.is_running = False
        self.worker_thread = None

        # Validate configuration
        self._validate_config()

    def _validate_config(self):
        """Validate Telegram settings"""
        if not self.token or self.token == "YOUR_TELEGRAM_BOT_TOKEN":
            logger.error("❌ Invalid Telegram bot token")
            return False

        if not self.chat_id:
            logger.error("❌ Invalid chat ID")
            return False

        logger.info("✅ Telegram settings validated")
        return True

    def send_message(self, message: str, parse_mode: str = "Markdown", disable_web_page_preview: bool = True) -> bool:
        """Send message to Telegram"""
        try:
            # Prepare data
            payload = {
                'chat_id': self.chat_id,
                'text': message,
                'parse_mode': parse_mode,
                'disable_web_page_preview': disable_web_page_preview
            }

            # Send request
            url = f"{self.base_url}/sendMessage"
            response = requests.post(url, json=payload, timeout=10)

            # Check response
            if response.status_code == 200:
                result = response.json()
                if result.get('ok'):
                    logger.debug(f"📨 Telegram message sent successfully")
                    return True
                else:
                    error_code = result.get('error_code')
                    description = result.get('description')
                    logger.error(f"❌ Failed to send message: {error_code} - {description}")
                    
                    # إعادة المحاولة بدون تحليل الكيانات إذا كان الخطأ متعلقًا بذلك
                    if error_code == 400 and 'parse entities' in description.lower():
                        logger.warning("⚠️ Retrying message without entity parsing...")
                        payload['parse_mode'] = None
                        response_retry = requests.post(url, json=payload, timeout=10)
                        if response_retry.status_code == 200:
                            result_retry = response_retry.json()
                            if result_retry.get('ok'):
                                logger.info("✅ Message sent successfully after disabling entity parsing")
                                return True
                            else:
                                logger.error(f"❌ Failed to send message even after retry: {result_retry.get('description')}")
                        else:
                            logger.error(f"❌ Retry failed with status code: {response_retry.status_code}")
                    
                    return False
            else:
                logger.error(f"❌ Message sending error: {response.status_code} - {response.text}")
                return False

        except requests.exceptions.RequestException as e:
            logger.error(f"❌ Telegram connection error: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"❌ Unexpected error sending message: {str(e)}", exc_info=True)
            return False

    def send_message_with_retry(self, message: str, max_retries: int = TELEGRAM_RETRY_ATTEMPTS) -> bool:
        """Send message with retry mechanism"""
        for attempt in range(max_retries):
            try:
                if self.send_message(message):
                    return True

                # Wait before retrying
                if attempt < max_retries - 1:
                    time.sleep(TELEGRAM_RETRY_DELAY * (attempt + 1))

            except Exception as e:
                logger.error(f"❌ Attempt {attempt + 1} failed: {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(TELEGRAM_RETRY_DELAY * (attempt + 1))

        logger.error(f"❌ Failed to send message after {max_retries} attempts")
        return False

    def queue_message(self, message: str, priority: str = "normal"):
        """Add message to queue"""
        try:
            self.message_queue.put({
                'message': message,
                'priority': priority,
                'timestamp': datetime.now()
            })
            logger.debug(f"📥 Message added to queue: {message[:50]}...")
        except Exception as e:
            logger.error(f"❌ Error adding message to queue: {str(e)}")

    def _process_message_queue(self):
        """Process message queue"""
        while self.is_running or not self.message_queue.empty():
            try:
                # Get message from queue
                message_data = self.message_queue.get(timeout=1)

                # Send message
                self.send_message_with_retry(message_data['message'])

                # Wait before sending next message
                time.sleep(TELEGRAM_MESSAGE_DELAY)

                # Notify queue that task is done
                self.message_queue.task_done()

            except Empty:
                # No messages currently
                continue
            except Exception as e:
                logger.error(f"❌ Error processing message queue: {str(e)}")
                time.sleep(1)

    def start(self):
        """Start Telegram bot"""
        try:
            if not self._validate_config():
                logger.error("❌ Cannot start Telegram bot due to invalid configuration")
                return False

            self.is_running = True

            # Start message processing thread
            self.worker_thread = threading.Thread(target=self._process_message_queue, daemon=True)
            self.worker_thread.start()

            logger.info("✅ Telegram message sending thread started")
            return True

        except Exception as e:
            logger.error(f"❌ Error starting Telegram bot: {str(e)}")
            return False

    def stop(self):
        """Stop Telegram bot"""
        self.is_running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5)
        logger.info("⏹️ Telegram bot stopped")

    # === رسائل التداول ===
    
    def send_trade_opened_message(self, trade_info: Dict[str, Any]):
        """إرسال رسالة فتح صفقة"""
        try:
            message = (
                f"{EMOJIS['trade']} *صفقة مفتوحة*\n"
                f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}\n"
                f"{EMOJIS[trade_info['type'].lower()]} {trade_info['type']} {trade_info['symbol']}\n"
                f"{EMOJIS['money']} السعر: {trade_info['entry_price']:.5f}\n"
                f"{EMOJIS['settings']} اللوت: {trade_info['lot_size']}\n"
                f"{EMOJIS['risk']} SL: {trade_info['sl_pips']} TP: {trade_info['tp_pips']}"
            )
            self.queue_message(message)
        except Exception as e:
            logger.error(f"{EMOJIS['error']} خطأ في إرسال رسالة فتح الصفقة: {str(e)}")
    
    def send_trade_closed_message(self, trade_info: Dict[str, Any]):
        """إرسال رسالة إغلاق صفقة"""
        try:
            result_emoji = EMOJIS['win'] if trade_info.get('is_won', False) else EMOJIS['loss']
            message = (
                f"{EMOJIS['trade']} *صفقة مغلقة*\n"
                f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}\n"
                f"{EMOJIS[trade_info['type'].lower()]} {trade_info['type']} {trade_info['symbol']}\n"
                f"{EMOJIS['money']} الربح: ${trade_info.get('profit', 0):.2f}\n"
                f"{result_emoji} النتيجة: {'ربح' if trade_info.get('is_won', False) else 'خسارة'}"
            )
            self.queue_message(message)
        except Exception as e:
            logger.error(f"{EMOJIS['error']} خطأ في إرسال رسالة إغلاق الصفقة: {str(e)}")

    # === رسائل التدريب ===
    
    def send_training_start(self, model_name: str):
        """إرسال رسالة بدء التدريب"""
        message = (
            f"{EMOJIS['train']} *بدء تدريب*\n"
            f"{EMOJIS['model']} النموذج: {model_name}\n"
            f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}"
        )
        self.queue_message(message)
    
    def send_training_complete(self, model_name: str, success: bool, duration: str = ""):
        """إرسال رسالة انتهاء التدريب"""
        status_emoji = EMOJIS['success'] if success else EMOJIS['error']
        status_text = "نجح" if success else "فشل"
        message = (
            f"{EMOJIS['train']} *انتهى التدريب*\n"
            f"{EMOJIS['model']} النموذج: {model_name}\n"
            f"{status_emoji} الحالة: {status_text}\n"
            f"{EMOJIS['clock']} المدة: {duration}"
        )
        self.queue_message(message)
    
    def send_training_progress(self, model_name: str, progress: str):
        """إرسال رسالة تقدم التدريب"""
        message = (
            f"{EMOJIS['train']} *تقدم التدريب*\n"
            f"{EMOJIS['model']} النموذج: {model_name}\n"
            f"{EMOJIS['info']} التقدم: {progress}"
        )
        self.queue_message(message)
    
    # === رسائل الاختبار الخلفي ===
    
    def send_backtest_start(self, backtest_type: str = " الدوري"):
        """إرسال رسالة بدء الاختبار الخلفي"""
        message = (
            f"{EMOJIS['backtest']} *بدء اختبار خلفي{backtest_type}*\n"
            f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}"
        )
        self.queue_message(message)
    
    def send_backtest_complete(self, backtest_type: str = " الدوري", results: Optional[Dict[str, Any]] = None):
        """إرسال رسالة انتهاء الاختبار الخلفي"""
        if results:
            message = (
                f"{EMOJIS['backtest']} *انتهى الاختبار الخلفي{backtest_type}*\n"
                f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}\n"
                f"{EMOJIS['performance']} الصفقات: {results.get('total_trades', 0)}\n"
                f"{EMOJIS['money']} الربح: ${results.get('total_profit', 0):.2f}\n"
                f"{EMOJIS['win']} معدل الربح: {results.get('win_rate', 0):.1f}%"
            )
        else:
            message = (
                f"{EMOJIS['backtest']} *انتهى الاختبار الخلفي{backtest_type}*\n"
                f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}"
            )
        self.queue_message(message)
    
    # === رسائل التحديثات ===
    
    def send_strategy_update(self, version: str, performance_summary: str = ""):
        """إرسال رسالة تحديث الاستراتيجية"""
        message = (
            f"{EMOJIS['update']} *تحديث الاستراتيجية*\n"
            f"{EMOJIS['update']} الإصدار: {version}\n"
            f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}\n"
            f"{EMOJIS['performance']} الأداء: {performance_summary}"
        )
        self.queue_message(message)
    
    def send_system_status(self, status: str):
        """إرسال رسالة حالة النظام"""
        status_emoji = EMOJIS['success'] if status == "متصل" else EMOJIS['error']
        message = (
            f"{EMOJIS['health']} *حالة النظام*\n"
            f"{status_emoji} الحالة: {status}\n"
            f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}"
        )
        self.queue_message(message)
    
    def send_error_message(self, error_msg: str):
        """إرسال رسالة خطأ"""
        message = (
            f"{EMOJIS['error']} *خطأ في النظام*\n"
            f"{EMOJIS['error']} التفاصيل: {error_msg}\n"
            f"{EMOJIS['clock']} {datetime.now().strftime('%H:%M:%S')}"
        )
        self.queue_message(message)

# Create global instance for use
telegram_bot = TelegramBot()

def get_telegram_bot() -> TelegramBot:
    """Get Telegram bot instance"""
    return telegram_bot

def send_telegram_message(message: str) -> bool:
    """Directly send Telegram message"""
    bot = get_telegram_bot()
    return bot.send_message_with_retry(message)

def init_telegram_bot() -> bool:
    """Initialize Telegram bot"""
    bot = get_telegram_bot()
    return bot.start()