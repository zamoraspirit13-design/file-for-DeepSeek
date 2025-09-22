# config/telegram_config.py

TELEGRAM_TOKEN = "7551749562:AAGLDeRy1jNV9HDifGDaXIdOZYnxerJBWBw"
TELEGRAM_CHAT_ID = 6239465469

# إعدادات الرسائل
TELEGRAM_MESSAGE_DELAY = 1  # ثانية بين الرسائل لتجنب الـ rate limit
TELEGRAM_RETRY_ATTEMPTS = 3
TELEGRAM_RETRY_DELAY = 5  # ثواني

# إعدادات الإيموجيات
EMOJIS = {
    'start': '🚀',
    'stop': '⏹️',
    'info': 'ℹ️',
    'success': '✅',
    'warning': '⚠️',
    'error': '❌',
    'trade_open': '📈',
    'trade_close': '📉',
    'profit': '💰',
    'loss': '💸',
    'balance': '📊',
    'backtest': '🔬',
    'training': '🧠',
    'model': '🤖',
    'connection': '🔌',
    'clock': '⏰',
    'calendar': '📅',
    'signal': '📡',
    'risk': '🛡️',
    'stats': '📈',
    'report': '📋',
    'update': '🔄'
}