# scripts/setup_environment.py
# -*- coding: utf-8 -*-

"""
إعداد بيئة المشروع
Setup Project Environment
مسؤول عن إنشاء المجلدات المطلوبة وتهيئة البيئة
"""

import os
import sys
import subprocess
import logging
from typing import List, Dict, Any
import json
from datetime import datetime
import platform
import shutil
import venv
import warnings
warnings.filterwarnings('ignore')

# إضافة المسار الجذر للمشروع
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# استيراد الأدوات المساعدة
from src.utils.logger import setup_logger, get_logger
from src.utils.helpers import get_file_manager

# إعداد المسجل
logger = setup_logger("setup", "logs/system_logs/setup.log")

def create_directories():
    """إنشاء المجلدات المطلوبة"""
    try:
        directories = [
            "data",
            "data/historical",
            "data/historical/raw_data",
            "data/historical/processed_data",
            "data/live_data",
            "data/backtest_results",
            "data/trained_models",
            "data/trained_models/backup",
            "logs",
            "logs/system_logs",
            "logs/trading_logs",
            "logs/training_logs",
            "config",
            "scripts"
        ]
        
        file_manager = get_file_manager()
        
        for directory in directories:
            full_path = os.path.join(project_root, directory)
            if file_manager.ensure_directory_exists(full_path):
                logger.info(f"📁 تم إنشاء المجلد: {directory}")
            else:
                logger.error(f"❌ فشل في إنشاء المجلد: {directory}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في إنشاء المجلدات: {str(e)}")
        return False

def check_python_version():
    """التحقق من إصدار بايثون"""
    try:
        version_info = sys.version_info
        current_version = f"{version_info.major}.{version_info.minor}.{version_info.micro}"
        
        logger.info(f"🐍 إصدار بايثون الحالي: {current_version}")
        
        # التحقق من الحد الأدنى المطلوب (3.8)
        if version_info < (3, 8):
            logger.error("❌ إصدار بايثون غير مدعوم. يُرجى تثبيت إصدار 3.8 فأعلى")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في التحقق من إصدار بايثون: {str(e)}")
        return False

# ✅ تعطيل تثبيت المتطلبات التلقائي
def install_requirements() -> bool:
    """تثبيت المتطلبات (تم تعطيله مؤقتًا)"""
    logger.info("⏭️  تم تخطي تثبيت المتطلبات التلقائي")
    logger.info("💡 يُرجى تثبيت المتطلبات يدويًا باستخدام الأمر:")
    logger.info("   pip install -r requirements.txt")
    return True  # إرجاع True دائمًا لتجاوز الخطأ

def setup_virtual_environment():
    """إعداد البيئة الافتراضية"""
    try:
        venv_path = os.path.join(project_root, "venv")
        
        if os.path.exists(venv_path):
            logger.info("✅ البيئة الافتراضية موجودة بالفعل")
            return True
        
        logger.info("🔧 جاري إنشاء البيئة الافتراضية...")
        
        # إنشاء البيئة الافتراضية
        venv.create(venv_path, with_pip=True)
        
        logger.info("✅ تم إنشاء البيئة الافتراضية بنجاح")
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في إنشاء البيئة الافتراضية: {str(e)}")
        return False

def check_gpu_availability():
    """التحقق من توفر GPU"""
    try:
        # محاولة استيراد PyTorch
        try:
            import torch
            
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"🎮 GPU متوفر: {gpu_count} جهاز - {gpu_name}")
                
                # اختبار GPU
                x = torch.randn(1000, 1000).cuda()
                y = torch.randn(1000, 1000).cuda()
                z = torch.mm(x, y)
                logger.info("✅ اختبار GPU ناجح")
                
                return True
            else:
                logger.warning("⚠️ GPU غير متوفر - سيتم استخدام CPU")
                return True
                
        except ImportError:
            logger.warning("⚠️ PyTorch غير مثبت - سيتم تثبيته مع المتطلبات")
            return True
            
    except Exception as e:
        logger.error(f"❌ خطأ في التحقق من GPU: {str(e)}")
        return False

def check_system_resources():
    """التحقق من موارد النظام"""
    try:
        # محاولة استيراد psutil
        try:
            import psutil
            
            # الذاكرة
            memory = psutil.virtual_memory()
            total_memory_gb = memory.total / (1024**3)
            available_memory_gb = memory.available / (1024**3)
            
            logger.info(f"💾 الذاكرة الكلية: {total_memory_gb:.2f} GB")
            logger.info(f"💾 الذاكرة المتاحة: {available_memory_gb:.2f} GB")
            
            # CPU
            cpu_count = psutil.cpu_count()
            cpu_percent = psutil.cpu_percent(interval=1)
            
            logger.info(f"🖥️ عدد أنوية CPU: {cpu_count}")
            logger.info(f"🖥️ استخدام CPU: {cpu_percent:.1f}%")
            
            # القرص
            disk = psutil.disk_usage(project_root)
            total_disk_gb = disk.total / (1024**3)
            free_disk_gb = disk.free / (1024**3)
            
            logger.info(f"💿 مساحة القرص الكلية: {total_disk_gb:.2f} GB")
            logger.info(f"💿 مساحة القرص الحرة: {free_disk_gb:.2f} GB")
            
            # التحقق من الحد الأدنى المطلوب
            if total_memory_gb < 16:
                logger.warning("⚠️ الذاكرة الموصى بها 16 GB فأعلى")
            
            if free_disk_gb < 10:
                logger.warning("⚠️ مساحة القرص الحرة الموصى بها 10 GB فأعلى")
            
            return True
            
        except ImportError:
            logger.warning("⚠️ psutil غير مثبت - سيتم تثبيته مع المتطلبات")
            return True
            
    except Exception as e:
        logger.error(f"❌ خطأ في التحقق من موارد النظام: {str(e)}")
        return False

def create_environment_file():
    """إنشاء ملف بيئة (.env)"""
    try:
        env_file_path = os.path.join(project_root, ".env")
        
        if os.path.exists(env_file_path):
            logger.info("✅ ملف .env موجود بالفعل")
            return True
        
        # محتوى ملف .env الافتراضي
        env_content = """# ملف البيئة لمشروع التداول الذكي
# Trading AI System Environment File

# إعدادات MT5
MT5_LOGIN=641007851
MT5_PASSWORD=Zamora@Spirit@3
MT5_SERVER=ValetaxGlobal-Live3
MAGIC_NUMBER=68128324
SYMBOL=XAUUSD.vx

# إعدادات التداول
LOT_SIZE=0.01
POINT_VALUE_PER_LOT=10.0

# إعدادات الوقت
TRADING_START_TIME=01:07
TRADING_END_TIME=23:55
TRADING_DAYS=Monday,Tuesday,Wednesday,Thursday,Friday

# إعدادات الصفقة التجريبية الافتتاحية
INITIAL_TEST_TRADE_SL_PIPS=25
INITIAL_TEST_TRADE_TP_PIPS=30
INITIAL_TEST_TRADE_TYPE=BUY

# إعدادات تليجرام
TELEGRAM_TOKEN=your_telegram_token_here
TELEGRAM_CHAT_ID=your_chat_id_here

# إعدادات النظام
LOG_LEVEL=INFO
DEBUG_MODE=False

# إعدادات GPU
CUDA_VISIBLE_DEVICES=0

# إعدادات التعلم الآلي
ML_EPOCHS=100
ML_BATCH_SIZE=32
ML_LEARNING_RATE=0.001

# إعدادات التعلم المعزز
RL_TOTAL_TIMESTEPS=100000
RL_LEARNING_RATE=0.0003

# إعدادات التعلم التوليدي
GAN_EPOCHS=50
GAN_BATCH_SIZE=64

# إعدادات التعلم المباشر
ONLINE_LEARNING_WINDOW_SIZE=100
ONLINE_LEARNING_UPDATE_FREQUENCY=10

# إعدادات التنبؤ
PREDICTION_SEQUENCE_LENGTH=100
PREDICTION_HORIZON=10

# إعدادات المراقبة
HEALTH_CHECK_INTERVAL_SECONDS=30
PERFORMANCE_UPDATE_INTERVAL_SECONDS=60

# إعدادات الأمان
ENCRYPTION_KEY=your_encryption_key_here
"""
        
        with open(env_file_path, 'w', encoding='utf-8') as f:
            f.write(env_content)
        
        logger.info("✅ تم إنشاء ملف .env")
        logger.warning("⚠️ يُرجى تحديث قيم المتغيرات في ملف .env")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في إنشاء ملف .env: {str(e)}")
        return False

def create_gitignore():
    """إنشاء ملف .gitignore"""
    try:
        gitignore_path = os.path.join(project_root, ".gitignore")
        
        if os.path.exists(gitignore_path):
            logger.info("✅ ملف .gitignore موجود بالفعل")
            return True
        
        # محتوى ملف .gitignore
        gitignore_content = """# ملفات بايثون المترجمة
__pycache__/
*.py[cod]
*$py.class
*.so

# ملفات البيئة الافتراضية
venv/
env/
.venv/
.env

# ملفات السجلات
logs/
*.log

# ملفات البيانات
data/
*.pkl
*.pth
*.pt
*.h5
*.npz

# ملفات النظام
.DS_Store
Thumbs.db

# ملفات تكوين MT5
*.set

# ملفات النسخ الاحتياطي
*.backup
*~

# ملفات تليجرام
telegram_secrets.json

# ملفات الحساب
account_info.json
"""
        
        with open(gitignore_path, 'w', encoding='utf-8') as f:
            f.write(gitignore_content)
        
        logger.info("✅ تم إنشاء ملف .gitignore")
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في إنشاء ملف .gitignore: {str(e)}")
        return False

def run_system_diagnostics():
    """تشغيل تشخيص النظام"""
    try:
        logger.info("🔬 جاري تشخيص النظام...")
        
        # معلومات النظام
        system_info = {
            'platform': platform.platform(),
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python_version': platform.python_version(),
            'node': platform.node()
        }
        
        logger.info(f"🖥️ نظام التشغيل: {system_info['platform']}")
        logger.info(f"🖥️ المعالج: {system_info['processor']}")
        logger.info(f"🐍 بايثون: {system_info['python_version']}")
        
        # معلومات المشروع
        project_info = {
            'project_root': project_root,
            'current_directory': os.getcwd(),
            'python_executable': sys.executable
        }
        
        logger.info(f"📂 مجلد المشروع: {project_info['project_root']}")
        logger.info(f"🐍 مُفسر بايثون: {project_info['python_executable']}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في تشخيص النظام: {str(e)}")
        return False

def validate_setup():
    """التحقق من صحة الإعداد"""
    try:
        logger.info("✅ جاري التحقق من صحة الإعداد...")
        
        # التحقق من المجلدات المطلوبة
        required_dirs = ["data", "logs", "config", "scripts"]
        for dir_name in required_dirs:
            dir_path = os.path.join(project_root, dir_name)
            if not os.path.exists(dir_path):
                logger.error(f"❌ المجلد المطلوب غير موجود: {dir_name}")
                return False
        
        # التحقق من الملفات المطلوبة
        required_files = ["requirements.txt", "main.py"]
        for file_name in required_files:
            file_path = os.path.join(project_root, file_name)
            if not os.path.exists(file_path):
                logger.error(f"❌ الملف المطلوب غير موجود: {file_name}")
                return False
        
        # التحقق من إمكانية الاستيراد (إذا كانت المكتبات مثبتة)
        try:
            from src.utils.logger import get_logger
            from src.data_processing.data_fetcher import get_data_fetcher
            logger.info("✅ جميع الوحدات المطلوبة قابلة للاستيراد")
        except ImportError as e:
            logger.warning(f"⚠️ بعض الوحدات غير قابلة للاستيراد حالياً: {str(e)}")
            logger.info("💡 هذا متوقع إذا لم تكن المتطلبات مثبتة بعد")
        
        logger.info("✅ تم التحقق من صحة الإعداد بنجاح")
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في التحقق من صحة الإعداد: {str(e)}")
        return False

def generate_setup_report():
    """توليد تقرير الإعداد"""
    try:
        report = {
            'timestamp': datetime.now().isoformat(),
            'project_root': project_root,
            'python_version': platform.python_version(),
            'system_info': {
                'platform': platform.platform(),
                'machine': platform.machine(),
                'processor': platform.processor()
            },
            'setup_status': 'completed',
            'directories_created': True,
            'requirements_installed': False,  # ✅ تم تعديله إلى False
            'gpu_available': False
        }
        
        # حفظ التقرير
        report_path = os.path.join(project_root, "logs", "system_logs", "setup_report.json")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"📋 تم حفظ تقرير الإعداد في: {report_path}")
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في توليد تقرير الإعداد: {str(e)}")
        return False

def main():
    """الدالة الرئيسية لإعداد البيئة"""
    try:
        logger.info("🚀 بدء إعداد بيئة المشروع...")
        logger.info(f"📂 مجلد المشروع: {project_root}")
        
        # تشخيص النظام
        if not run_system_diagnostics():
            logger.error("❌ فشل في تشخيص النظام")
            return False
        
        # التحقق من إصدار بايثون
        if not check_python_version():
            logger.error("❌ فشل في التحقق من إصدار بايثون")
            return False
        
        # التحقق من موارد النظام
        check_system_resources()
        
        # التحقق من توفر GPU
        check_gpu_availability()
        
        # إنشاء المجلدات
        if not create_directories():
            logger.error("❌ فشل في إنشاء المجلدات")
            return False
        
        # إنشاء ملف .env
        create_environment_file()
        
        # إنشاء ملف .gitignore
        create_gitignore()
        
        # إعداد البيئة الافتراضية
        setup_virtual_environment()
        
        # ✅ تخطي تثبيت المتطلبات
        logger.info("⏭️  تم تخطي تثبيت المتطلبات التلقائي")
        logger.info("💡 يُرجى تثبيت المتطلبات يدويًا باستخدام الأمر:")
        logger.info("   pip install -r requirements.txt")
        
        # التحقق من صحة الإعداد
        if not validate_setup():
            logger.error("❌ فشل في التحقق من صحة الإعداد")
            return False
        
        # توليد تقرير الإعداد
        generate_setup_report()
        
        logger.info("🎉 تم إعداد بيئة المشروع بنجاح!")
        logger.info("💡 الخطوات التالية:")
        logger.info(" 1. قم بتحديث قيم المتغيرات في ملف .env")
        logger.info(" 2. قم بتثبيت المتطلبات يدويًا: pip install -r requirements.txt")
        logger.info(" 3. قم بتشغيل التدريب: python scripts/train_all_models.py")
        logger.info(" 4. قم ببدء التداول: python scripts/start_trading.py")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ خطأ في إعداد البيئة: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)