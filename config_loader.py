# src/utils/config_loader.py

import json
import yaml
import os
# إصلاح الخطأ 1: إضافة List إلى الاستيراد
from typing import Dict, List, Any, Optional # <-- إضافة List هنا
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from src.utils.logger import get_logger
from src.utils.helpers import get_file_manager, get_security_helper

logger = get_logger(__name__)

class ConfigLoader:
    """محمل الإعدادات"""
    
    def __init__(self):
        self.file_manager = get_file_manager()
        self.security_helper = get_security_helper()
        self.config_cache = {}
        self.last_modified_times = {}
        
    def load_config(self, config_path: str, use_cache: bool = True) -> Optional[Dict[str, Any]]:
        """تحميل ملف الإعدادات"""
        try:
            # التحقق من وجود الملف
            if not os.path.exists(config_path):
                logger.error(f"❌ ملف الإعدادات غير موجود: {config_path}")
                return None
            
            # التحقق من الكاش
            if use_cache and self._is_cache_valid(config_path):
                logger.debug(f"🔄 استخدام الإعدادات من الكاش: {config_path}")
                return self.config_cache.get(config_path)
            
            # تحديد نوع الملف
            _, ext = os.path.splitext(config_path)
            
            if ext.lower() in ['.json']:
                config = self._load_json_config(config_path)
            elif ext.lower() in ['.yaml', '.yml']:
                config = self._load_yaml_config(config_path)
            else:
                logger.error(f"❌ نوع ملف الإعدادات غير مدعوم: {ext}")
                return None
            
            if config is not None:
                # تحديث الكاش
                self.config_cache[config_path] = config
                self.last_modified_times[config_path] = os.path.getmtime(config_path)
                logger.info(f"✅ تم تحميل إعدادات من: {config_path}")
            
            return config
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل إعدادات {config_path}: {str(e)}")
            return None
    
    def _load_json_config(self, config_path: str) -> Optional[Dict[str, Any]]:
        """تحميل إعدادات JSON"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            return config
        except json.JSONDecodeError as e:
            logger.error(f"❌ خطأ في تحليل ملف JSON {config_path}: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"❌ خطأ في قراءة ملف JSON {config_path}: {str(e)}")
            return None
    
    def _load_yaml_config(self, config_path: str) -> Optional[Dict[str, Any]]:
        """تحميل إعدادات YAML"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except yaml.YAMLError as e:
            logger.error(f"❌ خطأ في تحليل ملف YAML {config_path}: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"❌ خطأ في قراءة ملف YAML {config_path}: {str(e)}")
            return None
    
    def _is_cache_valid(self, config_path: str) -> bool:
        """التحقق من صلاحية الكاش"""
        try:
            if config_path not in self.config_cache:
                return False
            
            if config_path not in self.last_modified_times:
                return False
            
            current_modified = os.path.getmtime(config_path)
            cached_modified = self.last_modified_times[config_path]
            
            return current_modified <= cached_modified
            
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من صلاحية الكاش: {str(e)}")
            return False
    
    def save_config(self, config: Dict[str, Any], config_path: str, format_type: str = 'json') -> bool:
        """حفظ إعدادات في ملف"""
        try:
            # إنشاء المجلد إذا لم يكن موجوداً
            directory = os.path.dirname(config_path)
            if directory:
                self.file_manager.ensure_directory_exists(directory)
            
            if format_type.lower() == 'json':
                with open(config_path, 'w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2, ensure_ascii=False)
            elif format_type.lower() in ['yaml', 'yml']:
                with open(config_path, 'w', encoding='utf-8') as f:
                    yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
            else:
                logger.error(f"❌ نوع تنسيق غير مدعوم: {format_type}")
                return False
            
            # تحديث الكاش
            self.config_cache[config_path] = config
            self.last_modified_times[config_path] = os.path.getmtime(config_path)
            
            logger.info(f"💾 تم حفظ الإعدادات في: {config_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ الإعدادات {config_path}: {str(e)}")
            return False
    
    def get_config_value(self, config: Dict[str, Any], key_path: str, default: Any = None) -> Any:
        """الحصول على قيمة من الإعدادات باستخدام مسار مفتاح"""
        try:
            keys = key_path.split('.')
            current = config
            
            for key in keys:
                if isinstance(current, dict) and key in current:
                    current = current[key]
                else:
                    return default
            
            return current
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على قيمة الإعدادات {key_path}: {str(e)}")
            return default
    
    def set_config_value(self, config: Dict[str, Any], key_path: str, value: Any) -> bool:
        """تعيين قيمة في الإعدادات باستخدام مسار مفتاح"""
        try:
            keys = key_path.split('.')
            current = config
            
            # التنقل إلى المفتاح الأب
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            
            # تعيين القيمة
            current[keys[-1]] = value
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في تعيين قيمة الإعدادات {key_path}: {str(e)}")
            return False
    
    # إصلاح الخطأ 2: إضافة List[str] إلى التصنيف
    def validate_config(self, config: Dict[str, Any], required_keys: List[str]) -> bool: # <-- السطر المُصلح
        """التحقق من صحة الإعدادات"""
        try:
            missing_keys = []
            
            for key in required_keys:
                if not self.get_config_value(config, key):
                    missing_keys.append(key)
            
            if missing_keys:
                logger.error(f"❌ مفاتيح إعدادات مفقودة: {missing_keys}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في التحقق من صحة الإعدادات: {str(e)}")
            return False
    
    def merge_configs(self, base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
        """دمج إعدادات مع إعدادات أساسية"""
        try:
            merged_config = base_config.copy()
            
            def _merge_recursive(base, override):
                for key, value in override.items():
                    if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                        _merge_recursive(base[key], value)
                    else:
                        base[key] = value
            
            _merge_recursive(merged_config, override_config)
            return merged_config
            
        except Exception as e:
            logger.error(f"❌ خطأ في دمج الإعدادات: {str(e)}")
            return base_config
    
    def load_encrypted_config(self, config_path: str, key: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """تحميل إعدادات مشفرة"""
        try:
            if not os.path.exists(config_path):
                logger.error(f"❌ ملف الإعدادات المشفرة غير موجود: {config_path}")
                return None
            
            # قراءة الملف المشفر
            with open(config_path, 'rb') as f:
                encrypted_data = f.read()
            
            # فك التشفير
            if key:
                # استخدام مفتاح مخصص
                decrypted_data = self.security_helper.decrypt_data(key, encrypted_data.decode())
            else:
                # استخدام المفتاح الافتراضي
                decrypted_data = self.security_helper.decrypt_data(encrypted_data.decode())
            
            # تحليل البيانات
            config = json.loads(decrypted_data)
            
            # تحديث الكاش
            self.config_cache[config_path] = config
            self.last_modified_times[config_path] = os.path.getmtime(config_path)
            
            logger.info(f"✅ تم تحميل إعدادات مشفرة من: {config_path}")
            return config
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحميل إعدادات مشفرة {config_path}: {str(e)}")
            return None
    
    def save_encrypted_config(self, config: Dict[str, Any], config_path: str, key: Optional[str] = None) -> bool:
        """حفظ إعدادات مشفرة"""
        try:
            # تحويل الإعدادات إلى JSON
            config_json = json.dumps(config, indent=2, ensure_ascii=False)
            
            # تشفير البيانات
            if key:
                # استخدام مفتاح مخصص
                encrypted_data = self.security_helper.encrypt_data(key, config_json)
            else:
                # استخدام المفتاح الافتراضي
                encrypted_data = self.security_helper.encrypt_data(config_json)
            
            # إنشاء المجلد إذا لم يكن موجوداً
            directory = os.path.dirname(config_path)
            if directory:
                self.file_manager.ensure_directory_exists(directory)
            
            # حفظ الملف المشفر
            with open(config_path, 'wb') as f:
                f.write(encrypted_data.encode())
            
            # تحديث الكاش
            self.config_cache[config_path] = config
            self.last_modified_times[config_path] = os.path.getmtime(config_path)
            
            logger.info(f"🔒 تم حفظ الإعدادات المشفرة في: {config_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ خطأ في حفظ إعدادات مشفرة {config_path}: {str(e)}")
            return False
    
    def get_config_info(self, config_path: str) -> Dict[str, Any]:
        """الحصول على معلومات ملف الإعدادات"""
        try:
            if not os.path.exists(config_path):
                return {'exists': False}
            
            stat_info = os.stat(config_path)
            
            info = {
                'exists': True,
                'path': config_path,
                'size_bytes': stat_info.st_size,
                'created_time': datetime.fromtimestamp(stat_info.st_ctime).isoformat(),
                'modified_time': datetime.fromtimestamp(stat_info.st_mtime).isoformat(),
                'is_cached': config_path in self.config_cache,
                'file_extension': os.path.splitext(config_path)[1].lower()
            }
            
            return info
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على معلومات الإعدادات {config_path}: {str(e)}")
            return {'exists': False}
    
    def clear_config_cache(self):
        """مسح كاش الإعدادات"""
        try:
            self.config_cache.clear()
            self.last_modified_times.clear()
            logger.info("🧹 تم مسح كاش الإعدادات")
        except Exception as e:
            logger.error(f"❌ خطأ في مسح كاش الإعدادات: {str(e)}")
    
    def reload_config(self, config_path: str) -> Optional[Dict[str, Any]]:
        """إعادة تحميل الإعدادات مع تجاهل الكاش"""
        try:
            # إزالة من الكاش
            if config_path in self.config_cache:
                del self.config_cache[config_path]
            if config_path in self.last_modified_times:
                del self.last_modified_times[config_path]
            
            # إعادة التحميل
            return self.load_config(config_path, use_cache=False)
            
        except Exception as e:
            logger.error(f"❌ خطأ في إعادة تحميل الإعدادات {config_path}: {str(e)}")
            return None

# إنشاء نسخة عامة للاستخدام
config_loader = ConfigLoader()

def get_config_loader() -> ConfigLoader:
    """الحصول على محمل الإعدادات"""
    return config_loader

def load_configuration(config_path: str) -> Optional[Dict[str, Any]]:
    """تحميل الإعدادات"""
    return config_loader.load_config(config_path)

# إصلاح الخطأ 3: إضافة List[str] إلى التصنيف
def save_configuration(config: Dict[str, Any], config_path: str, format_type: str = 'json') -> bool: # <-- السطر المُصلح
    """حفظ الإعدادات"""
    return config_loader.save_config(config, config_path, format_type)

# إصلاح الخطأ 4: إضافة List[str] إلى التصنيف
def get_config_value(config: Dict[str, Any], key_path: str, default: Any = None) -> Any: # <-- السطر المُصلح
    """الحصول على قيمة من الإعدادات"""
    return config_loader.get_config_value(config, key_path, default)

# إصلاح الخطأ 5: إضافة List[str] إلى التصنيف
def validate_configuration(config: Dict[str, Any], required_keys: List[str]) -> bool: # <-- السطر المُصلح
    """التحقق من صحة الإعدادات"""
    return config_loader.validate_config(config, required_keys)