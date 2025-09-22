# src/ai_models/classification/xgboost_classifier.py
# -*- coding: utf-8 -*-

"""
نموذج تصنيف XGBoost المتقدم
Advanced XGBoost Classification Model
مسؤول عن تدريب واستخدام نموذج تصنيف XGBoost متقدم
"""

import xgboost as xgb
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime
import os
import json
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
import pandas as pd
import time # ✅ **إضافة استيراد time**
warnings.filterwarnings('ignore')

from config.model_config import XGBOOST_CONFIG, MODEL_SAVE_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

class AdvancedXGBoostClassifier:
    """مصنف XGBoost المتقدم مع تحسين Hyperparameters"""
    
    def __init__(self, model_name: str = "advanced_xgboost"):
        self.model_name = model_name
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder() # In case labels need encoding
        self.is_trained = False
        self.feature_importance = {}
        self.training_results = {}
        self.last_accuracy = 0.5 # ✅ **إضافة متغير لحفظ آخر دقة**
        self.last_precision = 0.5 # ✅ **إضافة متغير لحفظ آخر دقة إيجابية**
        self.last_recall = 0.5 # ✅ **إضافة متغير لحفظ آخر استرجاع**
        
        # إنشاء مجلد الحفظ
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
        
    def build_model(self, config: Optional[Dict[str, Any]] = None) -> xgb.XGBClassifier:
        """بناء نموذج XGBoost"""
        try:
            if config is None:
                config = XGBOOST_CONFIG.copy()
                # ✅ تقليل عدد المقدّرات للتدريب الأسرع
                config['n_estimators'] = min(config.get('n_estimators', 1000), 500)
            
            # إنشاء النموذج
            model = xgb.XGBClassifier(
                n_estimators=config['n_estimators'],
                max_depth=config['max_depth'],
                learning_rate=config['learning_rate'],
                subsample=config['subsample'],
                colsample_bytree=config['colsample_bytree'],
                random_state=config['random_state'],
                n_jobs=config['n_jobs'],
                objective='binary:logistic', # Assuming binary classification
                eval_metric='logloss',
                early_stopping_rounds=20 # ✅ تقليل early stopping للسرعة
            )
            
            self.model = model
            logger.info("✅ تم بناء نموذج XGBoost بنجاح")
            return model
            
        except Exception as e:
            logger.error(f"❌ خطأ في بناء نموذج XGBoost: {str(e)}")
            return None
    
    def optimize_hyperparameters(self, X: np.ndarray, y: np.ndarray, n_trials: int = 10) -> Dict[str, Any]: # Reduced trials for speed
        """تحسين Hyperparameters باستخدام GridSearch"""
        try:
            logger.info("🔍 بدء تحسين Hyperparameters لنموذج XGBoost...")
            
            # تقسيم البيانات
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # تطبيع البيانات
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            
            # شبكة المعلمات (مختصرة للسرعة)
            param_grid = {
                'n_estimators': [200, 300], # Reduced options
                'max_depth': [5, 6],
                'learning_rate': [0.05, 0.1],
                'subsample': [0.8, 0.9],
                'colsample_bytree': [0.8, 0.9]
            }
            
            # إنشاء النموذج الأساسي
            base_model = xgb.XGBClassifier(random_state=42, n_jobs=-1, objective='binary:logistic')
            
            # البحث الشبكي
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42), # More robust CV
                scoring='f1', # Changed to f1 for better balance
                n_jobs=-1,
                verbose=0,  # تقليل التbose
                error_score='raise' # Raise errors for debugging
            )
            
            # تنفيذ البحث
            grid_search.fit(X_train_scaled, y_train, eval_set=[(X_val_scaled, y_val)], verbose=False)
            
            # أفضل المعلمات
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            
            logger.info(f"✅ تم الانتهاء من تحسين Hyperparameters")
            logger.info(f"   أفضل معلمات: {best_params}")
            logger.info(f"   أفضل نتيجة (F1): {best_score:.4f}")
            
            return {
                'best_params': best_params,
                'best_score': best_score,
                'cv_results': grid_search.cv_results_
            }
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحسين Hyperparameters: {str(e)}")
            # Return default params on failure
            return {
                'best_params': XGBOOST_CONFIG,
                'best_score': 0.0,
                'cv_results': {}
            }

    def train(self, X=None, y=None, data: np.ndarray = None, optimize: bool = False) -> bool:
        """
        تدريب نموذج XGBoost - مُصلح لتقبل X و y بشكل مسمى
        Args:
            X: مصفوفة الميزات (Features)
            y: متجه الأهداف (Labels)
            data: (مدعوم للتوافق الخلفي) بيانات تحتوي على الميزات والأهداف
            optimize: ما إذا كان سيتم تحسين المعلمات
        Returns:
            bool: نجاح التدريب
        """
        try:
            logger.info("🚀 بدء تدريب نموذج XGBoost المتقدم...")
            start_time = time.time() # ✅ **إضافة قياس الوقت**

            # معالجة المدخلات
            if X is not None and y is not None:
                # Already provided as separate arguments
                pass
            elif data is not None:
                # Legacy support: assume last column is label
                logger.info("ℹ️  استخدام طريقة الإدخال القديمة (data). يُفضل استخدام X و y بشكل منفصل.")
                if isinstance(data, pd.DataFrame):
                     X = data.drop(data.columns[-1], axis=1).values
                     y = data[data.columns[-1]].values
                else:
                     X = data[:, :-1]
                     y = data[:, -1]
            else:
                logger.error("❌ يجب تمرير إما 'data' أو كل من 'X' و 'y'")
                return False

            # التأكد من أن X و y هما مصفوفات numpy
            X = np.asarray(X)
            y = np.asarray(y)

            # ✅ **إزالة الحد الأقصى لعدد عينات التدريب**
            # max_samples = min(len(X), 10000)  # الحد الأقصى 10000 عينة
            # if len(X) > max_samples:
            #     indices = np.random.choice(len(X), max_samples, replace=False)
            #     X = X[indices]
            #     y = y[indices]
            #     logger.info(f"📊 تم تقليل البيانات إلى {max_samples} عينة")

            # ✅ **استخدام جميع البيانات المتاحة**
            logger.info(f"📊 استخدام {len(X)} عينة لتدريب XGBoost")

            # تحويل y إلى أرقام صحيحة إذا لزم (0, 1)
            if y.dtype.kind in 'biufc': # Check if numeric
                # If y is float but only has 0.0 and 1.0, convert to int
                unique_vals = np.unique(y)
                if set(unique_vals).issubset({0.0, 1.0, 0, 1}):
                    y = y.astype(int)
                else:
                    logger.warning(f"⚠️  قيم y غير متوقعة: {unique_vals}. قد يتطلب الأمر ترميزًا.")
            else:
                # If y is string/object, encode it
                logger.info("ℹ️  ترميز تسميات y النصية...")
                y = self.label_encoder.fit_transform(y)

            # تقسيم البيانات
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # تطبيع البيانات
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # تحسين Hyperparameters إذا طُلب
            if optimize:
                optimization_results = self.optimize_hyperparameters(X_train_scaled, y_train)
                if optimization_results and 'best_params' in optimization_results:
                    best_params = optimization_results['best_params']
                    logger.info(f"🔧 استخدام المعلمات المحسّنة: {best_params}")
                    # تحديث الإعدادات الافتراضية
                    config_override = XGBOOST_CONFIG.copy()
                    config_override.update(best_params)
                    self.build_model(config_override)
                else:
                     logger.warning("⚠️  فشل التحسين أو لم تُرجع معلمات. استخدام الإعدادات الافتراضية.")
                     self.build_model()
            else:
                # بناء النموذج باستخدام الإعدادات الافتراضية
                if self.model is None:
                    self.build_model()
            
            if self.model is None:
                logger.error("❌ فشل في بناء نموذج XGBoost")
                return False

            # التدريب
            start_training_time = time.time() # ✅ **قياس وقت التدريب فقط**
            
            # تمرير مجموعة التقييم لـ early stopping
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_test_scaled, y_test)],
                verbose=False
            )
            end_training_time = time.time() # ✅ **قياس وقت التدريب فقط**
            
            # حساب أوقات التدريب
            training_time = end_training_time - start_training_time # ✅ **الوقت الفعلي للتدريب**
            total_time = end_training_time - start_time # ✅ **الوقت الإجمالي**
            
            # التنبؤ على بيانات الاختبار
            y_pred = self.model.predict(X_test_scaled)
            # للحصول على الاحتمالات
            try:
                y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
            except:
                 # في حالة وجود مشكلة في predict_proba
                 logger.warning("⚠️  تعذر الحصول على احتماليات التنبؤ. استخدام التنبؤات الثنائية.")
                 y_pred_proba = y_pred.astype(float)

            # حساب المقاييس
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            # AUC needs probabilities
            try:
                auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0
            except Exception as e:
                 logger.warning(f"⚠️  تعذر حساب AUC: {e}")
                 auc = 0.0
            
            # مصفوفة الارتباك
            cm = confusion_matrix(y_test, y_pred)
            
            # أهمية الميزات
            if hasattr(self.model, 'feature_importances_'):
                 feature_importance = self.model.feature_importances_
                 self.feature_importance = {
                     f'feature_{i}': float(importance) 
                     for i, importance in enumerate(feature_importance)
                 }
            else:
                 self.feature_importance = {}
            
            # حفظ نتائج التدريب
            self.training_results = {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'auc': float(auc),
                'confusion_matrix': cm.tolist(), # Convert to list for JSON serialization
                'training_time': str(training_time), # ✅ **حفظ وقت التدريب فقط**
                'total_time': str(total_time), # ✅ **حفظ الوقت الإجمالي**
                'n_features': int(X.shape[1]),
                'n_samples': int(X.shape[0]),
                'feature_importance': self.feature_importance
            }
            
            # ✅ **تحديث المتغيرات الداخلية**
            self.last_accuracy = accuracy
            self.last_precision = precision
            self.last_recall = recall
            
            self.is_trained = True
            
            # حفظ النموذج
            self.save_model()
            
            logger.info(f"✅ تم الانتهاء من تدريب نموذج XGBoost في {total_time:.2f} ثانية (وقت التدريب: {training_time:.2f} ثانية)")
            logger.info(f"📊 نتائج التدريب:")
            logger.info(f"   الدقة: {accuracy:.4f}")
            logger.info(f"   الدقة الإيجابية: {precision:.4f}")
            logger.info(f"   الاسترجاع: {recall:.4f}")
            logger.info(f"   F1-Score: {f1:.4f}")
            logger.info(f"   AUC: {auc:.4f}")
            
            return True
            
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب نموذج XGBoost: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت تدريب نموذج XGBoost الإجمالي: {end_time - start_time:.2f} ثانية")


    def predict(self, X: np.ndarray) -> np.ndarray:
        """التنبؤ بالفئات"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النموذج غير مدرب")
                return np.array([])
            
            # ✅ **إزالة الحد الأقصى لعدد عينات التنبؤ**
            # max_samples = min(len(X), 5000)  # الحد الأقصى 5000 عينة
            # if len(X) > max_samples:
            #     X = X[:max_samples]
            #     logger.info(f"📊 تم تقليل بيانات التنبؤ إلى {max_samples} عينة")
            
            # ✅ **استخدام جميع البيانات المتاحة**
            logger.info(f"📊 استخدام {len(X)} عينة للتنبؤ بـ XGBoost")
            
            # تطبيع البيانات
            X_scaled = self.scaler.transform(X)
            
            # التنبؤ
            predictions = self.model.predict(X_scaled)
            return predictions
            
        except Exception as e:
            logger.error(f"❌ خطأ في التنبؤ بفئات XGBoost: {str(e)}")
            return np.array([])
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """التنبؤ باحتماليات الفئات"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النموذج غير مدرب")
                return np.array([])
            
            # ✅ **إزالة الحد الأقصى لعدد عينات التنبؤ**
            # max_samples = min(len(X), 5000)  # الحد الأقصى 5000 عينة
            # if len(X) > max_samples:
            #     X = X[:max_samples]
            #     logger.info(f"📊 تم تقليل بيانات التنبؤ إلى {max_samples} عينة")
            
            # ✅ **استخدام جميع البيانات المتاحة**
            logger.info(f"📊 استخدام {len(X)} عينة للتنبؤ باحتماليات XGBoost")
            
            # تطبيع البيانات
            X_scaled = self.scaler.transform(X)
            
            # التنبؤ باحتماليات
            probabilities = self.model.predict_proba(X_scaled)
            return probabilities
            
        except Exception as e:
            logger.error(f"❌ خطأ في التنبؤ باحتماليات XGBoost: {str(e)}")
            return np.array([])
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """تقييم النموذج"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النموذج غير مدرب")
                return {}
            
            # ✅ **إزالة الحد الأقصى لعدد عينات التقييم**
            # max_samples = min(len(X), 5000)  # الحد الأقصى 5000 عينة
            # if len(X) > max_samples:
            #     indices = np.random.choice(len(X), max_samples, replace=False)
            #     X = X[indices]
            #     y = y[indices]
            #     logger.info(f"📊 تم تقليل بيانات التقييم إلى {max_samples} عينة")
            
            # ✅ **استخدام جميع البيانات المتاحة**
            logger.info(f"📊 استخدام {len(X)} عينة لتقييم XGBoost")

            # تطبيع البيانات
            X_scaled = self.scaler.transform(X)
            
            # التنبؤ
            y_pred = self.model.predict(X_scaled)
            try:
                y_pred_proba = self.model.predict_proba(X_scaled)[:, 1]
            except:
                 # Fallback if predict_proba fails
                 proba_1 = np.where(predictions == 1, 0.8, 0.2) # Simple heuristic
                 y_pred_proba = np.column_stack((1-proba_1, proba_1))[:, 1]

            # حساب المقاييس
            accuracy = accuracy_score(y, y_pred)
            precision = precision_score(y, y_pred, zero_division=0)
            recall = recall_score(y, y_pred, zero_division=0)
            f1 = f1_score(y, y_pred, zero_division=0)
            try:
                auc = roc_auc_score(y, y_pred_proba) if len(np.unique(y)) > 1 else 0
            except Exception as e:
                 logger.warning(f"⚠️  تعذر حساب AUC: {e}")
                 auc = 0.0
            
            evaluation_results = {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'auc': float(auc)
            }
            
            logger.info(f"📊 نتائج التقييم:")
            logger.info(f"   الدقة: {accuracy:.4f}")
            logger.info(f"   الدقة الإيجابية: {precision:.4f}")
            logger.info(f"   الاسترجاع: {recall:.4f}")
            logger.info(f"   F1-Score: {f1:.4f}")
            logger.info(f"   AUC: {auc:.4f}")
            
            return evaluation_results
            
        except Exception as e:
             logger.error(f"❌ خطأ في تقييم نموذج XGBoost: {str(e)}")
             return {}
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, float]:
        """الحصول على أهمية الميزات"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النموذج غير مدرب")
                return {}
            
            # فرز أهمية الميزات
            sorted_features = sorted(
                self.feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            # إرجاع أعلى N ميزة
            top_features = dict(sorted_features[:top_n])
            return top_features
            
        except Exception as e:
            logger.error(f"❌ خطأ في الحصول على أهمية الميزات: {str(e)}")
            return {}
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, float]:
        """التحقق المتقاطع"""
        try:
            if not self.is_trained or self.model is None:
                logger.warning("⚠️ النموذج غير مدرب")
                return {}
            
            # ✅ **إزالة الحد الأقصى لعدد عينات التحقق المتقاطع**
            # max_samples = min(len(X), 5000)  # الحد الأقصى 5000 عينة
            # if len(X) > max_samples:
            #     indices = np.random.choice(len(X), max_samples, replace=False)
            #     X = X[indices]
            #     y = y[indices]
            #     logger.info(f"📊 تم تقليل بيانات التحقق المتقاطع إلى {max_samples} عينة")
            
            # ✅ **استخدام جميع البيانات المتاحة**
            logger.info(f"📊 استخدام {len(X)} عينة للتحقق المتقاطع لـ XGBoost")

            # تطبيع البيانات
            X_scaled = self.scaler.fit_transform(X)
            
            # التحقق المتقاطع
            skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
            cv_scores = cross_val_score(self.model, X_scaled, y, cv=skf, scoring='f1') # Using F1 for consistency
            
            cv_results = {
                'cv_mean': float(np.mean(cv_scores)),
                'cv_std': float(np.std(cv_scores)),
                'cv_scores': [float(score) for score in cv_scores],
                'cv_folds': cv
            }
            
            logger.info(f"🔄 نتائج التحقق المتقاطع:")
            logger.info(f"   المتوسط (F1): {cv_results['cv_mean']:.4f} ± {cv_results['cv_std']:.4f}")
            
            return cv_results
            
        except Exception as e:
             logger.error(f"❌ خطأ في التحقق المتقاطع: {str(e)}")
             return {}
    
    def save_model(self, model_name: Optional[str] = None) -> bool:
        """حفظ النموذج"""
        try:
            if model_name is None:
                model_name = self.model_name
            
            # حفظ النموذج
            model_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_model.pkl")
            joblib.dump(self.model, model_path)
            
            # حفظ المقياس
            scaler_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_scaler.pkl")
            joblib.dump(self.scaler, scaler_path)

            # حفظ LabelEncoder إذا تم استخدامه
            if hasattr(self, 'label_encoder') and len(getattr(self.label_encoder, 'classes_', [])) > 0:
                le_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_label_encoder.pkl")
                joblib.dump(self.label_encoder, le_path)
            
            # حفظ معلومات التدريب
            info_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_info.json")
            # Ensure numpy types are converted for JSON
            serializable_results = {}
            for k, v in self.training_results.items():
                if isinstance(v, np.integer):
                    serializable_results[k] = int(v)
                elif isinstance(v, np.floating):
                    serializable_results[k] = float(v)
                elif isinstance(v, np.ndarray):
                    serializable_results[k] = v.tolist()
                else:
                    serializable_results[k] = v

            with open(info_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'model_name': model_name,
                    'training_results': serializable_results,
                    'feature_importance': self.feature_importance,
                    'saved_at': datetime.now().isoformat(),
                    # ✅ **إضافة المتغيرات الداخلية**
                    'last_accuracy': self.last_accuracy,
                    'last_precision': self.last_precision,
                    'last_recall': self.last_recall
                }, f, indent=2, ensure_ascii=False, default=str)

            logger.info(f"💾 تم حفظ نموذج XGBoost في:")
            logger.info(f"   النموذج: {model_path}")
            logger.info(f"   المقياس: {scaler_path}")
            logger.info(f"   المعلومات: {info_path}")
            
            return True
            
        except Exception as e:
             logger.error(f"❌ خطأ في حفظ نموذج XGBoost: {str(e)}")
             return False
    
    def load_model(self, model_name: Optional[str] = None) -> bool:
        """تحميل النموذج"""
        try:
            if model_name is None:
                model_name = self.model_name
            
            # تحميل النموذج
            model_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_model.pkl")
            scaler_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_scaler.pkl")
            le_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_label_encoder.pkl")
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.model = joblib.load(model_path)
                self.scaler = joblib.load(scaler_path)
                # تحميل LabelEncoder إذا وُجد
                if os.path.exists(le_path):
                    self.label_encoder = joblib.load(le_path)
                self.is_trained = True
                
                # تحميل معلومات التدريب
                info_path = os.path.join(MODEL_SAVE_PATH, f"{model_name}_info.json")
                if os.path.exists(info_path):
                    with open(info_path, 'r', encoding='utf-8') as f:
                        info = json.load(f)
                        self.training_results = info.get('training_results', {})
                        self.feature_importance = info.get('feature_importance', {})
                        # ✅ **تحميل المتغيرات الداخلية**
                        self.last_accuracy = info.get('last_accuracy', 0.5)
                        self.last_precision = info.get('last_precision', 0.5)
                        self.last_recall = info.get('last_recall', 0.5)
                
                logger.info(f"✅ تم تحميل نموذج XGBoost من: {model_path}")
                return True
            else:
                logger.warning(f"⚠️ ملفات النموذج غير موجودة: {model_path} أو {scaler_path}")
                return False
                
        except Exception as e:
             logger.error(f"❌ خطأ في تحميل نموذج XGBoost: {str(e)}")
             return False

    # ✅ **تحديث دالة train_from_backtest_trades لإزالة الحد الأقصى**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب مصنف XGBoost على بيانات الصفقات من الاختبار الخلفي.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
                         كل صفقة يجب أن تحتوي على الأقل على 'entry_time' و 'profit' أو 'is_won'.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لـ XGBoost على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب XGBoost")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            # 1. استخراج الميزات (Features) والأهداف (Labels) من الصفقات والبيانات التاريخية
            features_list = []
            labels_list = []

            # ✅ **إزالة الحد الأقصى لعدد الصفقات**
            # max_samples = min(len(trades_list), 5000)  # الحد الأقصى 5000 صفقة
            # if len(trades_list) > max_samples:
            #     trades_list = np.random.choice(trades_list, max_samples, replace=False).tolist()
            #     logger.info(f"📊 تم تقليل بيانات الصفقات إلى {max_samples} صفقة")

            # ✅ **استخدام جميع الصفقات المتاحة**
            logger.info(f"📊 استخدام {len(trades_list)} صفقة لتدريب XGBoost")

            for trade in trades_list:
                try:
                    entry_time_str = trade.get('entry_time')
                    if not entry_time_str:
                        continue
                    
                    # تحويل entry_time من سلسلة نصية إلى datetime
                    entry_time = datetime.fromisoformat(entry_time_str.replace('Z', '+00:00')) if isinstance(entry_time_str, str) else entry_time_str

                    # العثور على الصف في historical_df المطابق لـ entry_time
                    if entry_time in historical_df.index:
                        row = historical_df.loc[entry_time]
                    else:
                         # البحث عن أقرب وقت
                         try:
                             nearest_index_pos = historical_df.index.get_indexer([entry_time], method='nearest')[0]
                             closest_time = historical_df.index[nearest_index_pos]
                             row = historical_df.loc[closest_time]
                         except Exception:
                             logger.debug(f"⚠️ لم يتم العثور على بيانات لوقت الدخول: {entry_time}")
                             continue

                    # استخراج المؤشرات كميزات (استخدام الأعمدة الرقمية فقط)
                    feature_columns = historical_df.select_dtypes(include=[np.number]).columns
                    features = row[feature_columns].values
                    
                    # ✅ **إزالة الحد الأقصى لعدد الميزات**
                    # max_features = min(len(features), 200)  # الحد الأقصى 200 ميزة
                    # if len(features) > max_features:
                    #     features = features[:max_features]
                    #     logger.debug(f"📊 تم تقليل عدد الميزات إلى {max_features}")
                    
                    # ✅ **استخدام جميع الميزات المتاحة**
                    features_list.append(features)

                    # تحديد الهدف: 1 للربح، 0 للخسارة
                    profit = trade.get('profit', 0)
                    is_won = trade.get('is_won')
                    if is_won is not None:
                        # استخدام is_won مباشرة إذا كانت موجودة (boolean أو رقم)
                        label = int(is_won) if isinstance(is_won, (bool, int, np.bool_)) else (1 if is_won else 0)
                    else:
                        # اشتقاق النتيجة من profit
                        label = 1 if profit > 0 else 0
                    labels_list.append(label)
                except Exception as e:
                     logger.warning(f"⚠️ خطأ في معالجة صفقة للتدريب: {e}")
                     continue # تجاهل الصفقات المعطوبة

            if not features_list or not labels_list:
                 logger.warning("⚠️ لم يتم استخراج ميزات أو نتائج صالحة من بيانات الصفقات لـ XGBoost")
                 return False

            X = np.array(features_list)
            y = np.array(labels_list)

            logger.info(f"📊 تم إعداد {len(X)} عينة لتدريب XGBoost من الصفقات")

            # 2. استدعاء دالة التدريب الأساسية
            return self.train(X=X, y=y, optimize=False) # أو True إذا كنت تريد تحسينها

        except Exception as e:
             logger.error(f"❌ خطأ في train_from_backtest_trades لـ XGBoost: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت train_from_backtest_trades لـ XGBoost: {end_time - start_time:.2f} ثانية")


class AdvancedXGBoostTradingClassifier:
    """مصنف XGBoost المتقدم للتداول"""
    
    def __init__(self, model_name: str = "xgboost_trading_classifier"):
        self.model_name = model_name
        self.classifier = AdvancedXGBoostClassifier(model_name)
        self.is_trained = False
        
    def prepare_trading_features(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """تحضير ميزات التداول"""
        try:
            # افتراض أن العمود الأخير هو الهدف (1 للربح، 0 للخسارة)
            if isinstance(data, pd.DataFrame):
                X = data.drop(data.columns[-1], axis=1).values
                y = data[data.columns[-1]].values
            else:
                X = data[:, :-1]  # جميع الأعمدة ما عدا الأخير
                y = data[:, -1]   # العمود الأخير
            
            # تحويل الهدف إلى أرقام صحيحة
            y = y.astype(int)
            
            return X, y
            
        except Exception as e:
            logger.error(f"❌ خطأ في تحضير ميزات التداول: {str(e)}")
            return None, None
    
    def train(self, X=None, y=None, data: np.ndarray = None, optimize: bool = True) -> bool:
        """تدريب المصنف على بيانات التداول - مُصلح لتقبل X و y بشكل مسمى"""
        try:
            logger.info("🚀 بدء تدريب مصنف XGBoost للتداول...")
            start_time = time.time()

            # تمرير المعلمات مباشرة إلى النموذج الداخلي
            success = self.classifier.train(X=X, y=y, data=data, optimize=optimize)
            
            if success:
                self.is_trained = True
                logger.info("✅ تم الانتهاء من تدريب مصنف XGBoost للتداول")
                end_time = time.time()
                logger.info(f"⏱️ وقت تدريب مصنف XGBoost للتداول: {end_time - start_time:.2f} ثانية")
                return True
            else:
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تدريب مصنف XGBoost للتداول: {end_time - start_time:.2f} ثانية")
                return False
                
        except Exception as e:
             logger.error(f"❌ خطأ في تدريب مصنف XGBoost للتداول: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت تدريب مصنف XGBoost للتداول: {end_time - start_time:.2f} ثانية")

    # ✅ **تحديث دالة train_from_backtest_trades لإزالة الحد الأقصى**
    def train_from_backtest_trades(self, trades_list: List[Dict[str, Any]], historical_df: pd.DataFrame) -> bool:
        """
        تدريب مصنف XGBoost للتداول على بيانات الصفقات من الاختبار الخلفي.
        
        Args:
            trades_list: قائمة تحتوي على بيانات الصفقات من strategy_backtester.
            historical_df: DataFrame يحتوي على البيانات التاريخية الكاملة مع المؤشرات.
        
        Returns:
            bool: True إذا نجح التدريب، False إذا فشل.
        """
        try:
            logger.info("🤖🔄 جاري التدريب الدوري لـ مصنف XGBoost للتداول على بيانات الصفقات...")
            start_time = time.time()

            if not trades_list:
                logger.warning("⚠️ لا توجد بيانات صفقات من الاختبار الخلفي لتدريب مصنف XGBoost للتداول")
                return False

            if historical_df is None or historical_df.empty:
                 logger.error("❌ لا توجد بيانات تاريخية لربطها ببيانات الصفقات")
                 return False

            # استدعاء دالة train_from_backtest_trades من النموذج الداخلي
            success = self.classifier.train_from_backtest_trades(trades_list, historical_df)
            
            if success:
                self.is_trained = True
                logger.info("✅ تم تحديث مصنف XGBoost للتداول بنجاح من بيانات الصفقات")
                end_time = time.time()
                logger.info(f"⏱️ وقت تحديث مصنف XGBoost للتداول: {end_time - start_time:.2f} ثانية")
                return True
            else:
                logger.error("❌ فشل في تحديث مصنف XGBoost للتداول")
                end_time = time.time()
                logger.info(f"⏱️ وقت محاولة تحديث مصنف XGBoost للتداول: {end_time - start_time:.2f} ثانية")
                return False

        except Exception as e:
             logger.error(f"❌ خطأ في تحديث مصنف XGBoost للتداول من الصفقات: {str(e)}")
             return False
        finally:
             end_time = time.time()
             logger.info(f"⏱️ وقت تحديث مصنف XGBoost للتداول: {end_time - start_time:.2f} ثانية")

    def predict_trade_signal(self, features: np.ndarray) -> Dict[str, Any]:
        """التنبؤ بإشارة التداول"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ المصنف غير مدرب")
                return {'signal': 'HOLD', 'confidence': 0.0}
            
            # التنبؤ
            predictions = self.classifier.predict(features)
            try:
                probabilities = self.classifier.predict_proba(features)
            except:
                 # Fallback if predict_proba fails
                 proba_1 = np.where(predictions == 1, 0.8, 0.2) # Simple heuristic
                 probabilities = np.column_stack((1-proba_1, proba_1))

            # تحديد الإشارة
            signal = 'BUY' if predictions[0] == 1 else 'SELL' if predictions[0] == 0 else 'HOLD'
            confidence = np.max(probabilities[0]) if len(probabilities) > 0 else 0.0
            
            return {
                'signal': signal,
                'confidence': float(confidence),
                'probability_buy': float(probabilities[0][1]) if len(probabilities) > 0 else 0.0,
                'probability_sell': float(probabilities[0][0]) if len(probabilities) > 0 else 0.0
            }
            
        except Exception as e:
            logger.error(f"❌ خطأ في التنبؤ بإشارة التداول: {str(e)}")
            return {'signal': 'HOLD', 'confidence': 0.0}
    
    def evaluate_performance(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """تقييم أداء المصنف"""
        try:
            if not self.is_trained:
                logger.warning("⚠️ المصنف غير مدرب")
                return {}
            
            # التقييم
            evaluation_results = self.classifier.evaluate(X, y)
            
            # التحقق المتقاطع
            cv_results = self.classifier.cross_validate(X, y)
            evaluation_results.update(cv_results)
            
            # أهمية الميزات
            feature_importance = self.classifier.get_feature_importance(top_n=10)
            evaluation_results['top_features'] = feature_importance
            
            return evaluation_results
            
        except Exception as e:
            logger.error(f"❌ خطأ في تقييم أداء المصنف: {str(e)}")
            return {}

# إنشاء نسخة عامة للاستخدام
xgboost_classifier = AdvancedXGBoostTradingClassifier()

def get_xgboost_classifier() -> AdvancedXGBoostTradingClassifier:
    """الحصول على نسخة من مصنف XGBoost"""
    return xgboost_classifier