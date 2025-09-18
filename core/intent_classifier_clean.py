#!/usr/bin/env python3
"""
Clean and refactored Intent Classifier for Vietnamese NLU Service
"""

import json
import pickle
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from config.settings import settings, Paths
from core.exceptions import (
    ModelNotLoadedException,
    ModelTrainingException,
    IntentClassificationException,
    DataLoadException
)
from core.logging_config import get_logger


class VietnamesePreprocessor:
    """Vietnamese text preprocessing utilities"""

    def __init__(self):
        self.logger = get_logger(__name__)

        # Vietnamese stopwords
        self.stopwords = {
            'là', 'của', 'và', 'có', 'được', 'một', 'trong', 'cho', 'với',
            'này', 'đó', 'từ', 'tôi', 'bạn', 'anh', 'chị', 'em', 'các',
            'những', 'đã', 'sẽ', 'đang', 'rất', 'quá', 'the', 'a', 'an',
            'and', 'or', 'but'
        }

        # Exercise synonyms for better matching
        self.exercise_synonyms = {
            'squat': ['squat', 'ngồi đứng'],
            'deadlift': ['deadlift', 'nâng tạ đất', 'kéo tạ'],
            'push up': ['push up', 'hít đất', 'chống đẩy'],
            'pull up': ['pull up', 'kéo xà'],
            'plank': ['plank', 'chống tay'],
            'cardio': ['cardio', 'tim mạch', 'chạy bộ']
        }

        # Food synonyms
        self.food_synonyms = {
            'cơm': ['cơm', 'rice'],
            'gà': ['gà', 'chicken'],
            'bò': ['bò', 'beef'],
            'cá': ['cá', 'fish']
        }

    def normalize_unicode(self, text: str) -> str:
        """Normalize Vietnamese Unicode characters"""
        return unicodedata.normalize('NFC', text)

    def expand_synonyms(self, text: str) -> str:
        """Expand synonyms for better matching"""
        text_lower = text.lower()

        # Expand exercise synonyms
        for canonical, synonyms in self.exercise_synonyms.items():
            for synonym in synonyms:
                if synonym in text_lower and synonym != canonical:
                    text_lower = text_lower.replace(synonym, f"{synonym} {canonical}")

        # Expand food synonyms
        for canonical, synonyms in self.food_synonyms.items():
            for synonym in synonyms:
                if synonym in text_lower and synonym != canonical:
                    text_lower = text_lower.replace(synonym, f"{synonym} {canonical}")

        return text_lower

    def clean_text(self, text: str) -> str:
        """Clean Vietnamese text"""
        # Normalize Unicode
        text = self.normalize_unicode(text)

        # Convert to lowercase
        text = text.lower()

        # Expand synonyms
        text = self.expand_synonyms(text)

        # Remove special characters but keep Vietnamese chars and numbers
        pattern = r'[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ0-9]'
        text = re.sub(pattern, ' ', text)

        # Normalize whitespace
        text = ' '.join(text.split())

        return text.strip()

    def remove_stopwords(self, text: str) -> str:
        """Remove Vietnamese stopwords"""
        words = text.split()
        filtered_words = [word for word in words if word.lower() not in self.stopwords]
        return ' '.join(filtered_words)

    def preprocess(self, text: str, remove_stopwords: bool = False) -> str:
        """Complete preprocessing pipeline"""
        text = self.clean_text(text)

        if remove_stopwords:
            text = self.remove_stopwords(text)

        return text


class IntentClassifier:
    """Clean Vietnamese Intent Classifier with improved error handling"""

    def __init__(self, enable_caching: bool = True):
        self.logger = get_logger(__name__)
        self.preprocessor = VietnamesePreprocessor()
        self.pipeline: Optional[Pipeline] = None
        self.label_encoder = LabelEncoder()
        self.enable_caching = enable_caching
        self.training_metrics: Dict = {}

        # Prediction cache
        self._prediction_cache: Dict[str, Tuple[str, float]] = {}

        # Intent labels
        self.intent_labels = [
            'log_workout', 'log_meal', 'set_goal', 'ask_plan', 'symptom_report'
        ]

    def _load_jsonl_data(self, filepath: Path) -> Tuple[List[str], List[str]]:
        """Load training data from JSONL file"""
        texts = []
        intents = []

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        data = json.loads(line.strip())
                        texts.append(data['text'])
                        intents.append(data['intent'])
                    except json.JSONDecodeError as e:
                        self.logger.warning(f"Invalid JSON on line {line_num}: {e}")
                        continue

            self.logger.info(f"Loaded {len(texts)} training samples from {filepath}")
            return texts, intents

        except FileNotFoundError:
            raise DataLoadException(f"Training data file not found: {filepath}")
        except Exception as e:
            raise DataLoadException(f"Error loading training data: {e}")

    def _create_pipeline(self) -> Pipeline:
        """Create optimized sklearn pipeline"""
        vectorizer = TfidfVectorizer(
            ngram_range=(settings.tfidf_ngram_min, settings.tfidf_ngram_max),
            max_features=settings.tfidf_max_features,
            min_df=settings.tfidf_min_df,
            max_df=settings.tfidf_max_df,
            sublinear_tf=True,
            use_idf=True,
            smooth_idf=True
        )

        # Use LogisticRegression for better probability estimates
        classifier = LogisticRegression(
            random_state=settings.random_state,
            max_iter=10000,
            class_weight='balanced'
        )

        return Pipeline([
            ('tfidf', vectorizer),
            ('classifier', classifier)
        ])

    def train(self, data_path: Optional[Path] = None) -> Dict:
        """Train the intent classifier"""
        try:
            start_time = time.time()
            data_path = data_path or Paths.TRAINING_DATA

            # Load data
            texts, intents = self._load_jsonl_data(data_path)

            # Preprocess texts
            processed_texts = [self.preprocessor.preprocess(text) for text in texts]

            # Encode labels
            encoded_labels = self.label_encoder.fit_transform(intents)

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                processed_texts,
                encoded_labels,
                test_size=settings.test_size,
                random_state=settings.random_state,
                stratify=encoded_labels
            )

            # Create and train pipeline
            self.pipeline = self._create_pipeline()
            self.pipeline.fit(X_train, y_train)

            # Evaluate
            y_pred = self.pipeline.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            # Cross-validation
            cv_scores = cross_val_score(self.pipeline, X_train, y_train, cv=5)

            # Store metrics
            self.training_metrics = {
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'training_time': time.time() - start_time,
                'training_samples': len(texts),
                'classification_report': classification_report(
                    y_test, y_pred,
                    target_names=self.label_encoder.classes_,
                    output_dict=True
                ),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
            }

            self.logger.info(
                f"Training completed in {self.training_metrics['training_time']:.2f}s - "
                f"Accuracy: {accuracy:.3f} - CV: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
            )

            return self.training_metrics

        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            raise ModelTrainingException(f"Model training failed: {e}")

    def predict(self, text: str) -> Tuple[str, float]:
        """Predict intent with confidence score"""
        if self.pipeline is None:
            raise ModelNotLoadedException("Model not loaded. Call train() or load_model() first")

        # Check cache
        if self.enable_caching and text in self._prediction_cache:
            return self._prediction_cache[text]

        try:
            # Preprocess text
            processed_text = self.preprocessor.preprocess(text)

            # Get prediction and probability
            prediction = self.pipeline.predict([processed_text])[0]
            probabilities = self.pipeline.predict_proba([processed_text])[0]

            intent = self.label_encoder.inverse_transform([prediction])[0]
            confidence = float(np.max(probabilities))

            result = (intent, confidence)

            # Cache result
            if self.enable_caching:
                self._prediction_cache[text] = result

            return result

        except Exception as e:
            self.logger.error(f"Prediction failed for text: '{text}' - Error: {e}")
            raise IntentClassificationException(f"Intent classification failed: {e}")

    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """Batch prediction for efficiency"""
        if self.pipeline is None:
            raise ModelNotLoadedException("Model not loaded")

        try:
            processed_texts = [self.preprocessor.preprocess(text) for text in texts]
            predictions = self.pipeline.predict(processed_texts)
            probabilities = self.pipeline.predict_proba(processed_texts)

            results = []
            for i, (text, pred, probs) in enumerate(zip(texts, predictions, probabilities)):
                intent = self.label_encoder.inverse_transform([pred])[0]
                confidence = float(np.max(probs))

                result = (intent, confidence)
                results.append(result)

                # Cache individual results
                if self.enable_caching:
                    self._prediction_cache[text] = result

            return results

        except Exception as e:
            self.logger.error(f"Batch prediction failed: {e}")
            raise IntentClassificationException(f"Batch prediction failed: {e}")

    def save_model(self, filepath: Optional[Path] = None) -> None:
        """Save trained model"""
        if self.pipeline is None:
            raise ModelNotLoadedException("No model to save")

        filepath = filepath or Paths.INTENT_MODEL
        filepath.parent.mkdir(parents=True, exist_ok=True)

        try:
            model_data = {
                'pipeline': self.pipeline,
                'label_encoder': self.label_encoder,
                'training_metrics': self.training_metrics,
                'intent_labels': self.intent_labels,
                'version': settings.app_version
            }

            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)

            self.logger.info(f"Model saved to {filepath}")

        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            raise ModelTrainingException(f"Failed to save model: {e}")

    def load_model(self, filepath: Optional[Path] = None) -> None:
        """Load trained model"""
        filepath = filepath or Paths.INTENT_MODEL

        if not filepath.exists():
            raise ModelNotLoadedException(f"Model file not found: {filepath}")

        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)

            self.pipeline = model_data['pipeline']
            self.label_encoder = model_data['label_encoder']
            self.training_metrics = model_data.get('training_metrics', {})
            self.intent_labels = model_data.get('intent_labels', self.intent_labels)

            self.logger.info(f"Model loaded from {filepath}")

        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise ModelNotLoadedException(f"Failed to load model: {e}")

    def clear_cache(self) -> None:
        """Clear prediction cache"""
        if self.enable_caching:
            self._prediction_cache.clear()
            self.logger.info("Prediction cache cleared")

    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        return {
            'enabled': self.enable_caching,
            'size': len(self._prediction_cache) if self.enable_caching else 0,
            'max_size': settings.cache_max_size
        }

    def get_training_metrics(self) -> Dict:
        """Get training metrics"""
        return self.training_metrics.copy()