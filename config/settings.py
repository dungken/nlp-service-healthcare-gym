#!/usr/bin/env python3
"""
Configuration settings for Vietnamese NLU Service
"""

import os
from pathlib import Path
from typing import List, Optional
from pydantic import Field
try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseSettings

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    """Application settings with environment variable support"""

    # Application
    app_name: str = Field("Vietnamese NLU Service", description="Application name")
    app_version: str = Field("2.0.0", description="Application version")
    debug: bool = Field(False, env="DEBUG", description="Debug mode")

    # Server
    host: str = Field("0.0.0.0", env="HOST", description="Server host")
    port: int = Field(8000, env="PORT", description="Server port")
    workers: int = Field(1, env="WORKERS", description="Number of worker processes")

    # Logging
    log_level: str = Field("INFO", env="LOG_LEVEL", description="Logging level")
    log_format: str = Field(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format"
    )

    # Model settings
    model_path: str = Field(
        str(BASE_DIR / "ml" / "nlu" / "intent_model.pkl"),
        env="MODEL_PATH",
        description="Path to trained model"
    )
    data_path: str = Field(
        str(BASE_DIR / "data"),
        env="DATA_PATH",
        description="Path to data directory"
    )

    # Performance
    enable_caching: bool = Field(True, env="ENABLE_CACHING", description="Enable result caching")
    cache_max_size: int = Field(1000, env="CACHE_MAX_SIZE", description="Maximum cache size")
    request_timeout: float = Field(30.0, env="REQUEST_TIMEOUT", description="Request timeout in seconds")
    batch_max_size: int = Field(100, env="BATCH_MAX_SIZE", description="Maximum batch size")

    # ML Model
    use_ensemble: bool = Field(True, env="USE_ENSEMBLE", description="Use ensemble model")
    hyperparameter_tuning: bool = Field(False, env="HYPERPARAMETER_TUNING", description="Enable hyperparameter tuning")
    test_size: float = Field(0.2, env="TEST_SIZE", description="Test set size for training")
    random_state: int = Field(42, env="RANDOM_STATE", description="Random state for reproducibility")

    # TF-IDF Settings
    tfidf_max_features: int = Field(10000, env="TFIDF_MAX_FEATURES", description="TF-IDF max features")
    tfidf_ngram_min: int = Field(1, env="TFIDF_NGRAM_MIN", description="TF-IDF n-gram min")
    tfidf_ngram_max: int = Field(3, env="TFIDF_NGRAM_MAX", description="TF-IDF n-gram max")
    tfidf_min_df: int = Field(2, env="TFIDF_MIN_DF", description="TF-IDF minimum document frequency")
    tfidf_max_df: float = Field(0.95, env="TFIDF_MAX_DF", description="TF-IDF maximum document frequency")

    # Slot Extraction
    validation_enabled: bool = Field(True, env="VALIDATION_ENABLED", description="Enable slot validation")
    fuzzy_matching_threshold: float = Field(0.8, env="FUZZY_MATCHING_THRESHOLD", description="Fuzzy matching threshold")

    # Data Validation Ranges
    max_weight: float = Field(1000.0, env="MAX_WEIGHT", description="Maximum weight value")
    max_duration: int = Field(600, env="MAX_DURATION", description="Maximum duration in minutes")
    max_quantity: float = Field(5000.0, env="MAX_QUANTITY", description="Maximum food quantity")
    max_kcal: int = Field(10000, env="MAX_KCAL", description="Maximum calorie value")
    max_severity: int = Field(10, env="MAX_SEVERITY", description="Maximum pain severity")
    max_sessions_per_week: int = Field(7, env="MAX_SESSIONS_PER_WEEK", description="Maximum sessions per week")

    # CORS
    cors_origins: List[str] = Field(["*"], env="CORS_ORIGINS", description="CORS allowed origins")
    cors_credentials: bool = Field(True, env="CORS_CREDENTIALS", description="CORS allow credentials")

    # Monitoring
    enable_metrics: bool = Field(True, env="ENABLE_METRICS", description="Enable metrics collection")
    metrics_retention_hours: int = Field(24, env="METRICS_RETENTION_HOURS", description="Metrics retention hours")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

# Global settings instance
settings = Settings()

class Paths:
    """Path constants"""
    BASE_DIR = BASE_DIR
    DATA_DIR = Path(settings.data_path)
    ML_DIR = BASE_DIR / "ml" / "nlu"
    CONFIG_DIR = BASE_DIR / "config"
    LOGS_DIR = BASE_DIR / "logs"

    # Data files
    TRAINING_DATA = DATA_DIR / "nlu_train.jsonl"
    EXERCISE_DATA = DATA_DIR / "exercise.csv"
    MEAL_DATA = DATA_DIR / "meal.csv"

    # Model files
    INTENT_MODEL = Path(settings.model_path)

    @classmethod
    def ensure_directories(cls):
        """Ensure all necessary directories exist"""
        dirs_to_create = [
            cls.DATA_DIR,
            cls.ML_DIR,
            cls.LOGS_DIR
        ]

        for directory in dirs_to_create:
            directory.mkdir(parents=True, exist_ok=True)

# Ensure directories exist
Paths.ensure_directories()