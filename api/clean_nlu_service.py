#!/usr/bin/env python3
"""
Clean and refactored FastAPI Vietnamese NLU Service
"""

import time
from contextlib import asynccontextmanager
from typing import Dict, List, Any, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from config.settings import settings, Paths
from core.exceptions import (
    NLUBaseException,
    ModelNotLoadedException,
    InvalidInputException,
    ProcessingException,
    ModelTrainingException
)
from core.intent_classifier_clean import IntentClassifier
from core.slot_extractor_clean import SlotExtractor
from core.logging_config import get_logger


# Pydantic Models
class TextRequest(BaseModel):
    """Request model for single text processing"""
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Vietnamese text to analyze",
        example="tôi vừa tập squat 3x10 với 50kg"
    )

    @field_validator('text')
    @classmethod
    def validate_text(cls, v):
        if not v.strip():
            raise ValueError('Text cannot be empty or whitespace only')
        return v.strip()


class BatchTextRequest(BaseModel):
    """Request model for batch text processing"""
    texts: List[str] = Field(
        ...,
        min_items=1,
        max_items=settings.batch_max_size,
        description=f"List of Vietnamese texts to analyze (max {settings.batch_max_size})",
        example=["tập squat 3x10", "ăn cơm gà 200g"]
    )

    @field_validator('texts')
    @classmethod
    def validate_texts(cls, v):
        if not v:
            raise ValueError('Texts list cannot be empty')

        validated_texts = []
        for i, text in enumerate(v):
            if not isinstance(text, str):
                raise ValueError(f'Text at index {i} must be a string')
            if not text.strip():
                raise ValueError(f'Text at index {i} cannot be empty')
            validated_texts.append(text.strip())

        return validated_texts


class NLUResponse(BaseModel):
    """Response model for NLU processing"""
    intent: str = Field(..., description="Detected intent")
    slots: List[Dict[str, Any]] = Field(..., description="Extracted slots")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class BatchNLUResponse(BaseModel):
    """Response model for batch NLU processing"""
    results: List[NLUResponse] = Field(..., description="List of NLU results")
    total_processing_time_ms: float = Field(..., description="Total processing time")
    batch_size: int = Field(..., description="Number of processed texts")


class HealthResponse(BaseModel):
    """Health check response model"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="Service version")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    uptime_seconds: float = Field(..., description="Service uptime")
    cache_stats: Dict[str, Any] = Field(..., description="Cache statistics")


class MetricsResponse(BaseModel):
    """Metrics response model"""
    requests_total: int = Field(..., description="Total requests processed")
    requests_successful: int = Field(..., description="Successful requests")
    requests_failed: int = Field(..., description="Failed requests")
    average_processing_time_ms: float = Field(..., description="Average processing time")
    intent_distribution: Dict[str, int] = Field(..., description="Intent distribution")
    uptime_seconds: float = Field(..., description="Service uptime")


# Performance monitoring
class PerformanceMonitor:
    """Performance monitoring and metrics collection"""

    def __init__(self):
        self.start_time = time.time()
        self.requests_total = 0
        self.requests_successful = 0
        self.requests_failed = 0
        self.total_processing_time = 0.0
        self.intent_distribution: Dict[str, int] = {}

    def record_request(
        self,
        processing_time: float,
        intent: Optional[str] = None,
        success: bool = True
    ):
        """Record request metrics"""
        self.requests_total += 1
        self.total_processing_time += processing_time

        if success:
            self.requests_successful += 1
            if intent:
                self.intent_distribution[intent] = self.intent_distribution.get(intent, 0) + 1
        else:
            self.requests_failed += 1

    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics"""
        uptime = time.time() - self.start_time
        avg_time = (
            self.total_processing_time / self.requests_total
            if self.requests_total > 0 else 0
        )

        return {
            'requests_total': self.requests_total,
            'requests_successful': self.requests_successful,
            'requests_failed': self.requests_failed,
            'average_processing_time_ms': round(avg_time * 1000, 2),
            'intent_distribution': self.intent_distribution.copy(),
            'uptime_seconds': round(uptime, 2)
        }


# Global instances
performance_monitor = PerformanceMonitor()


class NLUService:
    """Clean NLU Service with proper error handling and monitoring"""

    def __init__(self):
        self.logger = get_logger(__name__)
        self.intent_classifier: Optional[IntentClassifier] = None
        self.slot_extractor: Optional[SlotExtractor] = None
        self.is_initialized = False

    async def initialize(self):
        """Initialize the NLU service components"""
        try:
            self.logger.info("Initializing NLU Service...")

            # Initialize components
            self.intent_classifier = IntentClassifier(enable_caching=settings.enable_caching)
            self.slot_extractor = SlotExtractor(enable_caching=settings.enable_caching)

            # Load or train model
            await self._load_or_train_model()

            self.is_initialized = True
            self.logger.info("NLU Service initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize NLU Service: {e}")
            raise ProcessingException(f"Service initialization failed: {e}")

    async def _load_or_train_model(self):
        """Load existing model or train a new one"""
        model_path = Paths.INTENT_MODEL

        if model_path.exists():
            try:
                self.intent_classifier.load_model(model_path)
                self.logger.info("Loaded existing intent model")
            except Exception as e:
                self.logger.warning(f"Failed to load model: {e}. Training new model...")
                await self._train_new_model()
        else:
            self.logger.info("No existing model found. Training new model...")
            await self._train_new_model()

    async def _train_new_model(self):
        """Train a new model"""
        try:
            metrics = self.intent_classifier.train()
            accuracy = metrics.get('accuracy', 0)

            if accuracy >= 0.85:
                self.intent_classifier.save_model()
                self.logger.info(f"New model trained and saved - Accuracy: {accuracy:.3f}")
            else:
                self.logger.warning(f"Model accuracy {accuracy:.3f} below target (0.85)")

        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            raise ModelTrainingException(f"Model training failed: {e}")

    def _check_initialized(self):
        """Check if service is properly initialized"""
        if not self.is_initialized:
            raise ModelNotLoadedException("Service not initialized")

    async def process_single(self, text: str) -> Dict[str, Any]:
        """Process single text input"""
        self._check_initialized()

        start_time = time.time()

        try:
            # Classify intent
            intent, confidence = self.intent_classifier.predict(text)

            # Extract slots
            slots_dict = self.slot_extractor.extract_slots(text, intent)

            # Convert slots to list format (Track B compliance)
            slots_list = [
                {key: value} for key, value in slots_dict.items()
            ]

            processing_time = time.time() - start_time

            # Record metrics
            performance_monitor.record_request(processing_time, intent, True)

            return {
                'intent': intent,
                'slots': slots_list,
                'confidence': confidence,
                'processing_time_ms': round(processing_time * 1000, 2)
            }

        except Exception as e:
            processing_time = time.time() - start_time
            performance_monitor.record_request(processing_time, None, False)

            self.logger.error(f"Processing failed for text: '{text}' - {e}")
            raise ProcessingException(f"Text processing failed: {e}")

    async def process_batch(self, texts: List[str]) -> Dict[str, Any]:
        """Process multiple texts efficiently"""
        self._check_initialized()

        start_time = time.time()
        results = []

        try:
            # Batch intent classification
            intent_results = self.intent_classifier.predict_batch(texts)

            # Process each text for slot extraction
            for text, (intent, confidence) in zip(texts, intent_results):
                slots_dict = self.slot_extractor.extract_slots(text, intent)
                slots_list = [
                    {key: value} for key, value in slots_dict.items()
                ]

                results.append({
                    'intent': intent,
                    'slots': slots_list,
                    'confidence': confidence,
                    'processing_time_ms': 0  # Individual timing not available in batch
                })

                # Record metrics for each item
                performance_monitor.record_request(0, intent, True)

            total_processing_time = time.time() - start_time

            return {
                'results': results,
                'total_processing_time_ms': round(total_processing_time * 1000, 2),
                'batch_size': len(texts)
            }

        except Exception as e:
            processing_time = time.time() - start_time
            performance_monitor.record_request(processing_time, None, False)

            self.logger.error(f"Batch processing failed: {e}")
            raise ProcessingException(f"Batch processing failed: {e}")

    async def get_health_status(self) -> Dict[str, Any]:
        """Get comprehensive health status"""
        uptime = time.time() - performance_monitor.start_time

        cache_stats = {}
        if self.intent_classifier:
            cache_stats['intent_classifier'] = self.intent_classifier.get_cache_stats()
        if self.slot_extractor:
            cache_stats['slot_extractor'] = self.slot_extractor.get_stats()

        return {
            'status': 'healthy' if self.is_initialized else 'initializing',
            'version': settings.app_version,
            'model_loaded': self.is_initialized,
            'uptime_seconds': round(uptime, 2),
            'cache_stats': cache_stats
        }

    async def clear_caches(self):
        """Clear all caches"""
        if self.intent_classifier:
            self.intent_classifier.clear_cache()
        if self.slot_extractor:
            self.slot_extractor.clear_cache()

        self.logger.info("All caches cleared")

    async def cleanup(self):
        """Cleanup resources"""
        await self.clear_caches()
        self.logger.info("NLU Service cleanup completed")


# Global service instance
nlu_service: Optional[NLUService] = None


# Application lifespan
@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Startup
    global nlu_service
    nlu_service = NLUService()
    await nlu_service.initialize()
    yield
    # Shutdown
    if nlu_service:
        await nlu_service.cleanup()


# FastAPI app
app = FastAPI(
    title="Vietnamese NLU Service",
    description="Clean and optimized intent classification and slot extraction for Vietnamese gym & meal tracking",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(NLUBaseException)
async def nlu_exception_handler(_request, exc: NLUBaseException):
    """Handle custom NLU exceptions"""
    status_code = {
        ModelNotLoadedException: status.HTTP_503_SERVICE_UNAVAILABLE,
        InvalidInputException: status.HTTP_400_BAD_REQUEST,
        ProcessingException: status.HTTP_500_INTERNAL_SERVER_ERROR,
    }.get(type(exc), status.HTTP_500_INTERNAL_SERVER_ERROR)

    return JSONResponse(
        status_code=status_code,
        content={
            "error": exc.__class__.__name__,
            "message": exc.message,
            "details": exc.details
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(_request, exc: HTTPException):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "HTTPException", "message": exc.detail}
    )


# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with service information"""
    return {
        "service": "Vietnamese NLU Service",
        "version": settings.app_version,
        "description": "Intent classification and slot extraction for Vietnamese gym & meal tracking",
        "docs": "/docs",
        "health": "/health"
    }


@app.post("/nlu/parse", response_model=NLUResponse)
async def parse_text(request: TextRequest):
    """
    Parse Vietnamese text to extract intent and slots.

    Supports all Track B intents:
    - log_workout: Exercise activities
    - log_meal: Food consumption
    - set_goal: Fitness goals
    - ask_plan: Plans and advice
    - symptom_report: Pain and discomfort
    """
    result = await nlu_service.process_single(request.text)
    return NLUResponse(**result)


@app.post("/nlu/parse/batch", response_model=BatchNLUResponse)
async def parse_batch(request: BatchTextRequest):
    """
    Batch process multiple Vietnamese texts efficiently.

    Optimized for processing multiple texts in a single request.
    """
    result = await nlu_service.process_batch(request.texts)
    return BatchNLUResponse(**result)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Comprehensive health check endpoint"""
    health_data = await nlu_service.get_health_status()
    return HealthResponse(**health_data)


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    """Get detailed performance metrics"""
    metrics_data = performance_monitor.get_metrics()
    return MetricsResponse(**metrics_data)


@app.post("/admin/cache/clear")
async def clear_caches():
    """Clear all service caches (admin endpoint)"""
    await nlu_service.clear_caches()
    return {"message": "All caches cleared successfully", "timestamp": time.time()}


# Legacy endpoint for backward compatibility
@app.post("/parse")
async def parse_legacy(request: TextRequest):
    """Legacy endpoint for backward compatibility"""
    result = await nlu_service.process_single(request.text)
    # Return legacy format (without processing_time_ms)
    return {
        'intent': result['intent'],
        'slots': result['slots'],
        'confidence': result['confidence']
    }


if __name__ == "__main__":
    import uvicorn
    from core.logging_config import setup_logging

    # Setup logging
    setup_logging(settings.log_level)

    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        access_log=True,
        reload=settings.debug
    )