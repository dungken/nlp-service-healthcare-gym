#!/usr/bin/env python3
"""
Custom exceptions for Vietnamese NLU Service
"""

from typing import Optional, Any, Dict


class NLUBaseException(Exception):
    """Base exception for NLU service"""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class ModelNotLoadedException(NLUBaseException):
    """Raised when model is not loaded"""
    pass


class InvalidInputException(NLUBaseException):
    """Raised when input validation fails"""
    pass


class ProcessingException(NLUBaseException):
    """Raised when processing fails"""
    pass


class DataLoadException(NLUBaseException):
    """Raised when data loading fails"""
    pass


class ModelTrainingException(NLUBaseException):
    """Raised when model training fails"""
    pass


class SlotExtractionException(NLUBaseException):
    """Raised when slot extraction fails"""
    pass


class IntentClassificationException(NLUBaseException):
    """Raised when intent classification fails"""
    pass