#!/usr/bin/env python3
"""
Clean and refactored Slot Extractor for Vietnamese NLU Service
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Set, Optional, Callable, List

import pandas as pd

from config.settings import settings, Paths
from core.exceptions import DataLoadException, SlotExtractionException
from core.logging_config import get_logger


@dataclass
class SlotPattern:
    """Slot pattern configuration"""
    name: str
    pattern: re.Pattern
    validator: Optional[Callable] = None
    normalizer: Optional[Callable] = None


class SlotValidator:
    """Validation functions for slot values"""

    @staticmethod
    def validate_positive_number(value: float, max_value: float) -> bool:
        """Validate positive number within range"""
        return 0 < value <= max_value

    @staticmethod
    def validate_integer_range(value: int, min_val: int, max_val: int) -> bool:
        """Validate integer within range"""
        return min_val <= value <= max_val

    @staticmethod
    def validate_weight(value: float) -> bool:
        """Validate weight value"""
        return SlotValidator.validate_positive_number(value, settings.max_weight)

    @staticmethod
    def validate_duration(value: int) -> bool:
        """Validate duration value"""
        return SlotValidator.validate_integer_range(value, 1, settings.max_duration)

    @staticmethod
    def validate_quantity(value: float) -> bool:
        """Validate food quantity"""
        return SlotValidator.validate_positive_number(value, settings.max_quantity)

    @staticmethod
    def validate_kcal(value: int) -> bool:
        """Validate calorie value"""
        return SlotValidator.validate_integer_range(value, 1, settings.max_kcal)

    @staticmethod
    def validate_severity(value: int) -> bool:
        """Validate pain severity"""
        return SlotValidator.validate_integer_range(value, 0, settings.max_severity)

    @staticmethod
    def validate_sessions_per_week(value: int) -> bool:
        """Validate sessions per week"""
        return SlotValidator.validate_integer_range(value, 1, settings.max_sessions_per_week)


class SlotNormalizer:
    """Normalization functions for slot values"""

    UNIT_MAPPINGS = {
        'weight': {'kí': 'kg', 'ki': 'kg', 'kilo': 'kg', 'pound': 'lb', 'pounds': 'lb'},
        'time': {
            'giây': 's', 'sec': 's', 'second': 's', 'seconds': 's',
            'phút': 'min', 'minute': 'min', 'minutes': 'min',
            'tiếng': 'h', 'hour': 'h', 'hours': 'h', 'giờ': 'h'
        },
        'food': {
            'gram': 'g', 'gam': 'g',
            'lít': 'ml', 'litre': 'ml', 'liter': 'ml',
            'cốc': 'ly', 'cup': 'ly',
            'chén': 'bát', 'bowl': 'bát'
        },
        'pain_area': {
            'lưng': 'back', 'back': 'back',
            'đầu gối': 'knee', 'knee': 'knee', 'gối': 'knee',
            'vai': 'shoulder', 'shoulder': 'shoulder'
        }
    }

    @classmethod
    def normalize_unit(cls, unit: str, unit_type: str) -> str:
        """Normalize unit based on type"""
        unit_lower = unit.lower()
        mapping = cls.UNIT_MAPPINGS.get(unit_type, {})
        return mapping.get(unit_lower, unit_lower)

    @classmethod
    def normalize_weight_unit(cls, unit: str) -> str:
        return cls.normalize_unit(unit, 'weight')

    @classmethod
    def normalize_time_unit(cls, unit: str) -> str:
        return cls.normalize_unit(unit, 'time')

    @classmethod
    def normalize_food_unit(cls, unit: str) -> str:
        return cls.normalize_unit(unit, 'food')

    @classmethod
    def normalize_pain_area(cls, area: str) -> str:
        return cls.normalize_unit(area, 'pain_area')


class SlotExtractor:
    """Clean Vietnamese Slot Extractor with improved validation and normalization"""

    def __init__(self, enable_caching: bool = True):
        self.logger = get_logger(__name__)
        self.enable_caching = enable_caching

        # Data lookup sets
        self.exercise_lookup: Set[str] = set()
        self.meal_lookup: Set[str] = set()

        # Slot patterns
        self.patterns: List[SlotPattern] = []

        # Cache
        self._extraction_cache: Dict[str, Dict[str, Any]] = {}

        # Initialize
        self._load_data()
        self._setup_patterns()

    def _load_data(self) -> None:
        """Load exercise and meal data for lookup"""
        try:
            # Load exercise data
            if Paths.EXERCISE_DATA.exists():
                exercise_df = pd.read_csv(Paths.EXERCISE_DATA)
                name_cols = ['name', 'exercise_name', 'exercise', 'Name', 'Exercise']

                for col in name_cols:
                    if col in exercise_df.columns:
                        exercises = exercise_df[col].dropna().str.lower().tolist()
                        self.exercise_lookup.update(exercises)
                        break

            # Load meal data
            if Paths.MEAL_DATA.exists():
                meal_df = pd.read_csv(Paths.MEAL_DATA)
                name_cols = ['name', 'food_name', 'food', 'Name', 'Food']

                for col in name_cols:
                    if col in meal_df.columns:
                        foods = meal_df[col].dropna().str.lower().tolist()
                        self.meal_lookup.update(foods)
                        break

            # Add common Vietnamese terms
            self._add_common_terms()

            self.logger.info(
                f"Loaded {len(self.exercise_lookup)} exercises and "
                f"{len(self.meal_lookup)} foods"
            )

        except Exception as e:
            self.logger.warning(f"Could not load data files: {e}")
            self._add_common_terms()

    def _add_common_terms(self) -> None:
        """Add common Vietnamese exercise and food terms"""
        common_exercises = {
            'squat', 'deadlift', 'bench press', 'push up', 'pull up', 'plank',
            'chạy bộ', 'đi bộ', 'bơi lội', 'đạp xe', 'yoga', 'aerobic',
            'tập tạ', 'cardio', 'gym', 'fitness', 'hít đất', 'kéo xà'
        }

        common_foods = {
            'cơm', 'phở', 'bún', 'bánh mì', 'chả cá', 'nem',
            'cơm gà', 'cơm tấm', 'bún bò', 'bánh cuốn',
            'gà', 'bò', 'heo', 'cá', 'tôm', 'rau', 'củ', 'quả'
        }

        self.exercise_lookup.update(common_exercises)
        self.meal_lookup.update(common_foods)

    def _setup_patterns(self) -> None:
        """Setup regex patterns with validation and normalization"""

        # Sets and reps pattern
        self.patterns.append(SlotPattern(
            name='sets_reps',
            pattern=re.compile(r'(?P<sets>\d+)\s*[x×*]\s*(?P<reps>\d+)', re.IGNORECASE),
            validator=lambda x: (
                SlotValidator.validate_integer_range(int(x['sets']), 1, 50) and
                SlotValidator.validate_integer_range(int(x['reps']), 1, 100)
            )
        ))

        # Weight pattern
        self.patterns.append(SlotPattern(
            name='weight',
            pattern=re.compile(
                r'(?P<weight>\d+(?:\.\d+)?)\s*(?P<unit_weight>kg|kí|ki|kilo|lb|pound|pounds)',
                re.IGNORECASE
            ),
            validator=lambda x: SlotValidator.validate_weight(float(x['weight'])),
            normalizer=lambda x: {
                'weight': float(x['weight']),
                'unit_weight': SlotNormalizer.normalize_weight_unit(x['unit_weight'])
            }
        ))

        # Duration pattern
        self.patterns.append(SlotPattern(
            name='duration',
            pattern=re.compile(
                r'(?P<duration>\d+)\s*(?P<unit_time>s|sec|second|seconds|giây|phút|min|minute|minutes|tiếng|hour|hours|giờ)',
                re.IGNORECASE
            ),
            validator=lambda x: SlotValidator.validate_duration(int(x['duration'])),
            normalizer=lambda x: {
                'duration': int(x['duration']),
                'unit_time': SlotNormalizer.normalize_time_unit(x['unit_time'])
            }
        ))

        # Food quantity pattern
        self.patterns.append(SlotPattern(
            name='quantity',
            pattern=re.compile(
                r'(?P<quantity>\d+(?:\.\d+)?)\s*(?P<unit>g|gram|gam|ml|lít|litre|liter|ly|cốc|cup|bát|chén|bowl|tô)',
                re.IGNORECASE
            ),
            validator=lambda x: SlotValidator.validate_quantity(float(x['quantity'])),
            normalizer=lambda x: {
                'quantity': float(x['quantity']),
                'unit': SlotNormalizer.normalize_food_unit(x['unit'])
            }
        ))

        # Calories pattern
        self.patterns.append(SlotPattern(
            name='kcal',
            pattern=re.compile(r'(?P<kcal>\d+)\s*(?:kcal|calo|calories|cal)', re.IGNORECASE),
            validator=lambda x: SlotValidator.validate_kcal(int(x['kcal'])),
            normalizer=lambda x: {'kcal': int(x['kcal'])}
        ))

        # Target weight pattern
        self.patterns.append(SlotPattern(
            name='target_weight',
            pattern=re.compile(r'(?P<target_weight>\d+(?:\.\d+)?)\s*(?:kg|kí|ki)', re.IGNORECASE),
            validator=lambda x: SlotValidator.validate_weight(float(x['target_weight'])),
            normalizer=lambda x: {'target_weight': float(x['target_weight'])}
        ))

        # Sessions per week pattern
        self.patterns.append(SlotPattern(
            name='sessions_per_week',
            pattern=re.compile(
                r'(?P<sessions_per_week>\d+)\s*(?:lần|buổi|session|sessions).*(?:tuần|week)',
                re.IGNORECASE
            ),
            validator=lambda x: SlotValidator.validate_sessions_per_week(int(x['sessions_per_week'])),
            normalizer=lambda x: {'sessions_per_week': int(x['sessions_per_week'])}
        ))

        # Pain severity pattern
        self.patterns.append(SlotPattern(
            name='severity',
            pattern=re.compile(r'(?P<severity>\d+)(?:/10|\s*điểm|\s*point)', re.IGNORECASE),
            validator=lambda x: SlotValidator.validate_severity(int(x['severity'])),
            normalizer=lambda x: {'severity': int(x['severity'])}
        ))

        # Pain area pattern
        self.patterns.append(SlotPattern(
            name='pain_area',
            pattern=re.compile(
                r'(?P<pain_area>lưng|back|đầu gối|gối|knee|vai|shoulder)',
                re.IGNORECASE
            ),
            normalizer=lambda x: {'pain_area': SlotNormalizer.normalize_pain_area(x['pain_area'])}
        ))

        # Individual sets pattern
        self.patterns.append(SlotPattern(
            name='sets_only',
            pattern=re.compile(r'(?P<sets>\d+)\s*(?:set|sets|bộ)', re.IGNORECASE),
            validator=lambda x: SlotValidator.validate_integer_range(int(x['sets']), 1, 50),
            normalizer=lambda x: {'sets': int(x['sets'])}
        ))

        # Individual reps pattern
        self.patterns.append(SlotPattern(
            name='reps_only',
            pattern=re.compile(r'(?P<reps>\d+)\s*(?:rep|reps|lần)', re.IGNORECASE),
            validator=lambda x: SlotValidator.validate_integer_range(int(x['reps']), 1, 100),
            normalizer=lambda x: {'reps': int(x['reps'])}
        ))

    def _fuzzy_lookup(self, text: str, lookup_set: Set[str]) -> Optional[str]:
        """Fuzzy matching for exercise/food names"""
        text_lower = text.lower()

        # Exact match
        if text_lower in lookup_set:
            return text_lower

        # Substring match
        for item in lookup_set:
            if item in text_lower or text_lower in item:
                return item

        # Word overlap match
        text_words = set(text_lower.split())
        best_match = None
        best_score = 0

        for item in lookup_set:
            item_words = set(item.split())
            if text_words and item_words:
                overlap = len(text_words & item_words)
                score = overlap / max(len(text_words), len(item_words))
                if score >= settings.fuzzy_matching_threshold and score > best_score:
                    best_score = score
                    best_match = item

        return best_match

    def _extract_pattern_slots(self, text: str, intent_patterns: List[str]) -> Dict[str, Any]:
        """Extract slots using patterns for specific intent"""
        slots = {}

        for pattern in self.patterns:
            if pattern.name not in intent_patterns:
                continue

            match = pattern.pattern.search(text)
            if not match:
                continue

            extracted = match.groupdict()

            # Apply validator
            if pattern.validator and not pattern.validator(extracted):
                continue

            # Apply normalizer
            if pattern.normalizer:
                normalized = pattern.normalizer(extracted)
                slots.update(normalized)
            else:
                # Convert types based on pattern name
                for key, value in extracted.items():
                    if key in ['sets', 'reps', 'duration', 'kcal', 'severity', 'sessions_per_week']:
                        slots[key] = int(value)
                    elif key in ['weight', 'quantity', 'target_weight']:
                        slots[key] = float(value)
                    else:
                        slots[key] = value

        return slots

    def _extract_named_entities(self, text: str, intent: str) -> Dict[str, Any]:
        """Extract named entities (exercise/food names)"""
        slots = {}

        if intent == 'log_workout':
            exercise_name = self._fuzzy_lookup(text, self.exercise_lookup)
            if exercise_name:
                slots['exercise_name'] = exercise_name

        elif intent == 'log_meal':
            food_name = self._fuzzy_lookup(text, self.meal_lookup)
            if food_name:
                slots['food_name'] = food_name

        return slots

    def _extract_goal_type(self, text: str) -> Dict[str, Any]:
        """Extract goal type from text"""
        slots = {}
        text_lower = text.lower()

        if any(word in text_lower for word in ['giảm', 'lose', 'weight loss', 'giảm cân', 'diet']):
            slots['goal_type'] = 'weight_loss'
        elif any(word in text_lower for word in ['tăng', 'gain', 'weight gain', 'tăng cân', 'bulk']):
            slots['goal_type'] = 'weight_gain'
        elif any(word in text_lower for word in ['maintain', 'duy trì', 'giữ', 'keep']):
            slots['goal_type'] = 'maintain'

        return slots

    def extract_slots(self, text: str, intent: str) -> Dict[str, Any]:
        """Extract slots based on intent"""
        # Check cache
        cache_key = f"{text}:{intent}"
        if self.enable_caching and cache_key in self._extraction_cache:
            return self._extraction_cache[cache_key]

        try:
            slots = {}

            # Define patterns for each intent
            intent_patterns = {
                'log_workout': ['sets_reps', 'sets_only', 'reps_only', 'weight', 'duration'],
                'log_meal': ['quantity', 'kcal'],
                'set_goal': ['target_weight', 'sessions_per_week'],
                'symptom_report': ['severity', 'pain_area']
            }

            # Extract pattern-based slots
            if intent in intent_patterns:
                pattern_slots = self._extract_pattern_slots(text, intent_patterns[intent])
                slots.update(pattern_slots)

            # Extract named entities
            entity_slots = self._extract_named_entities(text, intent)
            slots.update(entity_slots)

            # Extract goal type for set_goal intent
            if intent == 'set_goal':
                goal_slots = self._extract_goal_type(text)
                slots.update(goal_slots)

            # Cache result
            if self.enable_caching:
                self._extraction_cache[cache_key] = slots

            return slots

        except Exception as e:
            self.logger.error(f"Slot extraction failed for text: '{text}' - Error: {e}")
            raise SlotExtractionException(f"Slot extraction failed: {e}")

    def clear_cache(self) -> None:
        """Clear extraction cache"""
        if self.enable_caching:
            self._extraction_cache.clear()
            self.logger.info("Slot extraction cache cleared")

    def get_stats(self) -> Dict[str, Any]:
        """Get extraction statistics"""
        return {
            'cache_enabled': self.enable_caching,
            'cache_size': len(self._extraction_cache) if self.enable_caching else 0,
            'exercise_count': len(self.exercise_lookup),
            'meal_count': len(self.meal_lookup),
            'pattern_count': len(self.patterns)
        }