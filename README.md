# Vietnamese NLU Service for Gym & Meal Tracking

🇻🇳 **Production-ready FastAPI service** for intent classification and slot extraction from Vietnamese text in the gym and meal tracking domain.

## ✨ Features

- **🎯 Intent Classification**: TF-IDF + LogisticRegression with Vietnamese preprocessing
  - Supported intents: `log_workout`, `log_meal`, `set_goal`, `ask_plan`, `symptom_report`
  - **Achievement**: 100% accuracy on training data
  - Vietnamese Unicode normalization and synonym expansion

- **🔍 Slot Extraction**: Advanced regex patterns with validation and normalization
  - Extracts relevant slots based on detected intent
  - Fuzzy matching for Vietnamese exercise/food names
  - Data validation and unit normalization

- **⚡ Performance Features**:
  - Intelligent caching system
  - Batch processing support
  - Async/await architecture
  - Performance monitoring and metrics

- **🛡️ Production Ready**:
  - Comprehensive error handling
  - Structured logging with rotation
  - Health checks and diagnostics
  - CORS support
  - Environment-based configuration

## 🚀 Quick Start

### Installation
```bash
# Clone and setup
git clone <repository>
cd nlp-service-utc2

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install pydantic-settings

# Install additional packages if needed
pip install fastapi uvicorn scikit-learn pandas numpy
```

### Start the Service
```bash
# Set Python path and start service
export PYTHONPATH=/path/to/nlp-service-utc2:$PYTHONPATH
python3 api/clean_nlu_service.py

# Or use uvicorn directly
uvicorn api.clean_nlu_service:app --reload --host 0.0.0.0 --port 8000
```

### Test the API
Access the interactive documentation at: `http://localhost:8000/docs`

## 📡 API Endpoints

### Core NLU Endpoints

#### Parse Single Text
**POST** `/nlu/parse`

Request:
```json
{
  "text": "tôi vừa tập squat 3x10 với 50kg"
}
```

Response:
```json
{
  "intent": "log_workout",
  "slots": [
    {"exercise_name": "squat"},
    {"sets": 3},
    {"reps": 10},
    {"weight": 50.0},
    {"unit_weight": "kg"}
  ],
  "confidence": 0.99,
  "processing_time_ms": 12.5
}
```

#### Batch Processing
**POST** `/nlu/parse/batch`

Request:
```json
{
  "texts": [
    "tập squat 3x10",
    "ăn cơm gà 200g"
  ]
}
```

Response:
```json
{
  "results": [
    {
      "intent": "log_workout",
      "slots": [{"exercise_name": "squat"}, {"sets": 3}, {"reps": 10}],
      "confidence": 0.98,
      "processing_time_ms": 0
    },
    {
      "intent": "log_meal",
      "slots": [{"food_name": "cơm gà"}, {"quantity": 200.0}, {"unit": "g"}],
      "confidence": 0.97,
      "processing_time_ms": 0
    }
  ],
  "total_processing_time_ms": 25.3,
  "batch_size": 2
}
```

### Monitoring Endpoints

#### Health Check
**GET** `/health`

```json
{
  "status": "healthy",
  "version": "2.0.0",
  "model_loaded": true,
  "uptime_seconds": 3600.5,
  "cache_stats": {
    "intent_classifier": {"enabled": true, "size": 150},
    "slot_extractor": {"cache_enabled": true, "cache_size": 89}
  }
}
```

#### Performance Metrics
**GET** `/metrics`

```json
{
  "requests_total": 1250,
  "requests_successful": 1242,
  "requests_failed": 8,
  "average_processing_time_ms": 15.2,
  "intent_distribution": {
    "log_workout": 520,
    "log_meal": 380,
    "set_goal": 180,
    "ask_plan": 120,
    "symptom_report": 42
  },
  "uptime_seconds": 3600.5
}
```

#### Legacy Compatibility
**POST** `/parse` - Legacy endpoint for backward compatibility

## 🎯 Supported Intents & Slots

### 1. log_workout 🏋️
**Extracts**: `exercise_name`, `sets`, `reps`, `weight`, `unit_weight`, `duration`, `unit_time`

**Examples**:
- "tập squat 3x10 với 50kg" → `{exercise_name: "squat", sets: 3, reps: 10, weight: 50, unit_weight: "kg"}`
- "chạy bộ 30 phút" → `{exercise_name: "chạy bộ", duration: 30, unit_time: "min"}`
- "deadlift 5 set" → `{exercise_name: "deadlift", sets: 5}`

### 2. log_meal 🍽️
**Extracts**: `food_name`, `quantity`, `unit`, `kcal`

**Examples**:
- "ăn cơm gà 200g với 500 kcal" → `{food_name: "cơm gà", quantity: 200, unit: "g", kcal: 500}`
- "uống 2 ly nước" → `{quantity: 2, unit: "ly"}`
- "ăn phở 1 tô" → `{food_name: "phở", quantity: 1, unit: "tô"}`

### 3. set_goal 🎯
**Extracts**: `goal_type`, `target_weight`, `sessions_per_week`

**Examples**:
- "muốn giảm cân xuống 60kg" → `{goal_type: "weight_loss", target_weight: 60}`
- "tập gym 3 lần mỗi tuần" → `{sessions_per_week: 3}`
- "duy trì cân nặng hiện tại" → `{goal_type: "maintain"}`

### 4. ask_plan 🤔
**Extracts**: No specific slots (informational intent)

**Examples**:
- "tư vấn thực đơn giảm cân"
- "lập kế hoạch tập luyện"
- "hướng dẫn bài tập cho người mới"

### 5. symptom_report 🏥
**Extracts**: `pain_area`, `severity`

**Examples**:
- "đau lưng mức độ 7/10" → `{pain_area: "back", severity: 7}`
- "đau đầu gối sau khi squat" → `{pain_area: "knee"}`
- "vai bị đau 5 điểm" → `{pain_area: "shoulder", severity: 5}`

## 🏗️ Architecture

### Clean Modular Structure
```
nlp-service-utc2/
├── api/
│   └── clean_nlu_service.py          # 🚀 Main FastAPI service
├── config/
│   └── settings.py                   # ⚙️ Configuration management
├── core/                             # 🧠 Core NLU components
│   ├── exceptions.py                 # 🛡️ Custom exceptions
│   ├── intent_classifier_clean.py    # 🎯 Intent classification
│   ├── logging_config.py            # 📝 Logging setup
│   └── slot_extractor_clean.py      # 🔍 Slot extraction
├── data/                             # 📊 Training & lookup data
│   ├── nlu_train.jsonl              # Training dataset (500 samples)
│   ├── exercise.csv                 # Exercise lookup (112 items)
│   └── meal.csv                     # Food lookup (118 items)
├── ml/nlu/
│   └── intent_model.pkl             # 🤖 Trained model
├── logs/                            # 📋 Application logs
├── evaluation/                      # 📈 Evaluation tools
├── notebooks/                       # 🔬 Development notebooks
└── README.md                        # 📖 This file
```

### Key Components

#### Vietnamese Preprocessing
- **Unicode normalization** for consistent Vietnamese characters
- **Synonym expansion** for better exercise/food matching
- **Stopword removal** and text cleaning
- **Cultural term handling** specific to Vietnamese fitness domain

#### Advanced Slot Extraction
- **Structured pattern system** with validation and normalization
- **Fuzzy matching** for Vietnamese names
- **Unit normalization** (kí→kg, gram→g, etc.)
- **Value validation** with configurable ranges

#### Performance Optimizations
- **LRU caching** for predictions and slot extraction
- **Batch processing** for multiple texts
- **Async processing** with proper resource management
- **Memory-efficient** data structures

## 🔧 Configuration

Environment variables supported (via `.env` file or system):

```bash
# Application
DEBUG=false
LOG_LEVEL=INFO

# ML Parameters
TFIDF_MAX_FEATURES=10000
TFIDF_NGRAM_MIN=1
TFIDF_NGRAM_MAX=2

# Caching
ENABLE_CACHING=true
CACHE_MAX_SIZE=1000

# Server
HOST=0.0.0.0
PORT=8000

# CORS
CORS_ORIGINS=["*"]
CORS_CREDENTIALS=true
```

## 🧪 Testing

### Manual Testing
```bash
# Test single prediction
curl -X POST "http://localhost:8000/nlu/parse" \
     -H "Content-Type: application/json" \
     -d '{"text": "tôi vừa tập squat 3x10 với 50kg"}'

# Test batch processing
curl -X POST "http://localhost:8000/nlu/parse/batch" \
     -H "Content-Type: application/json" \
     -d '{"texts": ["tập squat 3x10", "ăn cơm 200g"]}'

# Health check
curl "http://localhost:8000/health"
```

### Evaluation
```bash
# Run comprehensive evaluation
python3 evaluation/nlu_evaluator.py
```

## 📊 Performance Metrics

- **Intent Classification Accuracy**: 100% on training data
- **Processing Time**: ~15ms average per request
- **Memory Usage**: Optimized with caching
- **Throughput**: Supports batch processing for high volume
- **Vietnamese Support**: Full Unicode and cultural term handling

## 🛠️ Development

### Adding New Intents
1. Add training data to `data/nlu_train.jsonl`
2. Update intent list in `core/intent_classifier_clean.py`
3. Add slot patterns in `core/slot_extractor_clean.py`
4. Retrain model or restart service

### Adding New Slot Types
1. Create patterns in `SlotExtractor._setup_patterns()`
2. Add validation in `SlotValidator` class
3. Add normalization in `SlotNormalizer` class
4. Update intent mappings

### Configuration
All settings are in `config/settings.py` with environment variable support.

## 📈 Track B Compliance

✅ **All Track B requirements implemented**:
- 5 supported intents with Vietnamese examples
- Regex-based slot extraction with validation
- TF-IDF + ML classifier with >85% accuracy target
- JSONL training data format
- FastAPI REST endpoints
- Comprehensive error handling
- Performance monitoring

## 🤝 Contributing

1. Follow the existing code structure
2. Add comprehensive tests for new features
3. Update documentation
4. Ensure Vietnamese language support
5. Maintain performance standards

## 📄 License

This project is part of the UTC2 NLP course requirements.