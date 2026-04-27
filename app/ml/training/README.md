# Hierarchical ML Training Pipeline

This directory contains the complete training pipeline for the hierarchical machine learning system that predicts refund-performance classes.

## 📋 Overview

The system trains **base models only** (aspect models + organizational model). Overall project scoring at inference time is performed via a **weighted average** of section scores — no meta-model is required.

### Base Models

- **6 Aspect Models** - Each trained on BERT embeddings from one aspect:
  - Marketing
  - Technological
  - Financial
  - Management
  - Socio-Economic
   - Environmental

- **1 Organizational Model** - Trained on numeric organizational features:
  - Profit status
  - Organization type
  - Enterprise type
  - Years operated
  - Total workers
  - iFund amount
  - Total project cost
  - Proponent equity

At **inference time**, the overall project score is the weighted average of all section scores,
using weights defined in `SECTION_DEFS` (see `evaluation/constants.py`).

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Input Data                                │
│  • 6 Aspect BERT Embeddings (independent)                       │
│  • Organizational Numeric Features                              │
│  • Target: rate_of_refund class (low, medium, high)             │
│  • Per-aspect targets (target_*) derived from rate_of_refund    │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Stage 1: Base Models                          │
├──────────────────┬──────────────────┬──────────────────┬────────┤
│ Marketing Model  │ Tech Model       │ Financial Model  │ ...    │
│ Input: Marketing │ Input: Tech      │ Input: Financial │        │
│ BERT Embeddings  │ BERT Embeddings  │ BERT Embeddings  │        │
│ Output: P(target)│ Output: P(target)│ Output: P(target)│        │
└──────────────────┴──────────────────┴──────────────────┴────────┘
                              │
                 ┌────────────┴────────────┐
                 │ Organizational Model    │
                 │ Input: Numeric Features │
                 │ Output: P(target)       │
                 └─────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│            Stage 2: Final Decision Model (Meta-Model)            │
│                                                                  │
│  Input: Concatenated probabilities from all 6 base models       │
│  • P_marketing[low, medium, high]                               │
│  • P_technological[low, medium, high]                           │
│  • P_financial[low, medium, high]                               │
│  • P_management[low, medium, high]                              │
│  • P_socio_economic[low, medium, high]                          │
│  • P_organizational[low, medium, high]                          │
│                                                                  │
│  Output: Final P(target)                                         │
└─────────────────────────────────────────────────────────────────┘
                              ▼
                    Final Prediction + Confidence
```

## 📁 Module Structure

```
training/
├── __init__.py                           # Module exports
├── main.py                               # Main training pipeline
├── data_loader.py                        # Data loading and preprocessing
├── aspect_model_trainer.py               # Aspect-specific model training
├── organizational_model_trainer.py       # Organizational model training
├── champion_store.py                     # Champion-challenger logic
└── config/                               # Training configuration
```

## 🚀 Usage

### Run Complete Training Pipeline

```bash
# From project root
poetry run python app/ml/training/main.py
```

This will:

1. Load and preprocess data
2. Train all 6 aspect models
3. Train the organizational model
4. Apply champion-challenger gate and save winning models

### Output Structure

After training, the following directory structure will be created:

```
trained_models/
├── label_encoder.pkl                    # Global label encoder
├── organizational_scaler.pkl            # Feature scaler
│
├── aspect_models/
│   ├── marketing/
│   │   ├── model.pkl
│   │   ├── config.json
│   │   ├── metrics.json
│   │   └── feature_schema.json
│   ├── technological/
│   ├── financial/
│   ├── management/
│   ├── socio_economic/
│   └── environmental/
│
└── organizational_model/
    ├── model.pkl
    ├── config.json
    ├── metrics.json
    └── feature_schema.json
```

## 📊 Model Selection

For each model type (aspect, organizational, final), multiple classifiers are trained:

- Logistic Regression
- Random Forest
- Gradient Boosting
- Decision Tree
- AdaBoost
- MLP (final model only)

The best performing model is selected based on **F1-weighted score** and saved.

## 🎯 Key Features

### Data Preparation

- **Stratified train-test split** (80/20) to maintain class distribution
- **Independent embeddings** - Each aspect uses its own BERT embeddings
- **Feature scaling** - Organizational features are standardized
- **Missing value handling** - Median imputation for numeric features
- **Categorical encoding** - Label encoding for categorical features

### Training

- **Reproducibility** - All random seeds are fixed (default: 42)
- **Class balancing** - Models use class weights to handle imbalanced data
- **Early stopping** - MLP uses validation set for early stopping
- **Comprehensive metrics** - Accuracy, F1 (macro/weighted), ROC-AUC, per-class metrics

### Model Artifacts

Each model directory contains:

- `model.pkl` - Serialized trained model
- `config.json` - Model configuration and hyperparameters
- `metrics.json` - Evaluation metrics on test set
- `feature_schema.json` - Input feature specifications

## 🔍 Data Requirements

The training pipeline expects a CSV file with the following columns:

**Target:**

- `rate_of_refund` - Numeric refund performance rate used as the primary training target
- `target_marketing`
- `target_technological`
- `target_financial`
- `target_management`
- `target_socio_economic`
- `target_environmental`
- `repayment_rate` - Optional backend payload field for `/retrain`; persisted as `rate_of_refund`

When `rate_of_refund` is present for a row, all `target_*` columns should contain the same class label (`low`/`medium`/`high`) derived from configured thresholds.
When `rate_of_refund` is missing (`NaN`), `target_*` columns should also be missing for that row.

**Aspect Embeddings (BERT):**

- `marketing_bert_embeddings` - String representation of list
- `technological_bert_embeddings`
- `financial_bert_embeddings`
- `management_bert_embeddings`
- `socio_economic_bert_embeddings`
- `environmental_bert_embeddings`

**Organizational Features (Numeric):**

- `profit_status` - Categorical
- `organization_type` - Categorical
- `enterprise_type` - Categorical
- `years_operated` - Numeric
- `total_workers` - Numeric
- `ifund` - Numeric
- `total_project_cost` - Numeric
- `proponent_equity` - Numeric

## 📈 Metrics and Evaluation

All models are evaluated using:

1. **Accuracy** - Overall correct predictions
2. **F1-Score (Macro)** - Unweighted average of per-class F1
3. **F1-Score (Weighted)** - Class-weighted average F1 (used for model selection)
4. **ROC-AUC** - Multi-class AUC using one-vs-rest strategy
5. **Classification Report** - Per-class precision, recall, F1

Results are saved in `metrics.json` for each model.

## 🔄 Inference Pipeline

After training, the inference pipeline works as follows:

1. **Extract features** from input:
   - Generate BERT embeddings for each aspect
   - Extract organizational features

2. **Base model predictions**:
   - Pass each aspect embedding to its respective model → get success score
   - Pass organizational features to organizational model → get success score

3. **Weighted average**:
   - Compute `overall_score = Σ(score × weight) / Σweight` using `SECTION_DEFS` weights
   - Overall confidence = weighted average of confidence scores

4. **Output**:
   - Overall success rate
   - Confidence score
   - Per-section breakdown

## ⚙️ Configuration

Key parameters can be modified in the config files under `config/`:

```python
DATA_PATH = "path/to/processed_nlp_data.csv"
MODELS_DIR = "path/to/trained_models"
RANDOM_STATE = 42
TEST_SIZE = 0.2
```

For model-specific hyperparameters, edit the respective trainer files:

- `aspect_model_trainer.py`
- `organizational_model_trainer.py`

## 🚨 Important Notes

1. **No data leakage** - Train-test splits are created once and used consistently across all models
2. **Independent embeddings** - Each aspect model uses only its own embeddings
3. **Weighted scoring** - The overall project score is computed at inference time as a weighted average using `SECTION_DEFS` weights
4. **Reproducibility** - All random operations use fixed seeds
5. **Class imbalance** - Models use `class_weight="balanced"` to handle imbalanced classes

## 🐛 Troubleshooting

### Missing embeddings

Ensure all aspect embedding columns exist in the CSV:

- `marketing_bert_embeddings`
- `technological_bert_embeddings`
- `financial_bert_embeddings`
- `management_bert_embeddings`
- `socio_economic_bert_embeddings`

### Memory issues

If you encounter memory errors:

- Reduce batch sizes in embedding generation
- Use simpler models (Logistic Regression instead of ensemble methods)
- Reduce `n_estimators` in Random Forest/Gradient Boosting

### Poor performance

- Check class distribution (use `Status_Binary` for binary classification if needed)
- Increase training data if possible
- Try different hyperparameters
- Check for data quality issues (missing values, outliers)

## 📝 Logging

Training progress is logged to:

- **Console** - Real-time progress
- **training.log** - Complete training log

## 🧪 Testing

After training, verify models by:

1. Checking `metrics.json` files for reasonable performance
2. Ensuring all expected files are created
3. Loading models and running test predictions

## 🔗 Related Files

- `/app/ml/data/` - Data preprocessing scripts
- `/app/ml/nlp/` - NLP and BERT embedding generation
- `/trained_models/` - Saved model artifacts

## 📚 References

- Scikit-learn documentation: https://scikit-learn.org/
- BERT embeddings: sentence-transformers library
- Meta-learning: Stacked generalization approach
