# API Documentation

## DOST VI DSS ML Service

ML-powered project proposal evaluation service.

**Version:** 0.2.1

---

## Base URL

```
http://localhost:8000
```

---

## Endpoints

### Health Check

**GET /health**

Check if service is running.

**Response:**

```json
{
  "status": "healthy",
  "timestamp": "2026-02-04T12:00:00",
  "version": "0.2.1"
}
```

---

### Evaluation

**POST /api/v1/evaluate**

Evaluate a project proposal and TNA document.

**Headers:**

```
Authorization: Bearer your key
Content-Type: application/json
```

**Request:**

```json
{
  "proposal_content": "base64_encoded_proposal_content",
  "tna_content": "base64_encoded_tna_content"
}
```

**Response:**

```json
{
  "proponent": {
    "name": "Tech Innovations Inc.",
    "address": "123 Innovation St., Tech City",
    "email": "contact@techinnovations.com",
    "contact_number": "+63-917-123-4567"
  },
  "project": {
    "project_title": "AI-Powered Agricultural System",
    "budget": "5,000,000.00",
    "duration": "24 months",
    "sector": "Agriculture & Technology"
  },
  "sections": [
    {
      "section_name": "Technical Viability",
      "section_id": "tech-001",
      "success_score": 82.5,
      "confidence_score": 88.0,
      "explanation": {
        "reasoning": "Strong technical foundation with proven methodologies",
        "key_insights": "Innovative approach with realistic implementation plan"
      },
      "recommendations": [
        {
          "category": "Technical",
          "impact_level": "High Impact",
          "title": "Strengthen Technical Documentation",
          "description": "Enhance technical specifications and diagrams",
          "display_order": 1,
          "action_items": [
            {
              "description": "Add detailed system architecture diagrams",
              "display_order": 1
            }
          ]
        }
      ],
      "model_version": {
        "model_name": "project-evaluator",
        "version_tag": "v1.0.0",
        "storage_path": "/models/evaluator-v1"
      }
    }
  ],
  "meta_evaluation": {
    "overall_success_rate": 78.5,
    "overall_confidence": 85.0,
    "status_label": "Recommended with Conditions",
    "recommendationSummary": "The project shows strong potential with some areas requiring attention."
  },
  "analysis_summary": {
    "strengths": "Strong technical approach with innovative solutions and experienced team.",
    "areas_for_attention": "Budget justification needs more detail. Timeline may be optimistic.",
    "market_assessment": "Good market potential with growing demand in the sector."
  }
}
```

---

### Retrain

**POST /api/v1/retrain**

Append new labeled records into engineered training data and trigger model retraining.

**Headers:**

```
Authorization: Bearer your key
Content-Type: application/json
```

**Request:**

```json
{
  "records": [
    {
      "features": {
        "profit_status": "For-Profit",
        "organization_type": "Cooperative",
        "enterprise_type": "Micro",
        "years_operated": 5,
        "total_workers": 12,
        "ifund": 150000,
        "total_project_cost": 500000,
        "proponent_equity": 35000,
        "marketing_aspect": "Market demand is growing based on survey results.",
        "technological_aspect": "Proposed process is mature and locally adoptable.",
        "financial_aspect": "Cash flow projection is conservative and realistic.",
        "management_aspect": "Team has prior implementation experience.",
        "socio_economic_aspect": "Project can increase local income opportunities.",
        "environmental_aspect": "Waste mitigation plan is included."
      },
      "labels": {
        "marketing_aspect": null,
        "technological_aspect": "medium",
        "financial_aspect": "high",
        "management_aspect": "medium",
        "socio_economic_aspect": null,
        "environmental_aspect": "high",
        "repayment_rate": 96.5
      }
    }
  ]
}
```

**Label fallback behavior:**

- Per-aspect labels (`*_aspect`) are optional.
- If any per-aspect label is `null`, `repayment_rate` is required.
- Missing per-aspect labels are auto-assigned using `TargetConfig.classify_rate_of_refund(repayment_rate)`.
- If both a per-aspect label and `repayment_rate` are `null`, the request fails validation.
- `repayment_rate` is persisted as `rate_of_refund` in the appended training row.

**Feature-engineering behavior:**

- Incoming organizational fields are transformed using the fitted `organizational_scaler.pkl` artifact.
- Incoming aspect texts are embedded with BERT and reduced using fitted PCA artifacts in `trained_models/pca_models/`.
- The endpoint appends directly to `app/ml/data/csvs/engineered_features.csv`.

**Response:**

```json
{
  "success": true,
  "rows_appended": 1,
  "message": "Training completed successfully.",
  "stdout": "...",
  "stderr": null
}
```

---

### Feedback

**POST /api/v1/feedback**

Submit feedback on an evaluation.

**Headers:**

```
Authorization: Bearer your key
Content-Type: application/json
```

**Request:**

```json
{
  "project_id": "PROJ-2026-001",
  "user_id": "user-123",
  "rating": 4,
  "comments": "Very helpful evaluation",
  "evaluation_helpful": true,
  "agree_with_evaluation": true,
  "lacking_sections": [
    {
      "section_name": "Financial Viability",
      "priority": "HIGH"
    }
  ]
}
```

**Response:**

```json
{
  "feedback_id": "fb-12345-67890",
  "project_id": "PROJ-2026-001",
  "submitted_at": "2026-02-04T12:00:00",
  "status": "received"
}
```

---

## Authentication

All endpoints (except `/health`, `/`) require API key authentication:

```
Authorization: Bearer your key
```

---

## Error Responses

**400 Bad Request:**

```json
{
  "detail": "Invalid input: missing required field"
}
```

**401 Unauthorized:**

```json
{
  "detail": "Invalid or missing API key"
}
```

**500 Internal Server Error:**

```json
{
  "detail": "Internal processing error"
}
```

---

## Interactive Documentation

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
