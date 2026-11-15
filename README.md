# LogGuard 🛡️
### HDFS Log Anomaly Detection Using AIOps

LogGuard is an HDFS log anomaly-detection application that uses a pretrained language model to identify anomalous behaviour in encoded HDFS event sequences. It provides a REST API, an interactive Streamlit dashboard, experiment tracking and operational monitoring.

## Overview

LogGuard evaluates an encoded HDFS event sequence using token-level negative log-likelihood (NLL). The resulting anomaly score is compared against a calibrated threshold to classify the sequence as **Normal** or **Anomaly**.

**Model:** `honicky/pythia-14m-hdfs-logs`  
**Dataset:** `honicky/hdfs-logs-encoded-blocks`  
**Detection threshold:** `0.5703533100632002`

## Key Features

- HDFS event-sequence anomaly detection using a pretrained model.
- FastAPI backend for prediction and health endpoints.
- Streamlit dashboard for interactive analysis.
- Built-in demonstration sequences.
- Validation-based threshold calibration.
- DVC pipeline for score preparation, calibration and evaluation.
- MLflow experiment tracking.
- Prometheus metrics collection and Grafana visualization.
- Docker Compose deployment.

## Architecture

[View System Architecture (PDF)](docs/Architecture.pdf)

The platform consists of five services:

| Component | Responsibility |
|---|---|
| Streamlit | User interface and sequence analysis |
| FastAPI | Prediction API and model inference |
| MLflow | Experiment tracking and artifacts |
| Prometheus | Application metrics collection |
| Grafana | Monitoring dashboards |

The frontend communicates with the backend through REST API requests. Prometheus collects backend metrics, which Grafana visualizes.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| Model | Hugging Face Transformers, PyTorch |
| API | FastAPI, Pydantic |
| Frontend | Streamlit |
| Data processing | Pandas, NumPy |
| Experiment tracking | MLflow |
| Pipeline management | DVC |
| Monitoring | Prometheus, Grafana |
| Deployment | Docker, Docker Compose |

## Dashboard

### Overview

![Dashboard Overview](docs/screenshots/01-dashboard-overview.png)

### Log Analysis

Users can enter an encoded HDFS event sequence manually or load a built-in demonstration sequence.

![Log Analysis](docs/screenshots/02-log-analysis-input.png)

### Prediction Results

**Normal prediction**

![Normal Prediction](docs/screenshots/03-normal-prediction.png)

**Anomaly prediction**

![Anomaly Prediction](docs/screenshots/04-anomaly-prediction.png)

The model compares the sequence's anomaly score against the calibrated threshold:

- Score below threshold: Normal
- Score greater than or equal to threshold: Anomaly

## Model Evaluation

The following results were obtained using the calibrated threshold on the test set.

| Metric | Test Result |
|---|---:|
| ROC-AUC | 0.8062 |
| PR-AUC | 0.3914 |
| Precision | 0.8972 |
| Recall | 0.3622 |
| F1-score | 0.5161 |
| Accuracy | 0.9804 |

The model achieves high precision but has lower anomaly recall. Consequently, some anomalous sequences may be classified as Normal.

## Experiment Tracking — MLflow

MLflow records experiment parameters, evaluation metrics and artifacts.

![MLflow Experiments](docs/screenshots/05-mlflow-experiments.png)

![MLflow Run Metrics](docs/screenshots/06-mlflow-run-metrics.png)

![MLflow Parameters](docs/screenshots/07-mlflow-parameters.png)

## Monitoring

Prometheus collects application-level metrics, including prediction requests, prediction distribution and request duration.

![Prediction Requests](docs/screenshots/08-prometheus-requests.png)

![Prediction Distribution](docs/screenshots/09-prometheus-predictions.png)

![Request Latency](docs/screenshots/10-prometheus-latency.png)

Grafana provides a consolidated monitoring dashboard.

![Grafana Dashboard](docs/screenshots/11-grafana-dashboard.png)

## Installation and Usage

### Prerequisites

- Git
- Docker
- Docker Compose
- Internet connection for the initial image build and model download

### Clone the repository

```bash
git clone https://github.com/krishdange27/LogGuard.git
cd LogGuard
```

### Start the application

```bash
docker compose up -d --build
```

### Verify services

```bash
docker compose ps
```

All five services should be running.

![Docker Services](docs/screenshots/12-docker-services.png)

### Access the services

| Service | URL |
|---|---|
| LogGuard Dashboard | http://localhost:8501 |
| FastAPI Documentation | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

### Stop the application

```bash
docker compose down
```

This stops the services while preserving persistent volumes.

## API Reference

### Health Check

`GET /health`

Checks backend availability.

### Model Information

`GET /model-info`

Returns model configuration, threshold and supported input format.

### Prediction

`POST /predict`

Request:

```json
{
  "event_sequence": "<|sep|>0 ... <|sep|>6 ..."
}
```

Response:

```json
{
  "anomaly_score": 0.310592,
  "threshold": 0.570353,
  "prediction": "Normal"
}
```

The values above illustrate the response structure.

## Example Sequences

The `examples/` directory contains real encoded HDFS event sequences from the test dataset.

| File | Ground-truth label | Observed prediction |
|---|---|---|
| `normal_sequence.txt` | Normal | Normal |
| `anomaly_sequence.txt` | Anomaly | Anomaly |

See [Examples README](examples/README.md) for input format details and observed results.

**Note:** The application currently accepts encoded HDFS event sequences, not arbitrary raw HDFS log lines.

## Project Documentation

Detailed project documents are available in the `docs/` directory.

- [System Architecture](docs/Architecture.pdf)
- [High-Level Design](docs/HLD.pdf)
- [Low-Level Design](docs/LLD.pdf)
- [Test Plan and Test Cases](docs/Test_Plan.pdf)
- [User Manual](docs/User_Manual.pdf)

## Limitations

- Input must follow the model's encoded HDFS event format.
- The current interface does not convert raw HDFS log lines into encoded sequences.
- The pretrained model is used for inference; this application does not perform model fine-tuning.
- The test results show that anomaly recall can be improved further.

## Repository Structure

```text
LogGuard/
├── app/                    # Streamlit frontend and API schemas
├── configs/                # Configuration files
├── docs/                   # Project documentation and screenshots
├── examples/               # Encoded HDFS example sequences
├── monitoring/             # Prometheus and Grafana configuration
├── scripts/                # Data preparation and evaluation scripts
├── src/                    # Model preprocessing and scoring
├── tests/                  # Automated tests
├── artifacts/              # Evaluation and calibration artifacts
├── docker-compose.yml
├── Dockerfile.backend
├── Dockerfile.frontend
├── dvc.yaml
├── params.yaml
└── requirements.txt
```

## License

This repository is intended for academic project and demonstration purposes.
