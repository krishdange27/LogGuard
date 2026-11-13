
from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "logguard_requests_total",
    "Total prediction requests",
    ["endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "logguard_request_duration_seconds",
    "Prediction request duration",
)

PREDICTIONS = Counter(
    "logguard_predictions_total",
    "Total predictions",
    ["prediction"],
)

ACTIVE_REQUESTS = Gauge(
    "logguard_active_requests",
    "Currently active prediction requests",
)

SESSIONS_PROCESSED = Counter(
    "logguard_sessions_processed_total",
    "Total HDFS sessions processed",
)

TOKENS_PROCESSED = Counter(
    "logguard_tokens_processed_total",
    "Total encoded tokens processed",
)

PREDICTION_ERRORS = Counter(
    "logguard_prediction_errors_total",
    "Total prediction errors",
    ["error_type"],
)
