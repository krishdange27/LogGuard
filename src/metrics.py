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
