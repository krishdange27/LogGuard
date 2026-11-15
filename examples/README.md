# LogGuard — Example HDFS Sequences

This directory contains two real encoded HDFS event sequences
from the `honicky/hdfs-logs-encoded-blocks` test dataset.

## Example files

| File | Ground truth | LogGuard prediction |
|---|---|---|
| `normal_sequence.txt` | Normal | Normal |
| `anomaly_sequence.txt` | Anomaly | Anomaly |

## Understanding the input

LogGuard expects HDFS event sequences in the encoded format
used by its pretrained model.

The sequences contain special separators such as `<|sep|>`
followed by encoded event information.

These are not raw HDFS log lines. Arbitrary plain-text logs
are not supported by the current prediction interface.

## How to test

1. Start LogGuard using Docker Compose.
2. Open http://localhost:8501.
3. Navigate to Log Analysis.
4. Copy the contents of either example file.
5. Paste the sequence into the input box.
6. Click Analyze to see the prediction and anomaly score.

## Observed API results

Detection threshold: `0.570353`

| Example | Ground truth | Anomaly score | Prediction |
|---|---|---:|---|
| Normal | Normal | 0.310592 | Normal |
| Anomaly | Anomaly | 1.217885 | Anomaly |

Both examples were tested against the running LogGuard API.
These are illustrative examples, not a guarantee that every
anomalous sequence will be detected.
