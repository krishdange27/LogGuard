# LogGuard runtime

The current API accepts an HDFS event sequence in the encoded event format
used by the selected model and dataset. It does not parse arbitrary raw HDFS
log lines.

## Start the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API documentation: http://localhost:8000/docs

## Start the dashboard

In another terminal:

```bash
streamlit run app/dashboard.py
```

## Run tests

```bash
python -m pytest tests -v
```

The API loads the model once at startup. The threshold is read from
`artifacts/experiments/threshold.json`.
