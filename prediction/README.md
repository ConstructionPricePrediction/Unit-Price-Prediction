# Unit Price Model

Training and inference code for construction bid-item unit prices.

```bash
uv run python -m prediction.export_usable_training_rows
uv run python -m prediction.train_unit_price_model
uv run python -m prediction.test_unit_price_model
```

Runtime artifacts are written to `prediction/artifacts/`:

- `unit_price_model.joblib`
- `metadata.json`
- `metrics.json`

Run a prediction with:

```bash
uv run python -m prediction.predict_unit_price
```
