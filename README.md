# `loambase-osdk`

Official Python runtime for **LoamBase Foundry OSDK**.

## Installation

```bash
# With Polars DataFrame / Parquet support (recommended)
pip install "loambase-osdk[polars]"

# Minimal install (Pydantic REST queries only)
pip install loambase-osdk
```

## Quick Start

1. Generate strongly typed workspace models with the `osdk` CLI:

```bash
osdk generate --lang python --agents-md --out ./generated_sdk
```

2. Query objects, Polars DataFrames, time-series curves, geospatial shapes, or hosted operators:

```python
import os
from generated_sdk import OntologyClient

client = OntologyClient(
    base_url=os.environ["LOAMBASE_BASE_URL"],
    token=os.environ["LOAMBASE_TOKEN"],
    workspace_id=os.environ["LOAMBASE_WORKSPACE_ID"],
)

df = client.asset_node.to_polars(max_rows=50_000, prefer_parquet=True)
```

Full step-by-step documentation: https://loambase.com/zh/docs/osdk/python
