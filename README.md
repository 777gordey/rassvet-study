# RASSVET reversal study

Research data ends at 2025-11-14 23:59:59.999 UTC. All timestamps are UTC. A candle index is its right boundary. A prediction at that boundary can first enter at the following bar's open. Funding changes, directional-change confirmation, and previous-period extrema are timestamped when observed.

## Reading an event partition

Use the verified PC marker EVENTS_v1_SYMBOL.json or EVENTS_v2_SYMBOL.json. Each includes the feature-package commit, role, years, and CSV manifest URLs. Check out the specified commit. Each row of the CSV describes one parquet member inside an immutable tar release asset. Use the byte range and SHA-256 to fetch and verify one member. The member index is the join key in feature and barrier tables. Each separate event on the same timestamp has its own direction, threshold and type.

```python
import pandas as pd
from score_job import manifest, get_frame

table = manifest("BTCUSDT", "v1", 2024)
events = get_frame(table, "15m", "events")
features = get_frame(table, "15m", "features")
labels = get_frame(table, "15m", "labels")
examples = events.join(features, on="timestamp", validate="many_to_one")
examples = examples.join(labels, on="timestamp", validate="many_to_one")
```

Features include previous-bar rows for the shift test. Transfer partitions carry feature values and event keys only. Additional timeframes can be joined backward on the latest fully closed observation; no backward fill is permitted. The feature schema and definition references are available through study_features.feature_metadata(timeframe). Missing native data is represented by NaN with availability flags. Stop/target ties take the adverse path. Net labels include funding when recorded. Maker labels are a cost sensitivity conditional on entry; this study does not infer a fill merely because a limit was touched.

See PREREG_STUDY.md and CHART_PROTOCOL.md for the assessment criteria.

