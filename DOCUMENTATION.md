# Technical Documentation

This document describes the implementation contract for the e-commerce user segmentation pipeline. The user-facing setup and quickstart are in [`README.md`](README.md).

## Runtime flow

`main.py` executes the following stages in order.

1. Create the `output/` directory when needed.
2. Load `e-commerce website data sheet.csv` from the directory containing `main.py`.
3. Convert the required numeric columns and reject missing values.
4. Aggregate event rows into one row per `user_id`.
5. Scale the clustering features with `StandardScaler`.
6. Calculate K-Means inertia for `k` values from 2 through 6 and save the elbow chart.
7. Read the selected `k` value from standard input and run K-Means.
8. Build cluster summaries, charts, a PDF report, and CSV exports.

The module calls `main()` when it is executed. The normal entry point is therefore `python main.py`.

## Data contract

The input file must contain these columns.

```text
session_id, user_id, timestamp_utc, event_index, user_action,
product_id, category, brand, price, channel, device_type, region,
traffic_source, time_spent_sec, session_length, interaction_count,
is_conversion, drop_off_flag
```

The pipeline converts these columns to numeric values before aggregation.

```text
price
time_spent_sec
session_length
interaction_count
is_conversion
drop_off_flag
```

Any missing value causes `load_data()` to raise `ValueError`. This keeps the generated segmentation results explicit about data quality instead of silently imputing values.

## User-level feature engineering

`make_user_data()` groups the event table by `user_id` and computes the following fields.

| Feature | Calculation |
| --- | --- |
| `total_conversions` | Sum of `is_conversion` |
| `avg_price` | Mean of `price` |
| `total_interactions` | Number of event records |
| `total_time_spent` | Sum of `time_spent_sec` |
| `num_sessions` | Count of distinct `session_id` values |
| `primary_category` | Most frequent category |
| `primary_device` | Most frequent device type |
| `primary_region` | Most frequent region |
| `primary_traffic_source` | Most frequent traffic source |
| `primary_channel` | Most frequent channel |
| `avg_session_length` | Mean of the maximum recorded length for each user session |
| `count_views` | Count of `view` events |
| `count_clicks` | Count of `click` events |
| `count_add_to_cart` | Count of `add_to_cart` events |
| `count_purchases` | Count of `purchase` events |
| `conversion_rate` | `total_conversions / num_sessions`, clipped to 0 through 1 |
| `avg_time_per_session` | `total_time_spent / num_sessions` |

The seven fields passed to the clustering model are defined by `CLUSTER_FEATURES`.

```text
total_interactions
total_time_spent
conversion_rate
avg_price
avg_session_length
num_sessions
count_add_to_cart
```

## Clustering configuration

The model uses the following fixed settings.

| Setting | Value |
| --- | --- |
| Algorithm | `sklearn.cluster.KMeans` |
| Initialization | `k-means++` |
| Random state | `42` |
| `n_init` | `10` |
| Scaling | `sklearn.preprocessing.StandardScaler` |
| Elbow candidates | `2, 3, 4, 5, 6` |

Cluster centers are inverse-transformed before they are written to `cluster_centers.csv` and the PDF. This makes the center values readable in the original units.

## Output contract

The script writes all generated artifacts to `OUTPUT_DIR`, which defaults to `output/` beside `main.py`.

### CSV files

- `user_segments.csv` contains `user_id`, the seven clustering features, `cluster`, and `cluster_label`.
- `cluster_summary.csv` contains cluster size, share of users, average behavior metrics, and add-to-cart user rate.
- `cluster_centers.csv` contains each cluster label and its center in the original feature scale.

### Charts

The chart filenames are declared in `CHART_FILES`. The generated charts cover the elbow diagnostic, cluster size, conversion rate, interactions, average price, device distribution, and region distribution.

### PDF report

`analysis_report.pdf` includes a processed-data sample, cluster summaries, cluster centers, algorithm settings, and all generated charts. The report date is generated with `date.today()`.

## Implementation notes

- `DATA_FILE` and `OUTPUT_DIR` are absolute paths derived from `PROJECT_DIR`, so execution does not depend on the terminal’s current directory.
- The pipeline uses a non-interactive matplotlib backend and can run in headless environments.
- The selected cluster count is read from standard input. There is currently no command-line argument or configuration file for this value.
- The visualization palette contains six colors. Cluster counts above six require an expanded `CLUSTER_COLORS` list before the chart stage can support them reliably.
- Cluster labels are numeric identifiers. Any business-facing names should be applied after reviewing the generated summaries.

## Extending the project

When changing the input schema, update the data contract, numeric conversion list, aggregation logic, and any output tables that depend on the changed fields. When adding a clustering feature, update `CLUSTER_FEATURES`, the CSV export columns, and the PDF tables together so each output remains consistent.
