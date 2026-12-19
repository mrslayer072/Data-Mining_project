# E-Commerce User Segmentation with K-Means

This project turns e-commerce activity logs into user-level behavior profiles and groups similar users with K-Means clustering. It produces reusable CSV exports, presentation-ready charts, and a PDF analysis report.

## Overview

The supplied dataset contains one row per website event. The pipeline validates the numeric fields, aggregates events by user, engineers behavioral features, scales the clustering inputs, and assigns each user to a cluster.

The workflow is implemented in Python with pandas, scikit-learn, matplotlib, seaborn, and ReportLab.

## What the project produces

- User segments based on interaction, time, conversion, price, session, and add-to-cart behavior
- An elbow curve for comparing candidate cluster counts from 2 through 6
- Cluster summaries and cluster centers in the original feature scale
- Charts for cluster size, conversion, interactions, price, device, and region
- A PDF report containing the processed data sample, cluster results, settings, and charts

## Workflow

1. Load the CSV file and convert required numeric columns.
2. Stop if the input contains missing values.
3. Aggregate event records into one record per user.
4. Create user behavior features.
5. Standardize the clustering features with `StandardScaler`.
6. Generate an elbow curve for `k = 2` through `k = 6`.
7. Ask for the desired cluster count and run K-Means.
8. Summarize the clusters and generate visualizations.
9. Save CSV exports and a PDF report in `output/`.

## Repository layout

| Path | Description |
| --- | --- |
| `main.py` | End-to-end data preparation, clustering, visualization, and export pipeline |
| `e-commerce website data sheet.csv` | Supplied event-level input dataset |
| `requirements.txt` | Python dependencies |
| `DOCUMENTATION.md` | Technical reference for the data contract and implementation |
| `output/` | Generated CSV files, charts, and the PDF report |
| `.gitignore` | Local files and Python artifacts excluded from version control |

## Dataset

The included sample contains 2,999 event rows, 18 columns, 499 users, and 513 sessions.

The script expects the following columns.

| Column | Description |
| --- | --- |
| `session_id` | Identifier for a website session |
| `user_id` | Identifier for a user |
| `timestamp_utc` | UTC timestamp for the event |
| `event_index` | Event order within a session |
| `user_action` | Event action such as `view`, `click`, `add_to_cart`, or `purchase` |
| `product_id` | Product identifier |
| `category` | Product category |
| `brand` | Product brand |
| `price` | Product price |
| `channel` | Channel such as app or web |
| `device_type` | Device used for the event |
| `region` | User region or country code |
| `traffic_source` | Acquisition source |
| `time_spent_sec` | Time spent on the event in seconds |
| `session_length` | Number of events in the session |
| `interaction_count` | Interaction count recorded for the event |
| `is_conversion` | Numeric conversion indicator |
| `drop_off_flag` | Numeric drop-off indicator |

## Engineered clustering features

K-Means uses these user-level features.

| Feature | Meaning |
| --- | --- |
| `total_interactions` | Number of event records for the user |
| `total_time_spent` | Total event time for the user |
| `conversion_rate` | Conversions divided by the user’s session count |
| `avg_price` | Mean product price associated with the user’s events |
| `avg_session_length` | Mean session length across the user’s sessions |
| `num_sessions` | Number of distinct sessions |
| `count_add_to_cart` | Number of add-to-cart events |

## Setup

Use Python 3.9 or later.

Create and activate a virtual environment from the project directory.

```bash
python -m venv .venv
```

On Windows PowerShell, activate it with

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with

```bash
source .venv/bin/activate
```

Install the dependencies.

```bash
python -m pip install -r requirements.txt
```

## Run the analysis

Run the pipeline from the project directory.

```bash
python main.py
```

When prompted, enter a cluster count. A value from 2 through 6 is recommended for the supported workflow.

```text
Enter the number of clusters (k): 3
```

The input CSV is resolved relative to `main.py`, so it must remain beside the script unless `DATA_FILE` is changed in the source. Existing files in `output/` are overwritten by each successful run.

## Generated files

| File | Description |
| --- | --- |
| `output/user_segments.csv` | One row per user with engineered features and cluster assignments |
| `output/cluster_summary.csv` | Cluster size and average behavior metrics |
| `output/cluster_centers.csv` | Cluster centers converted back to the original feature scale |
| `output/analysis_report.pdf` | Combined report with tables, algorithm settings, and charts |
| `output/elbow_curve.png` | Inertia across candidate cluster counts |
| `output/cluster_sizes.png` | User distribution by cluster |
| `output/conversion_by_cluster.png` | Average conversion rate by cluster |
| `output/interactions_by_cluster.png` | Interaction distribution by cluster |
| `output/price_by_cluster.png` | Average product price by cluster |
| `output/device_distribution.png` | Device mix by cluster |
| `output/region_distribution.png` | Region mix by cluster |

## Interpreting the results

Cluster numbers are identifiers assigned by the algorithm. They do not carry an inherent business meaning. Use `cluster_summary.csv`, `cluster_centers.csv`, and the charts to profile each cluster before giving it a descriptive name.

The elbow curve is a diagnostic aid for comparing candidate values of `k`. It does not choose a value automatically. The selected value is entered interactively when the script runs.

## Reproducibility

The K-Means configuration uses `k-means++` initialization, `random_state=42`, and `n_init=10`. With the same input data and cluster count, the clustering step is designed to produce repeatable assignments. The PDF includes the generation date, so that field changes between runs.

## Troubleshooting

### A dependency cannot be imported

Confirm that the virtual environment is active and reinstall the dependencies.

```bash
python -m pip install -r requirements.txt
```

### The input file cannot be found

Confirm that `e-commerce website data sheet.csv` is in the same directory as `main.py` and that the filename matches exactly.

### The script reports a missing column or missing values

Compare the CSV header with the dataset contract in this README. The current pipeline expects all 18 columns and fails fast when required numeric data is missing.

### The chart step fails after entering a large cluster count

Use a value from 2 through 6. The current visualization palette contains six cluster colors.

## Further documentation

See [`DOCUMENTATION.md`](DOCUMENTATION.md) for the implementation details, output contract, and extension guidance.
