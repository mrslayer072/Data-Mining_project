# Customer Segmentation Analysis for E-Commerce Data

## Short Description

This project analyzes an e-commerce dataset and groups users into customer segments using K-Means clustering. The program loads the real CSV file, cleans important columns, creates user-level behavior features, runs clustering, saves charts, and generates a PDF report.

The code is written as one clear Python script: `main.py`.

## Problem This Project Solves

An online store can have many different types of users. Some users browse a lot but do not buy, some users convert quickly, and some users look at higher-priced products. This project helps separate users into groups so the business can choose better marketing strategies for each group.

## Dataset Description

The dataset contains e-commerce event rows. Each row is one user action or transaction event. Important columns include:

| Column | Meaning |
| --- | --- |
| `user_id` | Identifies the user. |
| `session_id` | Identifies the browsing session. |
| `user_action` | Action such as view, click, add_to_cart, or purchase. |
| `price` | Product price connected to the event. |
| `device_type` | Device used by the user. |
| `region` | User region. |
| `traffic_source` | How the user arrived at the store. |
| `time_spent_sec` | Time spent on the event. |
| `session_length` | Length of the session. |
| `is_conversion` | Whether the event converted. |
| `drop_off_flag` | Whether the user dropped off. |

Accepted CSV filenames:

```text
e-commerce_website_data_sheet.csv
e-commerce website data sheet.csv
```

If those exact filenames are not found, the program also tries to find a similar CSV file with `commerce`, `data`, and `sheet` in the filename.

## Python Libraries Used

| Library | Used For |
| --- | --- |
| `pandas` | Loading CSV files and preparing data. |
| `numpy` | Numeric calculations. |
| `scikit-learn` | StandardScaler, K-Means, and clustering scores. |
| `matplotlib` | Saving charts. |
| `seaborn` | Cleaner chart styles and heatmap. |
| `reportlab` | Creating the PDF report. |
| `pillow` | Reading chart image sizes for the PDF. |

## Installation

Open PowerShell in the English project folder:

```powershell
cd "C:\Users\Asus\Desktop\Files\Coding\New Age\Product Ready apps\Asal Datamining Project\english"
```

Install the required packages:

```powershell
python -m pip install -r requirements.txt
```

If you do not want to use `requirements.txt`, install the packages directly:

```powershell
python -m pip install pandas numpy scikit-learn matplotlib seaborn reportlab pillow
```

## How To Run

Run the program from the `english` folder:

```powershell
python main.py
```

The program saves all outputs in:

```text
output/
```

You can also use a custom output folder:

```powershell
$env:OUTPUT_DIR = "C:\temp\segmentation-results"
python main.py
```

## What The Program Does Step By Step

1. Finds the e-commerce CSV file.
2. Loads the dataset with pandas.
3. Checks that all required columns exist.
4. Converts numeric columns safely.
5. Converts `timestamp_utc` to a date/time column if it exists.
6. Prints basic dataset exploration: shape, columns, data types, summary statistics, missing values, conversion rate, and drop-off rate.
7. Groups transaction rows into one row per `user_id`.
8. Creates seven numeric clustering features.
9. Scales the features using `StandardScaler`.
10. Creates an elbow curve for possible values of `k`.
11. Runs K-Means with `k=3`.
12. Adds cluster labels to each user.
13. Creates cluster summaries and business-friendly cluster names.
14. Calculates silhouette score and Davies-Bouldin score.
15. Creates charts.
16. Generates a PDF report.
17. Saves the CSV, text summary, charts, report, and a copy of `main.py`.

## K-Means Clustering In Simple Words

K-Means is a machine learning method that groups similar rows together. In this project, each row is a user. The algorithm starts with three cluster centers because the project uses `k=3`. It assigns each user to the closest center, moves the centers to better positions, and repeats until the groups stop changing much.

The final clusters are given business-friendly names such as:

```text
High-Intent Buyers
Window Shoppers
Low-Engagement Visitors
Premium Browsers
Mid-Funnel Prospects
```

## Why StandardScaler Is Used

K-Means uses distance to decide which users are similar. The project features have different sizes. For example:

- `total_time_spent` can be a large number.
- `conversion_rate` is between 0 and 1.
- `avg_price` uses dollars.

Without scaling, the largest-number columns could control the clustering too much. `StandardScaler` puts the numeric features on a more equal scale before K-Means runs.

## Clustering Features

The model uses these seven features:

| Feature | Meaning |
| --- | --- |
| `total_interactions` | Number of event rows for the user. |
| `total_time_spent` | Total time spent by the user. |
| `conversion_rate` | Conversions divided by sessions. |
| `avg_price` | Average product price connected to the user. |
| `avg_session_length` | Average session length. |
| `num_sessions` | Number of unique sessions. |
| `count_add_to_cart` | Number of add-to-cart actions. |

## Output Files

The program creates these files in `output/`:

| File | Description |
| --- | --- |
| `analysis_report.pdf` | Main PDF report. |
| `user_segments.csv` | User-level data with cluster labels and names. |
| `cluster_summary.txt` | Text summary of cluster statistics and key findings. |
| `main.py` | Copy of the script used to create the output. |
| `elbow_curve.png` | Elbow curve for choosing k. |
| `cluster_sizes.png` | User share by cluster. |
| `conversion_by_cluster.png` | Average conversion rate by cluster. |
| `interactions_by_cluster.png` | User interaction distribution by cluster. |
| `price_by_cluster.png` | Average product price by cluster. |
| `scatter_2d.png` | Interactions vs conversion rate scatter plot. |
| `device_distribution.png` | Device type distribution by cluster. |
| `region_distribution.png` | Region distribution by cluster. |
| `heatmap_metrics.png` | Standardized metric comparison heatmap. |

## Chart Explanations

| Chart | What It Shows |
| --- | --- |
| Elbow curve | Helps compare possible numbers of clusters. |
| Cluster sizes | Shows how many users are in each segment. |
| Conversion by cluster | Shows which segment converts best. |
| Interactions by cluster | Shows how active users are in each segment. |
| Price by cluster | Shows which segment is connected to higher-priced products. |
| 2D scatter plot | Shows users by interactions and conversion rate. |
| Device distribution | Shows device type patterns in each segment. |
| Region distribution | Shows region patterns in each segment. |
| Heatmap metrics | Compares standardized cluster metrics in one chart. |

## PDF Report

The PDF report includes:

1. Title page.
2. Executive summary.
3. Dataset overview.
4. Methodology.
5. Cluster profiles.
6. Visualizations.
7. Comparative analysis.
8. Business insights and recommendations.
9. Technical details.

## Troubleshooting

### `ModuleNotFoundError`

Install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

### CSV file not found

Make sure one accepted CSV filename is in the same folder as `main.py`:

```text
e-commerce_website_data_sheet.csv
e-commerce website data sheet.csv
```

### PDF will not overwrite

Close the old PDF if it is open in a PDF viewer, then run:

```powershell
python main.py
```

### Output files look old

Run the program again, then check the newest files:

```powershell
Get-ChildItem ".\output" | Sort-Object LastWriteTime -Descending
```
