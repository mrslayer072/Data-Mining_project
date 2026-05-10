# Customer Segmentation With K-Means Clustering

This project reads ecommerce website activity data from a CSV file, turns many raw website events into one row per customer, scales the numeric customer features, uses K-Means clustering to assign each customer to a cluster, creates charts, and exports factual results.

The project is intentionally written in a direct, beginner-friendly style. It assumes the provided dataset has the expected columns and structure. It does not try to recover from corrupted files, does not use hidden fallback paths, and does not add advice text or manually written interpretations to the exported reports.

The exported results contain data-derived information only:

- samples of the dataset
- customer-level clustered data
- cluster labels such as `Cluster 0`, `Cluster 1`, and `Cluster 2`
- cluster counts
- cluster centers
- numeric cluster summaries
- charts generated from the data

It does not export hardcoded customer names, hardcoded behavior explanations, action sections, or advice text.

## Table Of Contents

1. [Project Overview](#project-overview)
2. [Absolute Basics](#absolute-basics)
3. [Libraries Used](#libraries-used)
4. [Project Files](#project-files)
5. [Dataset Structure](#dataset-structure)
6. [Full Data Flow](#full-data-flow)
7. [Step 1: Data Loading And Missing Data Check](#step-1-data-loading-and-missing-data-check)
8. [Step 2: Customer-Level Aggregation](#step-2-customer-level-aggregation)
9. [Step 3: Feature Selection](#step-3-feature-selection)
10. [Step 4: Feature Scaling](#step-4-feature-scaling)
11. [Step 5: Elbow Method](#step-5-elbow-method)
12. [Step 6: K-Means Clustering](#step-6-k-means-clustering)
13. [Step 7: Cluster Summaries](#step-7-cluster-summaries)
14. [Step 8: Charts](#step-8-charts)
15. [Step 9: Exporting Results](#step-9-exporting-results)
16. [Important Syntax Explained](#important-syntax-explained)
17. [Output Files](#output-files)
18. [How To Run The Project](#how-to-run-the-project)
19. [How To Modify The Project Later](#how-to-modify-the-project-later)
20. [Final Summary](#final-summary)

## Project Overview

The goal of this project is customer segmentation.

Customer segmentation means dividing customers into groups based on measurable behavior. In this project, customers are grouped by numeric activity patterns from an ecommerce website, such as:

- how many interactions they had
- how much total time they spent
- their conversion rate
- their average viewed or purchased price
- their average session length
- how many sessions they had
- how many times they added items to cart

The project uses K-Means clustering. K-Means is an unsupervised machine learning algorithm. "Unsupervised" means the dataset does not already contain the correct answer. The code is not told "this customer belongs to group A" or "this customer belongs to group B". Instead, K-Means looks at the numeric feature values and finds groups of customers that are close to each other.

The final cluster labels are algorithmic labels only:

```text
Cluster 0
Cluster 1
Cluster 2
```

These labels are not business names. They do not automatically describe customer value or customer behavior. A cluster label only means the algorithm placed those customers in the same numeric group.

## Absolute Basics

### What Is A CSV File?

A CSV file is a plain text file that stores table data.

CSV stands for comma-separated values. Each row is usually one line of text. Values inside the row are separated by commas.

Example:

```csv
user_id,session_id,price,user_action
U001,S001,29.99,view
U001,S001,29.99,add_to_cart
U002,S002,15.50,view
```

This CSV has:

- 4 columns: `user_id`, `session_id`, `price`, `user_action`
- 3 data rows
- one header row at the top

The header row names the columns.

### What Is A Dataset?

A dataset is a collection of data used for analysis.

In this project, the dataset is ecommerce website activity data. Each row describes one recorded event or interaction, such as a customer viewing a product, clicking something, adding an item to cart, or making a purchase.

### What Are Rows And Columns?

A table is made from rows and columns.

Rows go across the table. Columns go down the table.

Example:

| user_id | session_id | user_action | price |
|---|---|---|---:|
| U001 | S001 | view | 29.99 |
| U001 | S001 | add_to_cart | 29.99 |
| U002 | S002 | view | 15.50 |

In this example:

- each row is one website event
- `user_id` is a column
- `session_id` is a column
- `user_action` is a column
- `price` is a column

### What Is A DataFrame?

A DataFrame is pandas' main table object.

You can think of a DataFrame as a spreadsheet inside Python. It has:

- rows
- columns
- column names
- values

When this project runs:

```python
data = pd.read_csv(DATA_FILE)
```

pandas reads the CSV file and returns a DataFrame. The variable `data` stores that DataFrame.

### What Is Customer Segmentation?

Customer segmentation means grouping customers by similarities.

For example, imagine three customers:

| user_id | total_interactions | total_time_spent | conversion_rate |
|---|---:|---:|---:|
| U001 | 30 | 600 | 0.30 |
| U002 | 28 | 580 | 0.25 |
| U003 | 3 | 40 | 0.00 |

Customers `U001` and `U002` look similar because they both have many interactions and high time spent. Customer `U003` looks different. A clustering algorithm may place `U001` and `U002` in one cluster and `U003` in another.

### What Is Clustering?

Clustering is the process of grouping rows based on similarity.

The algorithm looks at numbers. Rows with similar numbers are placed closer together. Rows with very different numbers are placed farther apart.

In this project, each customer becomes one row, and the clustering algorithm groups those customer rows.

### What Is K-Means?

K-Means is a clustering algorithm.

The "K" means the number of clusters you ask for. This project uses:

```python
n_clusters=3
```

That means K-Means will create 3 clusters.

The word "means" refers to averages. K-Means creates cluster centers. Each center is like the average point of one cluster. The algorithm repeatedly:

1. places customers near the closest cluster center
2. recalculates the centers
3. repeats until the clusters settle

A simple example with one feature:

| customer | interactions |
|---|---:|
| A | 2 |
| B | 3 |
| C | 30 |
| D | 32 |

If `K=2`, K-Means may create:

- one cluster around 2 and 3
- one cluster around 30 and 32

Real K-Means usually uses several features at the same time, not just one.

### What Is Unsupervised Learning?

Machine learning can be supervised or unsupervised.

Supervised learning uses known answers during training. For example, a dataset might already say whether each email is spam or not spam.

Unsupervised learning does not use known answers. The algorithm searches for patterns by itself.

This project is unsupervised because the dataset does not already say which customer belongs to which segment.

### What Are Features?

Features are the input columns used by the machine learning algorithm.

In this project, the K-Means features are:

```python
CLUSTER_FEATURES = [
    "total_interactions",
    "total_time_spent",
    "conversion_rate",
    "avg_price",
    "avg_session_length",
    "num_sessions",
    "count_add_to_cart",
]
```

These are numeric columns created after grouping events by `user_id`.

### Why Numeric Features Are Used

K-Means measures distance.

Distance works naturally with numbers:

```text
distance between 10 and 12 = small
distance between 10 and 100 = large
```

But distance does not naturally work with raw words:

```text
distance between "android" and "ios" = ?
distance between "Groceries" and "Electronics" = ?
```

Because of that, this project sends only numeric features into K-Means.

### What Is Scaling?

Scaling means changing numeric columns so they are on a comparable scale.

Example:

| feature | possible values |
|---|---:|
| total_time_spent | 10 to 5000 |
| conversion_rate | 0 to 1 |

Without scaling, `total_time_spent` has much larger numbers than `conversion_rate`. K-Means could pay too much attention to the larger-number column just because its units are larger.

Scaling fixes this by converting the values into standardized values.

This project uses:

```python
StandardScaler()
```

StandardScaler changes each feature so it has roughly:

- average value near 0
- standard deviation near 1

You do not need advanced math to understand the purpose. The main idea is: scaling makes columns more fair to compare.

### What Does Clustering Output Mean?

After K-Means runs, each customer receives a cluster number.

Example:

| user_id | total_interactions | conversion_rate | cluster | cluster_label |
|---|---:|---:|---:|---|
| U001 | 30 | 0.30 | 0 | Cluster 0 |
| U002 | 3 | 0.00 | 1 | Cluster 1 |
| U003 | 15 | 0.10 | 2 | Cluster 2 |

The number itself is only an ID. `Cluster 0` is not automatically better or worse than `Cluster 1`. It is simply one group found by the algorithm.

## Libraries Used

The project uses several Python libraries. A library is code written by other developers that you import and use instead of writing everything yourself.

### pathlib And Path

`pathlib` is a standard Python library for working with file paths.

This project imports:

```python
from pathlib import Path
```

`Path` helps build file locations in a cleaner way than writing long strings manually.

The project uses:

```python
PROJECT_DIR = Path(__file__).resolve().parent
```

This means:

- `__file__` is the current Python file
- `Path(__file__)` turns that file location into a Path object
- `.resolve()` converts it into an absolute path
- `.parent` gets the folder that contains the file

So `PROJECT_DIR` becomes the folder where `main.py` is located.

Then the project builds paths like this:

```python
DATA_FILE = PROJECT_DIR / "e-commerce website data sheet.csv"
OUTPUT_DIR = PROJECT_DIR / "output"
```

The `/` operator is special for `Path` objects. It joins paths.

Example:

```python
PROJECT_DIR / "output"
```

means "the output folder inside the project folder".

### shutil

`shutil` is a standard Python library for file operations.

This project uses it to copy the current script into the output folder:

```python
shutil.copy2(Path(__file__).resolve(), OUTPUT_DIR / "main.py")
```

That creates an exported copy of the script that produced the results.

### date

The project imports:

```python
from datetime import date
```

`date.today()` is used in the generated PDF report to show when the report was created.

### pandas

pandas is the main data table library used by this project.

The project imports it like this:

```python
import pandas as pd
```

`pd` is a short nickname. Instead of typing `pandas.read_csv()`, the code can type:

```python
pd.read_csv()
```

pandas is used to:

- read the CSV file
- store the dataset as a DataFrame
- count missing values
- convert numeric columns
- group rows by `user_id`
- calculate sums, means, and counts
- create cross-tab tables
- export CSV files

### numpy

NumPy is a numeric computing library.

The project imports:

```python
import numpy as np
```

This project uses NumPy for numeric operations such as creating chart positions:

```python
x_positions = np.arange(len(summary))
```

`np.arange()` creates an array of numbers. If the summary has 3 rows, it creates:

```text
[0, 1, 2]
```

These numbers can be used as positions on a chart.

### matplotlib

Matplotlib is a charting library.

The project imports:

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
```

`matplotlib.use("Agg")` tells matplotlib to create image files without needing a visible desktop window. This is useful when the code saves charts as PNG files.

`pyplot` is imported as `plt`. It provides chart functions like:

```python
plt.figure()
plt.plot()
plt.bar()
plt.savefig()
plt.close()
```

### seaborn

Seaborn is another charting library built on top of matplotlib.

The project imports:

```python
import seaborn as sns
```

Seaborn makes some statistical charts easier and cleaner. This project uses it for charts such as boxplots.

### Pillow

Pillow is an image library.

The project imports:

```python
from PIL import Image as PILImage
```

The generated PDF needs chart images to fit neatly on the page. Pillow is used to read image dimensions before placing charts into the PDF.

### ReportLab

ReportLab is a library for creating PDF files with Python.

This project uses ReportLab to create:

```text
output/analysis_report.pdf
```

ReportLab provides objects such as:

- `SimpleDocTemplate` for building the PDF file
- `Paragraph` for text
- `Table` for tables
- `Image` for chart images
- `Spacer` for spacing
- `PageBreak` for starting a new page

The PDF contains factual sections only: dataset overview, previews, cluster summaries, cluster centers, algorithm settings, and charts.

### scikit-learn

scikit-learn is a machine learning library.

This project uses:

```python
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
```

`StandardScaler` scales numeric features.

`KMeans` performs the clustering.

`silhouette_score` and `davies_bouldin_score` calculate numeric clustering quality metrics. These scores are exported as factual algorithm metrics, not as business interpretation.

## Project Files

The important project files are:

| Path | Purpose |
|---|---|
| `main.py` | Main Python script. Runs the full pipeline. |
| `e-commerce website data sheet.csv` | Input dataset. |
| `output/` | Folder where generated charts, CSVs, text, PDF, and script copy are saved. |
| `README.md` | This documentation. |

The project directly loads this expected dataset file:

```python
DATA_FILE = PROJECT_DIR / "e-commerce website data sheet.csv"
```

It does not search for multiple alternate filenames. If the expected file is missing, Python/pandas will fail naturally.

## Dataset Structure

The input dataset is event-level ecommerce data.

Event-level means one row is one website event, not one customer.

A simplified example:

| session_id | user_id | user_action | price | time_spent_sec | is_conversion |
|---|---|---|---:|---:|---:|
| S001 | U001 | view | 19.99 | 12 | 0 |
| S001 | U001 | add_to_cart | 19.99 | 20 | 0 |
| S001 | U001 | purchase | 19.99 | 30 | 1 |
| S002 | U002 | view | 49.99 | 10 | 0 |

The real dataset contains columns such as:

| Column | Meaning |
|---|---|
| `session_id` | ID for a browsing session. |
| `user_id` | ID for the customer/user. |
| `timestamp_utc` | Time when the event happened, stored in UTC time. |
| `event_index` | Order number of the event inside a session. |
| `user_action` | Action such as view, click, add_to_cart, or purchase. |
| `product_id` | ID of the product involved in the event. |
| `category` | Product category. |
| `brand` | Product brand. |
| `price` | Product price. |
| `channel` | Access channel such as app or web. |
| `device_type` | Device type such as android, ios, desktop, or tablet. |
| `region` | User region. |
| `traffic_source` | How the user arrived, such as organic or ads. |
| `time_spent_sec` | Time spent on the event or page. |
| `session_length` | Length/count measure for the session. |
| `interaction_count` | Count/order measure for interactions. |
| `is_conversion` | `1` if the event is a conversion, otherwise `0`. |
| `drop_off_flag` | `1` if the event is marked as a drop-off, otherwise `0`. |

### What UTC Timestamps Mean

UTC is a standard worldwide time reference.

A timestamp like:

```text
2026-03-03 20:07:19+00:00
```

means the time is stored with a `+00:00` UTC offset. This is useful because users may come from different regions. UTC keeps all times in one consistent time zone.

The current simplified pipeline does not need to do advanced timestamp feature engineering. The timestamp column is part of the input data, but the clustering features come from numeric customer behavior columns.

## Full Data Flow

The whole project moves data through these stages:

```text
CSV file
  -> pandas DataFrame
  -> missing data check
  -> numeric conversion
  -> group rows by user_id
  -> customer-level DataFrame
  -> selected numeric features
  -> scaled numeric features
  -> elbow chart
  -> K-Means clustering
  -> cluster labels
  -> cluster summaries
  -> charts
  -> exported CSV, PNG, and PDF files
```

The most important transformation is this:

```text
many event rows per customer
  -> one customer row per customer
```

K-Means clusters customers, not individual raw events. That is why aggregation by `user_id` is necessary.

## Step 1: Data Loading And Missing Data Check

The first step loads the CSV file and performs a simple missing data check.

The relevant code is:

```python
def load_data():
    print_section("Step 1: Load data")

    data = pd.read_csv(DATA_FILE)

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column])

    if data.isna().sum().sum() > 0:
        raise ValueError("Missing data found.")

    return data
```

### Line-By-Line Explanation

```python
def load_data():
```

This defines a function named `load_data`.

A function is a reusable block of code. When the program calls `load_data()`, Python runs the code inside this function.

```python
print_section("Step 1: Load data")
```

This prints a simple console heading so the user can see which step is running.

```python
data = pd.read_csv(DATA_FILE)
```

This loads the CSV file.

- `pd` means pandas.
- `read_csv` is a pandas function that reads CSV files.
- `DATA_FILE` stores the path to the CSV file.
- The returned DataFrame is stored in the variable `data`.

If the CSV file does not exist or cannot be read, pandas raises an error. The project does not hide that error with recovery logic.

```python
for column in NUMERIC_COLUMNS:
```

This loop goes through each column name in the `NUMERIC_COLUMNS` list.

The list is:

```python
NUMERIC_COLUMNS = [
    "price",
    "time_spent_sec",
    "session_length",
    "interaction_count",
    "is_conversion",
    "drop_off_flag",
]
```

Each loop pass stores one column name in the variable `column`.

```python
data[column] = pd.to_numeric(data[column])
```

This converts the column to numeric values.

- `data[column]` selects one column from the DataFrame.
- `pd.to_numeric(...)` converts values to numbers.
- The result is assigned back into the same column.

The code assumes the provided dataset has valid numeric values. If invalid numeric data is found, pandas raises an error instead of silently filling values with zero.

```python
if data.isna().sum().sum() > 0:
    raise ValueError("Missing data found.")
```

This checks whether any missing value exists anywhere in the DataFrame.

- `data.isna()` creates a True/False table where `True` means the value is missing.
- `.sum().sum()` reduces that True/False table into one total value for the yes/no check.
- `> 0` means at least one missing value exists.
- `raise ValueError(...)` stops the program immediately.

The error message is intentionally generic:

```text
Missing data found.
```

The program stops with only this generic error.

Finally:

```python
return data
```

This sends the loaded DataFrame back to the rest of the program.

### What Step 1 Does Not Do

Step 1 does not print:

- full summary statistics
- dataset shape
- all column names
- all data types
- conversion rate
- drop-off rate

Step 1 is intentionally simple. It loads the data, converts known numeric columns, stops if any missing data exists, and returns the DataFrame only when the data passes that check.

## Step 2: Customer-Level Aggregation

The raw CSV is event-level data. That means one customer can appear in many rows.

Example:

| user_id | session_id | user_action | time_spent_sec |
|---|---|---|---:|
| U001 | S001 | view | 10 |
| U001 | S001 | click | 8 |
| U001 | S002 | view | 14 |
| U002 | S003 | view | 5 |

K-Means needs one row per customer. So the project groups rows by `user_id`.

After aggregation:

| user_id | total_interactions | total_time_spent | num_sessions |
|---|---:|---:|---:|
| U001 | 3 | 32 | 2 |
| U002 | 1 | 5 | 1 |

### Main Aggregation Code

The project uses:

```python
user_data = data.groupby("user_id").agg(
    total_conversions=("is_conversion", "sum"),
    avg_price=("price", "mean"),
    total_interactions=("session_id", "size"),
    total_time_spent=("time_spent_sec", "sum"),
    num_sessions=("session_id", "nunique"),
    primary_category=("category", common_value),
    primary_device=("device_type", common_value),
    primary_region=("region", common_value),
    primary_source=("traffic_source", common_value),
    primary_channel=("channel", common_value),
).reset_index()
```

### What `groupby("user_id")` Means

`groupby("user_id")` tells pandas:

"Put all rows with the same user_id together."

Example groups:

```text
U001 -> all rows for U001
U002 -> all rows for U002
U003 -> all rows for U003
```

### What `.agg()` Means

`.agg()` means aggregate.

Aggregation means turning multiple rows into one result.

Examples:

- sum all conversion values
- calculate mean price
- count rows
- count unique sessions
- choose the most common device

### Explanation Of Each Aggregated Column

```python
total_conversions=("is_conversion", "sum")
```

For each user, add up the `is_conversion` column.

If a user has:

```text
0, 0, 1, 0
```

the sum is:

```text
1
```

So the user had one conversion.

```python
avg_price=("price", "mean")
```

For each user, calculate the average price.

`mean` means arithmetic average.

```python
total_interactions=("session_id", "size")
```

For each user, count how many rows they have.

`size` counts rows in the group.

```python
total_time_spent=("time_spent_sec", "sum")
```

For each user, add up all time spent values.

```python
num_sessions=("session_id", "nunique")
```

For each user, count unique session IDs.

`nunique` means number of unique values.

If a user has session IDs:

```text
S001, S001, S002
```

then `nunique` is:

```text
2
```

```python
primary_category=("category", common_value)
```

For each user, choose the most common category.

The helper function is:

```python
def common_value(series):
    return series.mode().iloc[0]
```

`mode()` returns the most frequent value.

`.iloc[0]` selects the first result.

The same idea is used for:

- primary device
- primary region
- primary traffic source
- primary channel

### Why `.reset_index()` Is Used

After `groupby`, pandas often puts the grouping column in the index.

The index is like row labels. For this project, it is easier to keep `user_id` as a regular column.

This does that:

```python
.reset_index()
```

So the output DataFrame has a normal `user_id` column again.

## Step 3: Feature Selection

K-Means does not use every column. It only uses selected numeric feature columns.

The project defines them in one list:

```python
CLUSTER_FEATURES = [
    "total_interactions",
    "total_time_spent",
    "conversion_rate",
    "avg_price",
    "avg_session_length",
    "num_sessions",
    "count_add_to_cart",
]
```

### Why Use A List?

A Python list stores multiple values in order.

Example:

```python
features = ["price", "time_spent_sec", "num_sessions"]
```

This project uses a list so the same feature columns can be reused in multiple places:

- scaling
- clustering
- exporting
- cluster center tables
- charts

### Why These Features Are Numeric

K-Means needs numbers because it calculates distances.

The project excludes raw categorical text columns like:

- `category`
- `brand`
- `device_type`
- `region`

Those values are useful for factual reporting, but raw strings are not directly used as K-Means distance inputs.

## Step 4: Feature Scaling

The main scaling code is:

```python
scaler = StandardScaler()
scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])
```

### Line-By-Line Explanation

```python
scaler = StandardScaler()
```

This creates a StandardScaler object.

An object is a value that stores data and has methods. Here, `scaler` stores the rules for scaling numeric columns.

```python
user_data[CLUSTER_FEATURES]
```

This selects only the feature columns from the customer-level DataFrame.

Because `CLUSTER_FEATURES` is a list of column names, pandas returns a DataFrame with those columns.

```python
scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])
```

This does two things:

1. `fit` learns the average and spread of each feature column.
2. `transform` uses those learned values to scale the data.

`fit_transform` does both steps together.

The result is stored in `scaled_features`.

### What `.fit()` Means

In scikit-learn, `.fit()` means "learn from the data".

For StandardScaler, fitting means:

- calculate the mean of each column
- calculate the standard deviation of each column

### What `.transform()` Means

`.transform()` means "apply the learned change".

For StandardScaler, transforming means:

- subtract the mean
- divide by the standard deviation

### Tiny Scaling Example

Original values:

| customer | total_interactions |
|---|---:|
| A | 10 |
| B | 20 |
| C | 30 |

After scaling, the values may become approximately:

| customer | scaled_total_interactions |
|---|---:|
| A | -1.22 |
| B | 0.00 |
| C | 1.22 |

The exact numbers are less important than the idea: scaled values are put on a common scale.

## Step 5: Elbow Method

The elbow method helps show how K-Means behaves with different numbers of clusters.

The project tests cluster counts from 2 to 6:

```python
k_values = range(2, 7)
```

In Python, `range(2, 7)` means:

```text
2, 3, 4, 5, 6
```

The ending number `7` is not included.

### Inertia

K-Means has a value called inertia.

In simple terms, inertia measures how tightly points fit inside their clusters.

- lower inertia means points are closer to their cluster centers
- higher inertia means points are more spread out

If you increase the number of clusters, inertia usually goes down. The elbow method looks for a point where adding more clusters stops improving inertia as much.

### Elbow Code

```python
inertias = []
k_values = range(2, 7)

for k in k_values:
    model = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    model.fit(scaled_features)
    inertias.append(model.inertia_)
    print(f"K={k}: inertia={model.inertia_:.2f}")
```

### Line-By-Line Explanation

```python
inertias = []
```

This creates an empty list.

The project will store one inertia value for each tested `k`.

```python
for k in k_values:
```

This loop runs once for each cluster count.

If `k_values` is `2, 3, 4, 5, 6`, the loop runs 5 times.

```python
model = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
```

This creates a K-Means model.

Parameters:

- `n_clusters=k` means use the current cluster count from the loop.
- `init="k-means++"` means use a smart method to choose starting centers.
- `random_state=42` makes the random parts repeatable.
- `n_init=10` means try 10 different starting setups and keep the best result.

```python
model.fit(scaled_features)
```

This trains K-Means on the scaled feature values.

```python
inertias.append(model.inertia_)
```

`.append()` adds one new value to the end of a list.

If `inertias` starts as:

```python
[]
```

after appending values, it may become:

```python
[1200.5, 950.2, 780.1]
```

```python
print(f"K={k}: inertia={model.inertia_:.2f}")
```

This prints the result.

`:.2f` means show the number with 2 decimal places.

### Elbow Chart Code

```python
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertias, marker="o", linewidth=2)
plt.title("Elbow Curve")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.grid(alpha=0.3)
save_current_chart(OUTPUT_DIR / CHART_FILES["elbow"])
```

Explanation:

- `plt.figure(figsize=(8, 5))` starts a new chart that is 8 inches wide and 5 inches tall.
- `plt.plot(...)` draws a line chart.
- `marker="o"` draws a circle marker on each point.
- `linewidth=2` makes the line thicker.
- `plt.title(...)` adds a chart title.
- `plt.xlabel(...)` labels the x-axis.
- `plt.ylabel(...)` labels the y-axis.
- `plt.grid(alpha=0.3)` adds a light grid.
- `save_current_chart(...)` saves the chart as a PNG file.

## Step 6: K-Means Clustering

The actual clustering uses 3 clusters:

```python
kmeans = KMeans(n_clusters=3, init="k-means++", random_state=42, n_init=10)
user_data["cluster"] = kmeans.fit_predict(scaled_features)
```

### Line-By-Line Explanation

```python
kmeans = KMeans(n_clusters=3, init="k-means++", random_state=42, n_init=10)
```

This creates the final K-Means model.

`n_clusters=3` means the algorithm creates 3 customer groups.

```python
user_data["cluster"] = kmeans.fit_predict(scaled_features)
```

This trains the model and assigns a cluster to every customer.

`fit_predict()` combines two actions:

1. `fit`: learn cluster centers from the data
2. `predict`: assign each row to the nearest cluster center

The result is an array of cluster numbers, such as:

```text
[0, 2, 1, 0, 2]
```

This result is stored in a new DataFrame column:

```python
user_data["cluster"]
```

### What `random_state=42` Means

K-Means has some randomness because it chooses starting cluster centers.

`random_state=42` makes that randomness repeatable.

That means if the same data and same code are used again, the model should choose the same random starting points and produce consistent results.

The number `42` is not special mathematically. It is just a common fixed seed value.

### Cluster Centers

The project also stores cluster centers:

```python
cluster_centers = pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=CLUSTER_FEATURES,
)
```

K-Means centers are learned using scaled features. The code uses:

```python
scaler.inverse_transform(...)
```

to convert centers back to the original feature scale.

This makes the exported cluster centers easier to read.

For example, instead of seeing a scaled value like:

```text
0.83
```

the report can show a value in the original meaning, such as:

```text
average total_interactions = 12.5
```

The code then adds labels:

```python
cluster_centers["cluster"] = cluster_centers.index
cluster_centers["cluster_label"] = cluster_centers["cluster"].map(lambda value: f"Cluster {value}")
```

`cluster_centers.index` gives row numbers such as `0`, `1`, and `2`.

`.map(...)` applies a small function to each cluster number.

`lambda value: f"Cluster {value}"` means:

"For each value, make text that says Cluster followed by the number."

## Step 7: Cluster Summaries

After customers are assigned to clusters, the project calculates factual summaries.

Example:

```python
summary = user_data.groupby("cluster").agg(
    size=("user_id", "count"),
    avg_conversion_rate=("conversion_rate", "mean"),
    avg_total_interactions=("total_interactions", "mean"),
    avg_total_time_spent=("total_time_spent", "mean"),
    avg_price=("avg_price", "mean"),
    avg_sessions=("num_sessions", "mean"),
    add_to_cart_user_rate=("count_add_to_cart", lambda values: (values > 0).mean()),
).reset_index()
```

This creates one row per cluster.

### What Each Summary Column Means

| Summary column | Meaning |
|---|---|
| `size` | Number of customers in the cluster. |
| `avg_conversion_rate` | Mean customer conversion rate in the cluster. |
| `avg_total_interactions` | Mean total interactions per customer in the cluster. |
| `avg_total_time_spent` | Mean total time spent per customer in the cluster. |
| `avg_price` | Mean average price per customer in the cluster. |
| `avg_sessions` | Mean number of sessions per customer in the cluster. |
| `add_to_cart_user_rate` | Share of customers in the cluster with at least one add-to-cart action. |

These are numeric summaries calculated from the data. They are not advice.

### What `.value_counts()` Does

The project also prints cluster sizes:

```python
print(user_data["cluster"].value_counts().sort_index().to_string())
```

`value_counts()` counts how many times each value appears.

Example:

| cluster | count |
|---|---:|
| 0 | 180 |
| 1 | 150 |
| 2 | 169 |

`.sort_index()` sorts by the cluster number.

`.to_string()` makes the result print cleanly in the console.

## Step 8: Charts

The project generates charts and saves them into the `output` folder.

Charts include:

- elbow curve
- cluster size chart
- average conversion rate by cluster
- total interactions by cluster
- average price by cluster
- device distribution by cluster
- region distribution by cluster

### Why Charts Are Useful

Charts help make numeric results easier to inspect.

A table can show exact values. A chart helps show patterns visually.

For example:

- a bar chart can quickly show which cluster is largest
- a line chart can show how inertia changes for different K values

### Why `plt.close()` Is Needed

The project saves many charts. If old charts stay open in memory, later charts can accidentally reuse old settings or waste memory.

The save helper does:

```python
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
```

`plt.savefig(...)` writes the current chart to a file.

`plt.close()` closes the current chart so the next chart starts cleanly.

### Chart Saving Helper

```python
def save_current_chart(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
```

Explanation:

- `plt.tight_layout()` adjusts spacing so labels fit better.
- `plt.savefig(...)` saves the chart image.
- `path` is the output file path.
- `dpi=300` saves a high-resolution image.
- `bbox_inches="tight"` trims extra whitespace.
- `plt.close()` closes the chart.

## Step 9: Exporting Results

The project exports multiple files.

The main export code includes:

```python
user_segments.to_csv(OUTPUT_DIR / "user_segments.csv", index=False)
summary[summary_columns].to_csv(OUTPUT_DIR / "cluster_summary.csv", index=False)
cluster_centers[center_columns].to_csv(OUTPUT_DIR / "cluster_centers.csv", index=False)
```

### What `.to_csv()` Does

`.to_csv()` saves a DataFrame as a CSV file.

Example:

```python
user_segments.to_csv("user_segments.csv", index=False)
```

This writes the table into a file named `user_segments.csv`.

### Why `index=False` Exists

pandas DataFrames have an index. The index is like row labels.

Example:

| index | user_id | cluster |
|---:|---|---:|
| 0 | U001 | 1 |
| 1 | U002 | 0 |

Usually, the index is not real data. It is just pandas' row numbering.

If you export without `index=False`, pandas writes the index into the CSV as an extra column.

This project uses:

```python
index=False
```

so the exported CSV contains only meaningful project columns.

### PDF Export

The project also creates:

```text
output/analysis_report.pdf
```

The PDF is built using a list named `story`.

ReportLab uses a "story" as a list of things to place in the PDF:

- paragraphs
- tables
- images
- spaces
- page breaks

Example:

```python
story.append(Paragraph("Dataset Overview", styles["Heading2"]))
story.append(table)
story.append(Spacer(1, 12))
```

`.append()` adds each item to the end of the list.

The PDF export includes factual, data-derived content only.

## Important Syntax Explained

This section explains beginner confusion points that appear in the project.

### Single Brackets In pandas

```python
data["price"]
```

Single brackets with one column name return a Series.

A Series is like one column.

### Double Brackets In pandas

```python
data[["price", "time_spent_sec"]]
```

Double brackets return a DataFrame.

Why two brackets?

The outer brackets are pandas column selection syntax. The inner brackets are a Python list of column names.

This:

```python
["price", "time_spent_sec"]
```

is a list.

This:

```python
data[["price", "time_spent_sec"]]
```

means "select these two columns and keep the result as a DataFrame."

scikit-learn usually expects a 2D table, so double brackets are commonly used when selecting multiple feature columns.

### `Path(__file__).resolve().parent`

```python
PROJECT_DIR = Path(__file__).resolve().parent
```

Breakdown:

- `__file__` is the current file, `main.py`.
- `Path(__file__)` creates a Path object for that file.
- `.resolve()` gets the absolute version of the path.
- `.parent` gets the folder containing the file.

This lets the project find files relative to `main.py`.

### The `/` Operator With Path

```python
OUTPUT_DIR = PROJECT_DIR / "output"
```

For Path objects, `/` joins paths.

It does not mean division here.

### Lists

```python
CLUSTER_FEATURES = [
    "total_interactions",
    "total_time_spent",
    "conversion_rate",
]
```

A list stores multiple values.

Lists are useful when you want to repeat the same set of columns in different parts of the code.

### Dictionaries

```python
CHART_FILES = {
    "elbow": "elbow_curve.png",
    "cluster_sizes": "cluster_sizes.png",
}
```

A dictionary stores key-value pairs.

In this example:

- key: `"elbow"`
- value: `"elbow_curve.png"`

The project can get the filename with:

```python
CHART_FILES["elbow"]
```

### Loops

```python
for column in NUMERIC_COLUMNS:
    data[column] = pd.to_numeric(data[column])
```

This loop repeats the same conversion for each numeric column.

Loops help avoid writing the same line many times.

### `.mean()`

```python
data["price"].mean()
```

`.mean()` calculates the average.

### `.sum()`

```python
data["is_conversion"].sum()
```

`.sum()` adds values.

For 0/1 columns, sum counts how many rows have value `1`.

### `.value_counts()`

```python
user_data["cluster"].value_counts()
```

This counts how many rows belong to each cluster.

### `.sort_values()`

```python
user_data.sort_values(["cluster", "user_id"])
```

`.sort_values()` sorts rows by one or more columns.

The project uses sorting before exporting so the output is easier to inspect.

### `.head()`

```python
data.head(5)
```

`.head()` shows the first rows of a DataFrame.

It is useful for previews. The PDF report uses small previews instead of dumping the entire dataset into the report.

### `.merge()`

```python
user_data = user_data.merge(session_length, on="user_id")
```

`.merge()` joins two DataFrames together using a common column.

In this example, both tables have `user_id`, so pandas matches rows by `user_id`.

### `.crosstab()`

```python
action_counts = pd.crosstab(data["user_id"], data["user_action"])
```

`pd.crosstab()` creates a count table.

Example input:

| user_id | user_action |
|---|---|
| U001 | view |
| U001 | view |
| U001 | purchase |
| U002 | view |

Output:

| user_id | purchase | view |
|---|---:|---:|
| U001 | 1 | 2 |
| U002 | 0 | 1 |

The project uses this to count actions such as view, click, add_to_cart, and purchase.

### `.fit()`, `.transform()`, And `.fit_transform()`

In scikit-learn:

- `.fit()` learns from data
- `.transform()` applies a learned change
- `.fit_transform()` does both

For StandardScaler:

```python
scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])
```

This learns scaling values and returns scaled data.

For K-Means:

```python
kmeans.fit(scaled_features)
```

This learns cluster centers.

### `.fit_predict()`

```python
user_data["cluster"] = kmeans.fit_predict(scaled_features)
```

This learns clusters and returns the cluster number for each row.

### `lambda`

```python
lambda value: f"Cluster {value}"
```

A lambda is a short unnamed function.

This one receives a cluster number and returns text like:

```text
Cluster 0
```

### f-Strings

```python
f"Cluster {value}"
```

An f-string lets Python insert variable values into text.

If `value` is `2`, the result is:

```text
Cluster 2
```

### Why Raw Categorical Strings Are Excluded

K-Means uses distance. Raw text categories do not have natural numeric distance.

For example:

```text
android, ios, desktop
```

There is no simple numeric distance between these words unless you transform them first. This project keeps the clustering feature list numeric and uses categorical columns only for factual summaries and charts.

## Output Files

After the project runs, the `output` folder contains generated files.

| File | What It Contains |
|---|---|
| `analysis_report.pdf` | PDF report with factual data overview, previews, cluster results, centers, metrics, and charts. |
| `user_segments.csv` | Final customer-level dataset with selected numeric features and cluster labels. |
| `cluster_summary.csv` | One row per cluster with numeric summaries. |
| `cluster_centers.csv` | K-Means cluster centers converted back to original feature scale. |
| `elbow_curve.png` | Elbow chart showing inertia for different cluster counts. |
| `cluster_sizes.png` | Chart showing how many customers are in each cluster. |
| `conversion_by_cluster.png` | Chart showing average conversion rate by cluster. |
| `interactions_by_cluster.png` | Chart showing total interactions by cluster. |
| `price_by_cluster.png` | Chart showing average price by cluster. |
| `device_distribution.png` | Device distribution chart by cluster. |
| `region_distribution.png` | Region distribution chart by cluster. |
| `main.py` | Copy of the script used to generate the outputs. |

### user_segments.csv

This file is the main clustered customer dataset.

It includes:

- `user_id`
- selected numeric clustering features
- `cluster`
- `cluster_label`

Example:

| user_id | total_interactions | conversion_rate | cluster | cluster_label |
|---|---:|---:|---:|---|
| U001 | 12 | 0.20 | 0 | Cluster 0 |
| U002 | 4 | 0.00 | 1 | Cluster 1 |

### cluster_summary.csv

This file contains one row per cluster.

Example:

| cluster_label | size | avg_conversion_rate | avg_total_interactions |
|---|---:|---:|---:|
| Cluster 0 | 150 | 0.05 | 6.40 |
| Cluster 1 | 180 | 0.01 | 2.10 |

### cluster_centers.csv

This file contains the center point for each cluster.

The center is the average numeric position of a cluster according to K-Means.

Because the project uses `inverse_transform`, the centers are exported in the original feature scale.

## How To Run The Project

From the project folder, run:

```powershell
python main.py
```

The project expects the dataset file to be in the same folder as `main.py`:

```text
e-commerce website data sheet.csv
```

The project creates or reuses the `output` folder:

```text
output/
```

Then it saves the generated files there.

## How To Modify The Project Later

### Change The Dataset Filename

The current file path is:

```python
DATA_FILE = PROJECT_DIR / "e-commerce website data sheet.csv"
```

To use another CSV file, change the filename string.

### Change The Number Of Clusters

The final K-Means model uses:

```python
n_clusters=3
```

To use 4 clusters, change it to:

```python
n_clusters=4
```

If you change the number of clusters, update any chart colors if needed.

### Change The Features Used For Clustering

The features are listed here:

```python
CLUSTER_FEATURES = [
    "total_interactions",
    "total_time_spent",
    "conversion_rate",
    "avg_price",
    "avg_session_length",
    "num_sessions",
    "count_add_to_cart",
]
```

To add or remove clustering inputs, edit this list.

Only include numeric columns that exist in `user_data`.

### Add A New Chart

To add a new chart:

1. create the chart in `make_charts`
2. save it with `save_current_chart`
3. add the filename to `CHART_FILES`
4. add it to the PDF if it should appear in the report

### Add A New Export Column

To add a column to `user_segments.csv`, update the selected export columns in `save_outputs`.

Make sure the column already exists in `user_data`.

## Final Summary

This project follows a complete beginner-friendly customer clustering pipeline:

1. Load a CSV file into pandas.
2. Convert expected numeric columns.
3. Check for missing values.
4. Group event-level rows into customer-level rows by `user_id`.
5. Create numeric customer behavior features.
6. Scale the features with StandardScaler.
7. Use the elbow method to inspect inertia across K values.
8. Run K-Means with 3 clusters.
9. Assign algorithmic labels like `Cluster 0`, `Cluster 1`, and `Cluster 2`.
10. Export factual CSV, PNG, and PDF outputs.

The important idea is that the project does not invent explanations for the clusters. It only exports values that come from the dataset or from the algorithm.

After reading this document, a beginner should understand how the project moves from raw ecommerce event rows to customer-level clustered results, why each major library is used, and what the important Python and data science syntax means.
