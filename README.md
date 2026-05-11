# Data Mining Project: Beginner Guide to User Clustering with K-Means

This README is a complete beginner-friendly walkthrough of the project.

It explains what the project does, how the code works, what every function does, what the generated files mean, and how to run the program.

You do not need to know Python, pandas, matplotlib, seaborn, scikit-learn, or K-Means before reading this guide. Every important idea is explained in simple language.

## Table of Contents

1. [Project Overview](#project-overview)
2. [What Problem This Project Solves](#what-problem-this-project-solves)
3. [What User Clustering Means](#what-user-clustering-means)
4. [Why K-Means Is Used](#why-k-means-is-used)
5. [Final Project Output](#final-project-output)
6. [Project Files and Folders](#project-files-and-folders)
7. [Dataset Columns](#dataset-columns)
8. [Beginner Python Concepts Used](#beginner-python-concepts-used)
9. [Imported Libraries Explained](#imported-libraries-explained)
10. [Important Constants in the Code](#important-constants-in-the-code)
11. [Full Code Walkthrough](#full-code-walkthrough)
12. [K-Means Explained Simply](#k-means-explained-simply)
13. [Pandas Operations Explained](#pandas-operations-explained)
14. [Plotting Operations Explained](#plotting-operations-explained)
15. [Chart Explanations](#chart-explanations)
16. [PDF Report Explanation](#pdf-report-explanation)
17. [CSV Output Explanation](#csv-output-explanation)
18. [How to Run the Project](#how-to-run-the-project)
19. [How to Inspect Variables in Python Interactive Mode](#how-to-inspect-variables-in-python-interactive-mode)
20. [Expected Outputs](#expected-outputs)
21. [Troubleshooting](#troubleshooting)
22. [Short Summary of the Whole Program](#short-summary-of-the-whole-program)

## Project Overview

This project analyzes an e-commerce website dataset.

The dataset contains many rows of website activity. Each row represents one user action inside a session. Example actions include:

- viewing a product
- clicking something
- adding a product to cart
- buying a product
- dropping off
- adding a product to a wishlist

The project turns this raw activity data into user-level data. That means it changes the dataset from "many rows of actions" into "one row per user".

After that, the project uses K-Means clustering to group similar users together.

The project also creates:

- charts
- CSV output files
- a PDF report

## What Problem This Project Solves

Raw website data can be hard to understand.

For example, one user might have several rows because they viewed several products. Another user might have only one row. A business may want to answer questions like:

- Which users interact a lot?
- Which users convert into buyers?
- Which users spend more time on the site?
- Which users look at more expensive products?
- Are there groups of users with similar behavior?

This project solves that problem by creating user segments.

A user segment is a group of users who behave in a similar way.

For example:

| User group | Possible meaning |
| --- | --- |
| Cluster 0 | Users who browse a little and do not buy |
| Cluster 1 | Users who interact a lot |
| Cluster 2 | Users with high conversion rate |
| Cluster 3 | Users who view higher-priced products |

The exact meaning of each cluster depends on the data and the chosen `k` value.

## What User Clustering Means

Clustering means grouping similar things together.

In this project, the "things" are users.

Each user is described with numeric features such as:

- total interactions
- total time spent
- conversion rate
- average product price
- average session length
- number of sessions
- number of add-to-cart actions

K-Means compares users using these numbers.

Users with similar numbers are placed into the same cluster.

Example:

```text
User A: high interaction, high time spent, no purchase
User B: high interaction, high time spent, no purchase
User C: low interaction, low time spent, purchase
```

User A and User B may be placed into the same cluster because they behave similarly.

## Why K-Means Is Used

K-Means is a simple and common clustering algorithm.

It is useful when:

- you have numeric data
- you want to divide rows into groups
- you choose how many groups you want

In this project, K-Means is used because the code creates numeric user features first.

The user chooses the number of clusters by typing a value for `k`:

```python
k = int(input("Enter the number of clusters (k): "))
```

Then the program runs:

```python
kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
```

That line creates a K-Means model using the number of clusters entered by the user.

## Final Project Output

After the script runs, the main output folder is:

```text
output/
```

The project creates these important files:

| File | Meaning |
| --- | --- |
| `output/analysis_report.pdf` | PDF report with final dataset sample, cluster results, algorithm settings, and charts |
| `output/user_segments.csv` | Final user-level dataset with cluster assignment |
| `output/cluster_summary.csv` | Summary of each cluster |
| `output/cluster_centers.csv` | Center point of each cluster in original feature scale |
| `output/elbow_curve.png` | Elbow curve chart |
| `output/cluster_sizes.png` | Pie chart of user counts per cluster |
| `output/conversion_by_cluster.png` | Bar chart of conversion rate per cluster |
| `output/interactions_by_cluster.png` | Boxplot of interactions per cluster |
| `output/price_by_cluster.png` | Bar chart of average product price per cluster |
| `output/device_distribution.png` | Stacked bar chart of device percentages per cluster |
| `output/region_distribution.png` | Stacked bar chart of region percentages per cluster |

## Project Files and Folders

The project contains these important files and folders.

| Path | What it is |
| --- | --- |
| `main.py` | Main Python program. This is the file you run. |
| `e-commerce website data sheet.csv` | Input dataset used by the program. |
| `requirements.txt` | List of Python packages needed by the project. |
| `README.md` | This beginner tutorial. |
| `DOCUMENTATION.md` | Small file that points readers to `README.md`. |
| `order.md` | Planning notes for the project. Some notes are older than the current code. |
| `.gitignore` | Tells Git which temporary files to ignore. |
| `.gitattributes` | Tells Git how to treat text and binary files. |
| `output/` | Folder where generated files are saved. |
| `output/__pycache__/` | Temporary Python cache folder. It is not an important project output. |

## Dataset Columns

The input CSV file is:

```text
e-commerce website data sheet.csv
```

The current dataset has:

- 2,999 rows
- 18 columns
- 499 unique users
- 513 unique sessions

The columns are:

| Column | Beginner meaning |
| --- | --- |
| `session_id` | ID for one visit/session on the website |
| `user_id` | ID for the user |
| `timestamp_utc` | Time when the action happened |
| `event_index` | Order of the event inside a session |
| `user_action` | What the user did, such as `view`, `click`, or `purchase` |
| `product_id` | ID of the product |
| `category` | Product category |
| `brand` | Product brand |
| `price` | Product price |
| `channel` | Broad channel, such as app or web |
| `device_type` | Device type, such as desktop, tablet, android, or ios |
| `region` | Country or region code |
| `traffic_source` | How the user arrived, such as organic, email, or paid search |
| `time_spent_sec` | Time spent on this event, in seconds |
| `session_length` | Number of events in the session |
| `interaction_count` | Event count/order for the interaction |
| `is_conversion` | `1` if the event is a conversion, otherwise `0` |
| `drop_off_flag` | `1` if the user dropped off, otherwise `0` |

The code groups this raw event data into one row per user.

## Beginner Python Concepts Used

This section explains the Python ideas used in the project.

### What is Python?

Python is a programming language.

This project uses Python to:

- read a CSV file
- calculate user-level columns
- run K-Means clustering
- make charts
- export files
- create a PDF report

### What is a variable?

A variable is a name that stores a value.

Example:

```python
OUTPUT_DIR = PROJECT_DIR / "output"
```

Here, `OUTPUT_DIR` stores the path to the output folder.

### What is a function?

A function is a reusable block of code.

It has a name.

Example:

```python
def load_data():
    ...
```

This creates a function named `load_data`.

Later, the code can run that function with:

```python
data = load_data()
```

### What is a parameter?

A parameter is an input that a function receives.

Example:

```python
def percent(value):
```

Here, `value` is the parameter.

When the function is called, Python gives it a real value.

### What does `return` mean?

`return` sends a result back from a function.

Example:

```python
return data
```

This means the function gives `data` back to the part of the program that called it.

### What does `print()` do?

`print()` shows text in the terminal.

Example:

```python
print("Cluster sizes:")
```

This prints:

```text
Cluster sizes:
```

### What does `input()` do?

`input()` asks the user to type something.

In this project:

```python
k = int(input("Enter the number of clusters (k): "))
```

This asks:

```text
Enter the number of clusters (k):
```

The user types a number, such as:

```text
6
```

Then `int(...)` converts the typed text into an integer number.

### What is a list?

A list stores multiple values in order.

Example:

```python
NUMERIC_COLUMNS = [
    "price",
    "time_spent_sec",
    "session_length",
]
```

The code uses lists to store column names and chart colors.

### What is a dictionary?

A dictionary stores pairs of keys and values.

Example:

```python
CHART_FILES = {
    "elbow": "elbow_curve.png",
    "cluster_sizes": "cluster_sizes.png",
}
```

In this example:

- `"elbow"` is a key
- `"elbow_curve.png"` is the value

The code uses dictionaries to map short chart names to file names.

### What is a loop?

A loop repeats code.

Example:

```python
for k in range(2, 7):
```

This runs the same block of code for:

```text
2, 3, 4, 5, 6
```

The project uses loops to:

- convert numeric columns
- test different K-Means `k` values
- build table rows for the PDF
- add charts to the PDF

### What is a lambda function?

A lambda function is a small one-line function.

Example from the project:

```python
lambda value: f"Cluster {value}"
```

This means:

```text
Take a value and turn it into text like "Cluster 0".
```

Another example:

```python
lambda column: (column > 0).mean()
```

This means:

```text
For a column, check which values are greater than 0, then calculate the average of True/False results.
```

Because Python treats `True` like `1` and `False` like `0`, this calculates a rate.

### What is a DataFrame?

A DataFrame is a table of data.

It is like a spreadsheet inside Python.

It has:

- rows
- columns
- values inside cells

This project uses pandas DataFrames for:

- raw CSV data
- user-level data
- cluster summaries
- cluster centers

### What is a column?

A column is one vertical field in a table.

For example, in the dataset:

```text
price
user_id
device_type
region
```

are columns.

In pandas, you can select a column like this:

```python
data["price"]
```

## Imported Libraries Explained

The top of `main.py` imports libraries.

An import brings outside code into your program so you can use it.

### `datetime.date`

```python
from datetime import date
```

`datetime` is Python's date and time library.

This project imports `date` so the PDF can show the date when it was created:

```python
date.today().isoformat()
```

### `pathlib.Path`

```python
from pathlib import Path
```

`pathlib` helps Python work with file and folder paths.

This project uses `Path` to find:

- the project folder
- the CSV file
- the output folder
- output file paths

Example:

```python
PROJECT_DIR = Path(__file__).resolve().parent
```

### `matplotlib`

```python
import matplotlib
```

Matplotlib is a chart-making library.

This project uses:

```python
matplotlib.use("Agg")
```

`Agg` lets matplotlib save charts as image files without opening a window.

That is useful for scripts that only need PNG files.

### `matplotlib.pyplot as plt`

```python
import matplotlib.pyplot as plt
```

`pyplot` is the part of matplotlib used to create charts.

`plt` is a short alias.

Instead of writing:

```python
matplotlib.pyplot.figure()
```

the code can write:

```python
plt.figure()
```

This project uses `plt` for line charts, pie charts, bar charts, labels, saving charts, and closing charts.

### `numpy as np`

```python
import numpy as np
```

NumPy is a numeric computing library.

`np` is its common short alias.

This project uses NumPy mainly for type checks inside `simple_value()`:

```python
np.integer
np.floating
```

That helps the PDF formatting code recognize NumPy numbers.

### `pandas as pd`

```python
import pandas as pd
```

pandas is a data analysis library.

`pd` is its common short alias.

This project uses pandas to:

- read the CSV
- store data in DataFrames
- group rows by user
- calculate summaries
- create crosstab tables
- save CSV output files

### `seaborn as sns`

```python
import seaborn as sns
```

seaborn is a charting library built on top of matplotlib.

`sns` is its common short alias.

This project uses seaborn for:

- chart styling
- boxplots

### `PIL.Image as PILImage`

```python
from PIL import Image as PILImage
```

Pillow is an image library.

It provides `PIL.Image`.

This project renames it to `PILImage` so it does not conflict with ReportLab's `Image` class.

The code uses `PILImage.open(path)` to read chart image sizes before inserting charts into the PDF.

### ReportLab imports

ReportLab creates PDF files.

The project imports several ReportLab tools:

| Import | What it does |
| --- | --- |
| `colors` | Lets the code use colors in PDF tables and text |
| `TA_CENTER` | Centers text in PDF styles |
| `letter` | Sets the PDF page size to letter |
| `ParagraphStyle` | Creates custom text styles |
| `getSampleStyleSheet` | Gives default PDF styles |
| `inch` | Lets the code size things in inches |
| `Image` | Adds images to the PDF |
| `PageBreak` | Starts a new PDF page |
| `Paragraph` | Adds text paragraphs to the PDF |
| `SimpleDocTemplate` | Creates the PDF document |
| `Spacer` | Adds blank space |
| `Table` | Adds tables |
| `TableStyle` | Styles tables |

### `KMeans`

```python
from sklearn.cluster import KMeans
```

scikit-learn is a machine learning library.

`KMeans` is the clustering algorithm used by this project.

### `StandardScaler`

```python
from sklearn.preprocessing import StandardScaler
```

`StandardScaler` changes numeric columns so they are on a similar scale.

This matters because K-Means compares distances between numbers.

Without scaling, a large-number column like `total_time_spent` could dominate a smaller-number column like `conversion_rate`.

## Important Constants in the Code

Constants are variables written near the top of the file that the rest of the program uses.

They are not truly locked, but programmers often use uppercase names for values that should usually stay the same.

### `PROJECT_DIR`

```python
PROJECT_DIR = Path(__file__).resolve().parent
```

This stores the folder where `main.py` is located.

### `DATA_FILE`

```python
DATA_FILE = PROJECT_DIR / "e-commerce website data sheet.csv"
```

This stores the path to the input CSV file.

### `OUTPUT_DIR`

```python
OUTPUT_DIR = PROJECT_DIR / "output"
```

This stores the path to the output folder.

### `NUMERIC_COLUMNS`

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

These columns should contain numbers.

The code converts them with:

```python
pd.to_numeric(...)
```

### `CLUSTER_FEATURES`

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

These are the numeric user-level columns used by K-Means.

K-Means does not use text columns like `primary_region` or `primary_device`.

### `CHART_FILES`

```python
CHART_FILES = {
    "elbow": "elbow_curve.png",
    "cluster_sizes": "cluster_sizes.png",
    "conversion": "conversion_by_cluster.png",
    "interactions": "interactions_by_cluster.png",
    "price": "price_by_cluster.png",
    "device": "device_distribution.png",
    "region": "region_distribution.png",
}
```

This dictionary maps chart names to file names.

### `CLUSTER_COLORS`

```python
CLUSTER_COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2", "#EDC948"]
```

This list contains six chart colors.

The chart code uses only as many colors as there are clusters:

```python
chart_colors = CLUSTER_COLORS[: len(cluster_labels)]
```

Because there are six colors, the current chart code is designed for up to six clusters.

## Full Code Walkthrough

This section walks through the code from start to finish.

The file being explained is:

```text
main.py
```

## Function: `print_section`

```python
def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
```

### What this function does

This function prints a clean section header in the terminal.

Example output:

```text
================================================================================
STEP 1: LOAD DATASET AND CHECK MISSING DATA
================================================================================
```

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `title` | The title text to print |

### Line-by-line explanation

```python
def print_section(title):
```

Creates a function named `print_section`.

```python
print("\n" + "=" * 80)
```

Prints a blank line, then 80 equal signs.

```python
print(title)
```

Prints the section title.

```python
print("=" * 80)
```

Prints another line of 80 equal signs.

### Return value

This function does not return anything. It only prints text.

### Connection to next code

Many other functions call `print_section()` so the terminal output is easier to read.

## Function: `percent`

```python
def percent(value):
    return f"{value * 100:.1f}%"
```

### What this function does

This turns a decimal number into a percentage string.

Example:

```python
percent(0.25)
```

returns:

```text
25.0%
```

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `value` | A decimal number such as `0.25` |

### Line-by-line explanation

```python
def percent(value):
```

Creates a function named `percent`.

```python
return f"{value * 100:.1f}%"
```

Multiplies the value by 100 and formats it with 1 decimal place.

### Return value

It returns a text value like:

```text
25.0%
```

### Connection to next code

The PDF report uses this function to show conversion rates and user percentages.

## Function: `money`

```python
def money(value):
    return f"${value:,.2f}"
```

### What this function does

This formats a number as money.

Example:

```python
money(1234.5)
```

returns:

```text
$1,234.50
```

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `value` | A numeric price |

### Line-by-line explanation

```python
def money(value):
```

Creates a function named `money`.

```python
return f"${value:,.2f}"
```

Adds a dollar sign, comma separators, and 2 decimal places.

### Return value

It returns a money-formatted string.

### Connection to next code

The PDF report uses this for average product price values.

## Function: `common_value`

```python
def common_value(series):
    return str(series.mode().iloc[0])
```

### What this function does

This finds the most common value in a pandas Series.

A Series is like one column of a DataFrame.

Example:

```text
desktop
desktop
tablet
```

The most common value is:

```text
desktop
```

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `series` | A pandas Series, usually one grouped column |

### Line-by-line explanation

```python
def common_value(series):
```

Creates a function named `common_value`.

```python
series.mode()
```

Finds the most common value or values.

```python
.iloc[0]
```

Takes the first most common value.

```python
str(...)
```

Converts the result to text.

```python
return str(series.mode().iloc[0])
```

Returns that most common value.

### Return value

It returns text, such as:

```text
desktop
```

### Connection to next code

`make_user_data()` uses this function when creating columns like:

- `primary_category`
- `primary_device`
- `primary_region`
- `primary_traffic_source`
- `primary_channel`

## Function: `load_data`

```python
def load_data():
    print_section("STEP 1: LOAD DATASET AND CHECK MISSING DATA")

    data = pd.read_csv(DATA_FILE)

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column])

    if data.isna().sum().sum() > 0:
        raise ValueError("Missing data found.")

    return data
```

### What this function does

This function loads the CSV file and checks for missing data.

It is Step 1 of the project.

### Input parameters

This function has no input parameters.

It uses the global constant:

```python
DATA_FILE
```

### Important variables

| Variable | Meaning |
| --- | --- |
| `data` | The raw CSV data loaded into a pandas DataFrame |
| `column` | One column name from `NUMERIC_COLUMNS` |

### Line-by-line explanation

```python
def load_data():
```

Creates a function named `load_data`.

```python
print_section("STEP 1: LOAD DATASET AND CHECK MISSING DATA")
```

Prints the Step 1 heading.

```python
data = pd.read_csv(DATA_FILE)
```

Reads the CSV file into a pandas DataFrame.

`pd.read_csv()` means:

```text
Use pandas to read a CSV file.
```

```python
for column in NUMERIC_COLUMNS:
```

Starts a loop.

It goes through every column name in `NUMERIC_COLUMNS`.

```python
data[column] = pd.to_numeric(data[column])
```

Converts the column to numeric values.

This helps make sure columns like `price` and `time_spent_sec` are treated as numbers.

```python
if data.isna().sum().sum() > 0:
```

Checks if there are missing values.

Explanation:

- `data.isna()` checks every cell and returns `True` if it is missing.
- `.sum()` counts missing values by column.
- another `.sum()` adds those column counts together.
- `> 0` means "are there any missing values?"

```python
raise ValueError("Missing data found.")
```

Stops the program with an error if missing data exists.

```python
return data
```

Returns the loaded DataFrame.

### Return value

Returns:

```python
data
```

This is the full raw dataset as a pandas DataFrame.

### Connection to next function

`main()` sends this `data` DataFrame into:

```python
make_user_data(data)
```

## Function: `make_user_data`

```python
def make_user_data(data):
```

### What this function does

This function changes raw event-level data into user-level data.

The input data has many rows per user.

The output has one row per user.

This is Step 2 of the project.

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `data` | The raw dataset loaded by `load_data()` |

### Important variables

| Variable | Meaning |
| --- | --- |
| `user_data` | One row per user with calculated user features |
| `session_lengths` | Maximum session length for each user and session |
| `average_session_lengths` | Average session length per user |
| `action_counts` | Count of user actions such as views, clicks, carts, purchases |

### Line-by-line explanation

```python
print_section("STEP 2: CREATE USER-LEVEL DATA")
```

Prints the Step 2 heading.

```python
print("\nRaw cleaned data after Step 1:")
print(data.head().to_string())
```

Prints the first few rows of the loaded dataset.

`head()` means "show the first 5 rows".

`to_string()` prints the table as readable text.

### Main user aggregation

```python
user_data = (
    data.groupby("user_id")
    .agg(
        total_conversions=("is_conversion", "sum"),
        avg_price=("price", "mean"),
        total_interactions=("session_id", "size"),
        total_time_spent=("time_spent_sec", "sum"),
        num_sessions=("session_id", "nunique"),
        primary_category=("category", common_value),
        primary_device=("device_type", common_value),
        primary_region=("region", common_value),
        primary_traffic_source=("traffic_source", common_value),
        primary_channel=("channel", common_value),
    )
    .reset_index()
)
```

This is one of the most important blocks in the project.

```python
data.groupby("user_id")
```

Groups all rows by user.

All rows with the same `user_id` are placed together.

```python
.agg(...)
```

Calculates new columns for each user group.

The aggregation creates:

| New column | How it is calculated |
| --- | --- |
| `total_conversions` | Sum of `is_conversion` |
| `avg_price` | Mean of `price` |
| `total_interactions` | Number of rows/events for the user |
| `total_time_spent` | Sum of `time_spent_sec` |
| `num_sessions` | Number of unique `session_id` values |
| `primary_category` | Most common `category` |
| `primary_device` | Most common `device_type` |
| `primary_region` | Most common `region` |
| `primary_traffic_source` | Most common `traffic_source` |
| `primary_channel` | Most common `channel` |

```python
.reset_index()
```

Turns `user_id` back into a normal column.

After this block, `user_data` has one row per user.

### Print grouped data

```python
print("\nUser data after grouping and aggregation:")
print(user_data.head().to_string())
```

Prints the first few rows of `user_data`.

### Session length calculation

```python
session_lengths = data.groupby(["user_id", "session_id"])["session_length"].max()
```

This groups by both user and session.

For each user/session pair, it takes the maximum `session_length`.

```python
average_session_lengths = session_lengths.groupby("user_id").mean().rename("avg_session_length")
```

This groups those session lengths by user and calculates the average.

Then it renames the result:

```text
avg_session_length
```

### Merge average session length

```python
user_data = user_data.merge(average_session_lengths, left_on="user_id", right_index=True)
```

`merge()` joins data together.

This adds the `avg_session_length` column into `user_data`.

`left_on="user_id"` means:

```text
Use the user_id column in user_data.
```

`right_index=True` means:

```text
Use the index from average_session_lengths.
```

### Count user actions

```python
action_counts = pd.crosstab(data["user_id"], data["user_action"])
```

`pd.crosstab()` creates a table of counts.

Rows are users.

Columns are user actions.

Example result:

| user_id | view | click | add_to_cart | purchase |
| --- | ---: | ---: | ---: | ---: |
| U000006 | 2 | 1 | 1 | 1 |

```python
action_counts = action_counts[["view", "click", "add_to_cart", "purchase"]]
```

Keeps only these four action columns.

The raw dataset also has actions like `wishlist` and `drop`, but this project only keeps these four action count columns.

```python
action_counts = action_counts.rename(
    columns={
        "view": "count_views",
        "click": "count_clicks",
        "add_to_cart": "count_add_to_cart",
        "purchase": "count_purchases",
    }
)
```

Renames action columns to clearer names.

### Merge action counts

```python
user_data = user_data.merge(action_counts, left_on="user_id", right_index=True)
```

Adds action count columns into `user_data`.

### Create calculated columns

```python
user_data["conversion_rate"] = user_data["total_conversions"] / user_data["num_sessions"]
```

Creates a new column named `conversion_rate`.

It divides total conversions by number of sessions.

```python
user_data["conversion_rate"] = user_data["conversion_rate"].clip(0, 1)
```

Keeps conversion rate between 0 and 1.

Example:

- `0` means 0%
- `0.5` means 50%
- `1` means 100%

```python
user_data["avg_time_per_session"] = user_data["total_time_spent"] / user_data["num_sessions"]
```

Creates average time per session.

### Final prints

```python
print("\nFinal user data after calculated columns:")
print(user_data.head().to_string())
```

Prints the first few rows of the final user-level data.

```python
print(f"Created {len(user_data):,} user records.")
```

Prints how many users were created.

In the current dataset, this is 499 users.

```python
print("Clustering features:")
print(", ".join(CLUSTER_FEATURES))
```

Prints the features used for clustering.

### Return value

```python
return user_data
```

Returns the user-level DataFrame.

### Connection to next function

After this function returns `user_data`, `main()` scales the clustering features with `StandardScaler`.

Then `make_elbow_curve()` uses the scaled features.

## Scaling Step in `main`

This scaling step is inside `main()`, not inside its own function.

```python
scaler = StandardScaler()
scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])
print("\nScaled the clustering features with StandardScaler.")
```

### What this does

K-Means compares distances.

If one column has big numbers and another has small numbers, the big-number column may control the clustering too much.

Example:

| Feature | Possible range |
| --- | --- |
| `conversion_rate` | 0 to 1 |
| `total_time_spent` | 50 to 300 |

Scaling puts columns on a more comparable scale.

### Line-by-line explanation

```python
scaler = StandardScaler()
```

Creates a scaler object.

```python
user_data[CLUSTER_FEATURES]
```

Selects only the clustering feature columns.

```python
scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])
```

Learns the scaling rules and applies them.

`fit_transform()` means:

- `fit`: learn the average and spread of each feature
- `transform`: use that learning to scale the values

The result is stored in `scaled_features`.

## Function: `make_elbow_curve`

```python
def make_elbow_curve(scaled_features):
```

### What this function does

This function tests K-Means with different `k` values.

It tries:

```text
k = 2, 3, 4, 5, 6
```

It saves an elbow curve chart to:

```text
output/elbow_curve.png
```

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `scaled_features` | The scaled numeric feature values used for K-Means |

### Important variables

| Variable | Meaning |
| --- | --- |
| `inertias` | Dictionary storing inertia score for each `k` |
| `k` | Number of clusters being tested |
| `model` | K-Means model for one `k` value |
| `chart_path` | File path where the elbow chart is saved |

### Line-by-line explanation

```python
print_section("STEP 3: MAKE THE ELBOW CURVE")
```

Prints the Step 3 heading.

```python
inertias = {}
```

Creates an empty dictionary.

It will store results like:

```python
{
    2: 2560.51,
    3: 1980.17,
}
```

```python
for k in range(2, 7):
```

Starts a loop from 2 to 6.

In Python, `range(2, 7)` includes 2 but stops before 7.

So it gives:

```text
2, 3, 4, 5, 6
```

```python
model = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
```

Creates a K-Means model using the current `k`.

```python
model.fit(scaled_features)
```

Runs K-Means on the scaled features.

`fit()` means:

```text
Learn from the data.
```

```python
inertias[k] = model.inertia_
```

Stores the inertia score for this `k`.

```python
print(f"k={k}: inertia={model.inertia_:,.2f}")
```

Prints the inertia value.

### Chart creation lines

```python
chart_path = OUTPUT_DIR / CHART_FILES["elbow"]
```

Creates the output path:

```text
output/elbow_curve.png
```

```python
plt.figure(figsize=(8, 5))
```

Starts a new chart that is 8 inches wide and 5 inches tall.

```python
plt.plot(list(inertias.keys()), list(inertias.values()), marker="o")
```

Draws a line chart.

The x-axis is the `k` values.

The y-axis is the inertia values.

```python
plt.title("Elbow Curve for K-Means")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
```

Adds title and axis labels.

```python
plt.xticks(list(inertias.keys()))
```

Makes the x-axis show the tested `k` values.

```python
plt.grid(True, alpha=0.3)
```

Adds a light grid.

```python
plt.tight_layout()
```

Adjusts spacing so labels fit.

```python
plt.savefig(chart_path, dpi=300, bbox_inches="tight")
```

Saves the chart as a PNG file.

```python
plt.close()
```

Closes the chart so the next chart starts fresh.

```python
return inertias
```

Returns the dictionary of inertia values.

### Connection to next function

After the elbow curve is created, `main()` calls:

```python
run_kmeans(user_data, scaled_features, scaler)
```

## Function: `run_kmeans`

```python
def run_kmeans(user_data, scaled_features, scaler):
```

### What this function does

This function asks the user for the desired number of clusters.

Then it runs K-Means and adds a cluster number to each user.

This is Step 4 of the project.

### Input parameters

| Parameter | Meaning |
| --- | --- |
| `user_data` | User-level DataFrame |
| `scaled_features` | Scaled numeric features used for K-Means |
| `scaler` | The fitted `StandardScaler` object |

### Important variables

| Variable | Meaning |
| --- | --- |
| `k` | Number of clusters typed by the user |
| `kmeans` | The K-Means model |
| `cluster_centers` | Table of cluster centers converted back to original scale |

### Line-by-line explanation

```python
print_section("STEP 4: RUN K-MEANS CLUSTERING")
```

Prints the Step 4 heading.

```python
k = int(input("Enter the number of clusters (k): "))
```

Asks the user to type the number of clusters.

`input()` returns text.

`int()` converts the text into a whole number.

Example:

```text
Enter the number of clusters (k): 6
```

Then `k` becomes:

```python
6
```

```python
kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
```

Creates the K-Means model.

The arguments mean:

| Argument | Meaning |
| --- | --- |
| `n_clusters=k` | Use the user-entered number of clusters |
| `init="k-means++"` | Use a smart method to choose starting centroids |
| `random_state=42` | Make results repeatable |
| `n_init=10` | Try 10 starting setups and keep the best one |

```python
user_data["cluster"] = kmeans.fit_predict(scaled_features)
```

Runs K-Means and stores the cluster number for each user.

`fit_predict()` means:

- fit the model to the data
- predict the cluster label for each row

The new `cluster` column contains values like:

```text
0, 1, 2, 3, 4, 5
```

### Cluster centers

```python
cluster_centers = pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=CLUSTER_FEATURES,
)
```

`kmeans.cluster_centers_` contains the center point of each cluster.

Those centers are still in scaled form.

`scaler.inverse_transform(...)` changes them back to the original scale.

`pd.DataFrame(...)` turns the result into a readable table.

`columns=CLUSTER_FEATURES` gives the table the correct column names.

```python
cluster_centers["cluster"] = cluster_centers.index
```

Adds a `cluster` column based on the row number.

```python
cluster_centers["cluster_label"] = cluster_centers["cluster"].map(lambda value: f"Cluster {value}")
```

Adds a text label like:

```text
Cluster 0
Cluster 1
Cluster 2
```

The lambda function turns a number into text.

### Print cluster sizes

```python
print("Cluster sizes:")
print(user_data["cluster"].value_counts().sort_index().to_string())
```

`value_counts()` counts how many users are in each cluster.

`sort_index()` sorts by cluster number.

`to_string()` prints it neatly.

### Return value

```python
return user_data, cluster_centers
```

This returns two values:

1. `user_data`, now with a `cluster` column
2. `cluster_centers`, a table describing the center of each cluster

### Connection to next function

`main()` sends `user_data` into:

```python
make_cluster_summary(user_data)
```

## Function: `make_cluster_summary`

```python
def make_cluster_summary(user_data):
```

### What this function does

This function summarizes each cluster.

It calculates average behavior for users inside each cluster.

This is Step 5 of the project.

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `user_data` | User-level DataFrame with cluster assignments |

### Important variables

| Variable | Meaning |
| --- | --- |
| `summary` | DataFrame with one row per cluster |
| `cluster_label` | Text label like `Cluster 0` |

### Line-by-line explanation

```python
print_section("STEP 5: SUMMARIZE THE CLUSTERS")
```

Prints the Step 5 heading.

```python
summary = (
    user_data.groupby("cluster")
    .agg(...)
    .reset_index()
    .sort_values("cluster")
)
```

Groups users by cluster and calculates summary values.

### Aggregations inside the summary

```python
size=("user_id", "count")
```

Counts how many users are in the cluster.

```python
avg_conversion_rate=("conversion_rate", "mean")
```

Calculates average conversion rate.

```python
avg_interactions=("total_interactions", "mean")
```

Calculates average interactions.

```python
avg_time_per_session=("avg_time_per_session", "mean")
```

Calculates average time per session.

```python
avg_price=("avg_price", "mean")
```

Calculates average product price.

```python
avg_sessions=("num_sessions", "mean")
```

Calculates average number of sessions.

```python
add_to_cart_user_rate=("count_add_to_cart", lambda column: (column > 0).mean())
```

Calculates what percentage of users in the cluster added something to cart at least once.

### Extra columns

```python
summary["pct_of_users"] = summary["size"] / summary["size"].sum()
```

Creates a percentage column.

It divides each cluster size by total users.

```python
summary["cluster_label"] = summary["cluster"].map(lambda value: f"Cluster {value}")
```

Creates readable cluster labels.

```python
user_data["cluster_label"] = user_data["cluster"].map(lambda value: f"Cluster {value}")
```

Adds readable cluster labels to `user_data` too.

```python
print(summary.to_string(index=False))
```

Prints the summary table without row index numbers.

### Return value

```python
return summary
```

Returns the cluster summary DataFrame.

### Connection to next function

`main()` sends `user_data` and `summary` into:

```python
make_charts(user_data, summary)
```

## Function: `save_current_chart`

```python
def save_current_chart(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved chart: {path}")
```

### What this function does

This helper function saves the current matplotlib chart.

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `path` | File path where the chart should be saved |

### Line-by-line explanation

```python
plt.tight_layout()
```

Adjusts spacing.

```python
plt.savefig(path, dpi=300, bbox_inches="tight")
```

Saves the chart.

`dpi=300` means high image resolution.

`bbox_inches="tight"` trims extra empty space.

```python
plt.close()
```

Closes the chart.

```python
print(f"Saved chart: {path}")
```

Prints where the chart was saved.

### Return value

This function does not return anything.

### Connection to next code

`make_charts()` uses this helper after each chart is created.

## Function: `make_charts`

```python
def make_charts(user_data, summary):
```

### What this function does

This function creates all Step 6 charts.

It saves charts into the `output/` folder.

### Input parameters

| Parameter | Meaning |
| --- | --- |
| `user_data` | User-level DataFrame with cluster labels |
| `summary` | Cluster summary DataFrame |

### Important variables

| Variable | Meaning |
| --- | --- |
| `chart_paths` | Dictionary of chart output paths |
| `cluster_labels` | List such as `["Cluster 0", "Cluster 1"]` |
| `chart_colors` | List of colors used for cluster charts |
| `color_map` | Dictionary that connects each cluster label to a color |
| `conversion_values` | Average conversion rates converted to percentages |
| `device_table` | Percent table of device types by cluster |
| `region_table` | Percent table of regions by cluster |

### Line-by-line explanation

```python
print_section("STEP 6: CREATE CHARTS")
```

Prints the Step 6 heading.

```python
sns.set_theme(style="whitegrid")
```

Sets seaborn chart style.

`whitegrid` means charts have a white background with grid lines.

```python
chart_paths = {key: OUTPUT_DIR / filename for key, filename in CHART_FILES.items()}
```

Creates a dictionary of output paths.

This is a dictionary comprehension.

It loops through `CHART_FILES` and creates full paths like:

```text
output/cluster_sizes.png
```

```python
cluster_labels = summary["cluster_label"].tolist()
```

Gets cluster labels from the summary table and turns them into a Python list.

```python
chart_colors = CLUSTER_COLORS[: len(cluster_labels)]
```

Uses only as many colors as there are clusters.

Example:

If there are 4 clusters, it uses the first 4 colors.

```python
color_map = {label: chart_colors[index] for index, label in enumerate(cluster_labels)}
```

Creates a dictionary that maps each cluster label to a color.

Example:

```python
{
    "Cluster 0": "#4E79A7",
    "Cluster 1": "#F28E2B",
}
```

### Pie chart

```python
plt.figure(figsize=(7, 6))
```

Starts a new figure.

```python
plt.pie(
    summary["size"],
    labels=cluster_labels,
    autopct="%1.1f%%",
    startangle=90,
    colors=chart_colors,
)
```

Creates a pie chart.

It uses:

- cluster sizes from `summary["size"]`
- cluster labels from `cluster_labels`
- colors from `chart_colors`

```python
plt.title("User Distribution by Cluster")
save_current_chart(chart_paths["cluster_sizes"])
```

Adds the title and saves the chart.

### Conversion rate bar chart

```python
conversion_values = summary["avg_conversion_rate"] * 100
```

Changes conversion rates from decimals to percentages.

```python
plt.bar(cluster_labels, conversion_values, color=[color_map[label] for label in cluster_labels])
```

Creates a bar chart.

Each bar is one cluster.

```python
plt.axhline(conversion_values.mean(), color="gray", linestyle="--", label="Average")
```

Adds a horizontal average line.

```python
plt.ylabel("Conversion rate (%)")
plt.legend()
```

Adds the y-axis label and legend.

### Interactions boxplot

```python
sns.boxplot(
    data=user_data,
    x="cluster_label",
    y="total_interactions",
    hue="cluster_label",
    palette=color_map,
    legend=False,
)
```

Creates a boxplot.

It shows the spread of total interactions inside each cluster.

### Average price bar chart

```python
plt.bar(cluster_labels, summary["avg_price"], color=[color_map[label] for label in cluster_labels])
```

Creates a bar chart showing average product price by cluster.

### Device stacked bar chart

```python
device_table = pd.crosstab(user_data["cluster_label"], user_data["primary_device"], normalize="index") * 100
```

Creates a percentage table.

Rows are clusters.

Columns are device types.

Values are percentages.

```python
device_table = device_table.reindex(cluster_labels)
```

Reorders rows to match the cluster label order.

```python
device_table.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="Set2")
```

Creates a stacked bar chart.

### Region stacked bar chart

```python
region_table = pd.crosstab(user_data["cluster_label"], user_data["primary_region"], normalize="index") * 100
```

Creates a percentage table of regions by cluster.

```python
region_table.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="tab20")
```

Creates a stacked bar chart.

### Add elbow chart path

```python
chart_paths["elbow"] = OUTPUT_DIR / CHART_FILES["elbow"]
```

Adds the elbow chart path to the chart paths dictionary.

The elbow chart was already created earlier by `make_elbow_curve()`.

### Return value

```python
return chart_paths
```

Returns the dictionary of chart file paths.

### Connection to next function

`main()` sends `chart_paths` into:

```python
make_pdf(...)
```

## Function: `pdf_table`

```python
def pdf_table(rows, widths, styles):
```

### What this function does

This helper function creates a styled table for the PDF report.

### Input parameters

| Parameter | Meaning |
| --- | --- |
| `rows` | Table data as a list of rows |
| `widths` | Column widths |
| `styles` | PDF text styles |

### Important variables

| Variable | Meaning |
| --- | --- |
| `table_rows` | Final list of PDF table rows |
| `row_number` | Current row number in the loop |
| `row` | One row from the input data |
| `cells` | PDF cell objects for one row |
| `value` | One cell value |
| `style` | Text style for one cell |
| `table` | ReportLab table object |

### Line-by-line explanation

```python
table_rows = []
```

Starts an empty list for table rows.

```python
for row_number, row in enumerate(rows):
```

Loops through rows.

`enumerate()` gives both:

- the row number
- the row values

```python
cells = []
```

Starts an empty list for one row of cells.

```python
for value in row:
```

Loops through each cell value in the row.

```python
style = styles["Small"]
```

Uses the small text style by default.

```python
if row_number == 0:
```

Checks if this is the first row.

The first row is treated as the header.

```python
style = ParagraphStyle(...)
```

Creates a special white bold header style.

```python
cells.append(Paragraph(str(value), style))
```

Creates a PDF paragraph for the cell and adds it to the row.

```python
table_rows.append(cells)
```

Adds the completed row to the table.

```python
table = Table(table_rows, colWidths=widths, repeatRows=1)
```

Creates a ReportLab table.

`repeatRows=1` means repeat the header row if the table spans pages.

```python
table.setStyle(TableStyle([...]))
```

Applies styles to the table.

The style adds:

- blue header background
- grid lines
- top alignment
- alternating row background colors
- cell padding

```python
return table
```

Returns the styled table.

### Connection to next code

`make_pdf()` uses this helper many times.

## Function: `simple_value`

```python
def simple_value(value):
```

### What this function does

This function formats values before putting them into PDF tables.

It makes timestamps, integers, and floats easier to read.

### Input parameter

| Parameter | Meaning |
| --- | --- |
| `value` | One value from a DataFrame cell |

### Line-by-line explanation

```python
if isinstance(value, pd.Timestamp):
    return value.isoformat()
```

If the value is a pandas timestamp, convert it to ISO text.

```python
if isinstance(value, (np.integer, int)):
    return f"{int(value):,}"
```

If the value is an integer, add comma separators.

Example:

```text
1000
```

becomes:

```text
1,000
```

```python
if isinstance(value, (np.floating, float)):
    return f"{float(value):.3f}".rstrip("0").rstrip(".")
```

If the value is a floating-point number, show up to 3 decimal places.

Then remove unnecessary trailing zeroes.

```python
return str(value)
```

For everything else, convert it to text.

### Return value

Returns a clean text version of the value.

### Connection to next function

`dataframe_rows()` uses `simple_value()`.

## Function: `dataframe_rows`

```python
def dataframe_rows(dataframe, columns):
```

### What this function does

This function turns selected DataFrame columns into rows for a PDF table.

### Input parameters

| Parameter | Meaning |
| --- | --- |
| `dataframe` | A pandas DataFrame |
| `columns` | List of column names to include |

### Line-by-line explanation

```python
rows = [columns]
```

Starts the table rows with the column names as the header row.

```python
for _, row in dataframe[columns].iterrows():
```

Loops through each row in the selected columns.

The underscore `_` means:

```text
There is a value here, but the code does not need it.
```

`iterrows()` lets the code go through DataFrame rows one at a time.

```python
rows.append([simple_value(row[column]) for column in columns])
```

Creates one output row.

This is a list comprehension.

It loops through each column and formats the value with `simple_value()`.

```python
return rows
```

Returns the rows.

### Connection to next code

`make_pdf()` uses this to build tables from DataFrames.

## Function: `add_chart`

```python
def add_chart(story, path, caption, styles):
```

### What this function does

This helper adds one chart image to the PDF.

### Input parameters

| Parameter | Meaning |
| --- | --- |
| `story` | The PDF content list |
| `path` | Path to the chart image |
| `caption` | Text under the chart |
| `styles` | PDF text styles |

### Important variables

| Variable | Meaning |
| --- | --- |
| `image` | Opened chart image |
| `image_width` | Original image width in pixels |
| `image_height` | Original image height in pixels |
| `scale` | Resize factor so the image fits the PDF page |

### Line-by-line explanation

```python
with PILImage.open(path) as image:
```

Opens the chart image.

`with` makes sure the image file is closed automatically.

```python
image_width, image_height = image.size
```

Gets image size.

```python
scale = min((6.7 * inch) / image_width, (4.3 * inch) / image_height)
```

Calculates how much to resize the image so it fits inside the PDF.

`min(...)` chooses the smaller scale so width and height both fit.

```python
story.append(Image(str(path), width=image_width * scale, height=image_height * scale))
```

Adds the image to the PDF story.

```python
story.append(Paragraph(caption, styles["Small"]))
```

Adds a caption below the chart.

```python
story.append(Spacer(1, 0.1 * inch))
```

Adds a little blank space after the chart.

### Return value

This function does not return anything.

It changes the `story` list by adding items to it.

### Connection to next code

`make_pdf()` calls this function for every chart.

## Function: `make_pdf`

```python
def make_pdf(user_data, summary, cluster_centers, inertias, chart_paths):
```

### What this function does

This function creates the PDF report.

It is Step 7 of the project.

The current PDF includes:

- cover page
- final processed dataset sample
- cluster results
- cluster centers
- algorithm settings
- charts

The PDF does not include dataset overview or column metadata sections.

### Input parameters

| Parameter | Meaning |
| --- | --- |
| `user_data` | Final user-level DataFrame |
| `summary` | Cluster summary DataFrame |
| `cluster_centers` | Cluster center table |
| `inertias` | Dictionary of elbow curve inertia values |
| `chart_paths` | Dictionary of chart file paths |

### Important variables

| Variable | Meaning |
| --- | --- |
| `base_styles` | Default ReportLab styles |
| `styles` | Custom PDF styles |
| `pdf_path` | Path to `output/analysis_report.pdf` |
| `document` | ReportLab PDF document object |
| `story` | List of things to place in the PDF |
| `final_export` | Final user table used for preview |
| `final_preview_columns` | Columns shown in the PDF preview table |
| `cluster_rows` | Rows for the cluster summary table |
| `center_columns` | Columns shown in the cluster centers table |
| `settings_rows` | Rows for algorithm settings |
| `chart_captions` | Chart names and captions |

### Line-by-line explanation

```python
print_section("STEP 7: CREATE THE PDF REPORT")
```

Prints the Step 7 heading.

```python
base_styles = getSampleStyleSheet()
```

Loads default ReportLab text styles.

```python
styles = {
    "Title": ParagraphStyle(...),
    "Subtitle": ParagraphStyle(...),
    "Heading": ParagraphStyle(...),
    "Subheading": ParagraphStyle(...),
    "Small": ParagraphStyle(...),
}
```

Creates custom styles for the PDF.

The code defines:

- title style
- subtitle style
- heading style
- subheading style
- small body/table style

```python
pdf_path = OUTPUT_DIR / "analysis_report.pdf"
```

Sets the output PDF path.

```python
document = SimpleDocTemplate(...)
```

Creates the PDF document.

It sets:

- page size
- left margin
- right margin
- top margin
- bottom margin

```python
story = []
```

Creates an empty story list.

In ReportLab, the story is a list of things that will be placed into the PDF.

### Cover page

```python
story.append(Spacer(1, 2.0 * inch))
```

Adds blank space at the top.

```python
story.append(Paragraph("K-Means Cluster Export Report", styles["Title"]))
```

Adds the report title.

```python
story.append(Paragraph("E-Commerce Dataset Outputs", styles["Subtitle"]))
```

Adds a subtitle.

```python
story.append(Paragraph(f"Generated on {date.today().isoformat()}", styles["Subtitle"]))
```

Adds today's date.

```python
story.append(PageBreak())
```

Starts a new page.

### Final processed dataset table

```python
final_export = user_data[["user_id"] + CLUSTER_FEATURES + ["cluster", "cluster_label"]]
```

Selects columns for the final dataset preview.

```python
final_preview_columns = [...]
```

Lists the columns to show in the PDF table.

```python
story.append(Paragraph("1. Final Processed Dataset", styles["Heading"]))
```

Adds the section heading.

```python
story.append(Paragraph("Final Dataset Sample", styles["Subheading"]))
```

Adds the subsection heading.

```python
story.append(pdf_table(...))
```

Creates and adds a PDF table.

```python
dataframe_rows(final_export.head(5), final_preview_columns)
```

Takes the first 5 rows and selected columns.

### Cluster summary table

```python
cluster_rows = [
    ["Cluster", "Users", "Conversion", "Interactions", "Time/Session", "Avg Price", "Cart User Rate"]
]
```

Creates the header row.

```python
for _, row in summary.iterrows():
```

Loops through each row in the summary DataFrame.

```python
cluster_rows.append([...])
```

Adds one row for each cluster.

Values are formatted with:

- `percent()`
- `money()`
- f-strings

### Cluster centers table

```python
center_columns = ["cluster_label"] + CLUSTER_FEATURES
```

Chooses columns for the cluster centers table.

```python
story.append(Paragraph("Cluster Centers", styles["Subheading"]))
```

Adds a heading.

```python
story.append(pdf_table(dataframe_rows(cluster_centers[center_columns], center_columns), ...))
```

Adds the cluster centers table.

### Algorithm settings table

```python
settings_rows = [
    ["Item", "Value"],
    ["Algorithm", "K-Means clustering"],
    ["Number of clusters", str(len(cluster_centers))],
    ["Initialization", "k-means++"],
    ["Random state", "42"],
    ["n_init", "10"],
    ["Scaling method", "StandardScaler"],
    ["Elbow k values", ", ".join(str(k) for k in inertias.keys())],
]
```

Creates the algorithm settings table.

`len(cluster_centers)` gives the number of clusters.

### Charts section

```python
chart_captions = [
    ("elbow", "Elbow Curve"),
    ("cluster_sizes", "Cluster Distribution"),
    ...
]
```

Creates a list of chart keys and captions.

```python
for index, (chart_key, caption) in enumerate(chart_captions):
```

Loops through each chart.

```python
add_chart(story, chart_paths[chart_key], caption, styles)
```

Adds the chart image to the PDF.

```python
if index in [1, 3, 5]:
    story.append(PageBreak())
```

Adds page breaks after some charts.

### Build and return the PDF

```python
document.build(story)
```

Creates the actual PDF file.

```python
print(f"Saved PDF report: {pdf_path}")
```

Prints where the PDF was saved.

```python
return pdf_path
```

Returns the PDF path.

### Connection to next function

After the PDF is created, `main()` calls:

```python
save_outputs(user_data, summary, cluster_centers)
```

## Function: `save_outputs`

```python
def save_outputs(user_data, summary, cluster_centers):
```

### What this function does

This function saves CSV output files into the output folder.

It is Step 8 of the project.

### Input parameters

| Parameter | Meaning |
| --- | --- |
| `user_data` | Final user-level DataFrame |
| `summary` | Cluster summary DataFrame |
| `cluster_centers` | Cluster center DataFrame |

### Important variables

| Variable | Meaning |
| --- | --- |
| `final_export` | Final user dataset columns to export |
| `summary_columns` | Columns saved to `cluster_summary.csv` |
| `center_columns` | Columns saved to `cluster_centers.csv` |
| `user_segments_path` | Output path for user segments |
| `cluster_summary_path` | Output path for cluster summary |
| `cluster_centers_path` | Output path for cluster centers |

### Line-by-line explanation

```python
print_section("STEP 8: SAVE OUTPUT FILES")
```

Prints the Step 8 heading.

```python
final_export = user_data[["user_id"] + CLUSTER_FEATURES + ["cluster", "cluster_label"]]
```

Selects columns for the final user segments CSV.

```python
summary_columns = [...]
```

Lists the columns to save from the summary DataFrame.

```python
center_columns = ["cluster", "cluster_label"] + CLUSTER_FEATURES
```

Lists the columns to save from `cluster_centers`.

```python
user_segments_path = OUTPUT_DIR / "user_segments.csv"
cluster_summary_path = OUTPUT_DIR / "cluster_summary.csv"
cluster_centers_path = OUTPUT_DIR / "cluster_centers.csv"
```

Creates file paths for output CSV files.

```python
final_export.to_csv(user_segments_path, index=False)
```

Saves the final user segments CSV.

`index=False` means:

```text
Do not save pandas row numbers as an extra CSV column.
```

```python
summary[summary_columns].to_csv(cluster_summary_path, index=False)
```

Saves cluster summary CSV.

```python
cluster_centers[center_columns].to_csv(cluster_centers_path, index=False)
```

Saves cluster centers CSV.

```python
return [user_segments_path, cluster_summary_path, cluster_centers_path]
```

Returns a list of saved file paths.

### Connection to next code

`main()` prints these returned file paths in the final console summary.

## Function: `main`

```python
def main():
```

### What this function does

This is the main controller for the whole project.

It runs all steps in order.

### Input parameters

This function has no input parameters.

### Important variables

| Variable | Meaning |
| --- | --- |
| `data` | Raw CSV DataFrame |
| `user_data` | User-level DataFrame |
| `scaler` | StandardScaler object |
| `scaled_features` | Scaled numeric feature values |
| `inertias` | Elbow curve inertia values |
| `cluster_centers` | Cluster center table |
| `summary` | Cluster summary table |
| `chart_paths` | Dictionary of chart file paths |
| `pdf_path` | PDF file path |
| `extra_files` | List of CSV output paths |

### Line-by-line explanation

```python
OUTPUT_DIR.mkdir(exist_ok=True)
```

Creates the output folder if it does not already exist.

`exist_ok=True` means:

```text
Do not crash if the folder already exists.
```

```python
data = load_data()
```

Runs Step 1 and stores the raw data.

```python
user_data = make_user_data(data)
```

Runs Step 2 and creates user-level data.

```python
scaler = StandardScaler()
scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])
```

Creates and applies feature scaling.

```python
print("\nScaled the clustering features with StandardScaler.")
```

Prints a message.

```python
inertias = make_elbow_curve(scaled_features)
```

Runs Step 3 and saves the elbow curve.

```python
user_data, cluster_centers = run_kmeans(user_data, scaled_features, scaler)
```

Runs Step 4.

This returns two values, so the code stores both.

```python
summary = make_cluster_summary(user_data)
```

Runs Step 5.

```python
chart_paths = make_charts(user_data, summary)
```

Runs Step 6 and saves charts.

```python
pdf_path = make_pdf(user_data, summary, cluster_centers, inertias, chart_paths)
```

Runs Step 7 and saves the PDF.

```python
extra_files = save_outputs(user_data, summary, cluster_centers)
```

Runs Step 8 and saves CSV files.

```python
print_section("STEP 9: FINAL CONSOLE SUMMARY")
```

Starts the final console summary.

```python
print("Final cluster table:")
print(summary.to_string(index=False))
```

Prints the final cluster summary.

```python
print("\nFiles created:")
```

Prints a heading for saved files.

```python
print(f"- created: {pdf_path}")
```

Prints the PDF path.

```python
for path in chart_paths.values():
    print(f"- created: {path}")
```

Loops through chart paths and prints them.

```python
for path in extra_files:
    print(f"- created: {path}")
```

Loops through extra file paths and prints them.

```python
print("\nSUCCESS: K-Means clustering export complete.")
print(f"All outputs saved in: {OUTPUT_DIR}")
```

Prints the success message.

### Return value

`main()` does not return anything.

It runs the whole program.

## Final line: `main()`

At the bottom of the file:

```python
main()
```

This calls the `main()` function.

That is why the program starts automatically when you run:

```bash
python main.py
```

## K-Means Explained Simply

### What is a cluster?

A cluster is a group of similar rows.

In this project, a cluster is a group of similar users.

### What is a centroid?

A centroid is the center point of a cluster.

Imagine each user is a point on a graph.

The centroid is the center of a group of points.

K-Means moves centroids until the groups become stable.

### What does `k` mean?

`k` means the number of clusters.

If you enter:

```text
3
```

K-Means creates 3 clusters.

If you enter:

```text
6
```

K-Means creates 6 clusters.

In the current project, the charts have six fixed cluster colors, so `k` should usually be between 2 and 6.

### What is inertia?

Inertia measures how close users are to their cluster center.

Lower inertia usually means users are closer to their centroids.

But lower inertia always happens when you add more clusters, so you should not just choose the biggest `k`.

### What is the elbow curve?

The elbow curve plots:

- x-axis: number of clusters `k`
- y-axis: inertia

You look for a bend or "elbow" in the line.

That bend can suggest a reasonable number of clusters.

### Why scaling features is important

K-Means uses distance.

If one column has large numbers, it can overpower other columns.

Example:

```text
total_time_spent: 100, 200, 300
conversion_rate: 0, 1
```

Without scaling, `total_time_spent` may matter too much because its numbers are bigger.

`StandardScaler` fixes this by putting columns on a similar scale.

### What does `fit()` mean?

`fit()` means:

```text
Learn from the data.
```

For K-Means, this means finding cluster centroids.

### What does `fit_predict()` mean?

`fit_predict()` means:

```text
Learn the clusters, then return the cluster number for each row.
```

In the project:

```python
user_data["cluster"] = kmeans.fit_predict(scaled_features)
```

This creates the `cluster` column.

### What does `cluster_centers_` mean?

`cluster_centers_` is a scikit-learn attribute.

It stores the center point of each cluster.

The underscore at the end usually means:

```text
This value exists after the model has been fitted.
```

### What does `inverse_transform()` mean?

The cluster centers are first in scaled form.

Scaled values are useful for the model but hard for humans to read.

`inverse_transform()` changes the values back to the original scale.

Example idea:

```text
scaled value -> original value
```

That is why `cluster_centers.csv` is readable.

## Pandas Operations Explained

### `pd.read_csv`

```python
pd.read_csv(DATA_FILE)
```

Reads a CSV file into a DataFrame.

### Selecting columns

```python
data["price"]
```

Selects one column.

```python
user_data[CLUSTER_FEATURES]
```

Selects multiple columns using a list.

### Creating new columns

```python
user_data["conversion_rate"] = ...
```

Creates or replaces a column.

### `groupby`

```python
data.groupby("user_id")
```

Groups rows with the same `user_id`.

### `agg`

```python
.agg(total_conversions=("is_conversion", "sum"))
```

Calculates summary values for each group.

### `reset_index`

```python
.reset_index()
```

Turns an index back into a normal column.

### `sort_values`

```python
.sort_values("cluster")
```

Sorts rows by a column.

### `value_counts`

```python
user_data["cluster"].value_counts()
```

Counts how many times each value appears.

### `to_string`

```python
summary.to_string(index=False)
```

Turns a DataFrame into printable text.

### `crosstab`

```python
pd.crosstab(user_data["cluster_label"], user_data["primary_device"], normalize="index")
```

Creates a table that counts or calculates percentages across two columns.

### `reindex`

```python
device_table.reindex(cluster_labels)
```

Reorders rows to match a list.

### `map`

```python
summary["cluster"].map(lambda value: f"Cluster {value}")
```

Applies a function to every value in a column.

### `mean`

```python
summary["size"].mean()
```

Calculates an average.

The project uses `mean` in many grouped summaries.

### `sum`

```python
data.isna().sum().sum()
```

Adds values together.

The project uses this to count missing values.

### Other pandas operations used

| Operation | Meaning in this project |
| --- | --- |
| `pd.to_numeric` | Converts a column to numbers |
| `head()` | Shows the first rows |
| `merge()` | Joins tables together |
| `rename()` | Renames columns |
| `clip(0, 1)` | Keeps values between 0 and 1 |
| `nunique` | Counts unique values |
| `max` | Finds maximum value |
| `count` | Counts values |
| `to_csv` | Saves a DataFrame as a CSV file |
| `iterrows()` | Loops through DataFrame rows |

## Plotting Operations Explained

### `plt.figure`

Starts a new chart.

```python
plt.figure(figsize=(8, 5))
```

### `plt.plot`

Creates a line chart.

Used for the elbow curve.

### `plt.pie`

Creates a pie chart.

Used for cluster sizes.

### `plt.bar`

Creates a bar chart.

Used for conversion rate and average price.

### `plt.axhline`

Adds a horizontal line.

Used to show the average conversion rate.

### `plt.title`

Adds a chart title.

### `plt.xlabel`

Adds an x-axis label.

### `plt.ylabel`

Adds a y-axis label.

### `plt.xticks`

Controls x-axis tick labels.

The project also rotates labels:

```python
plt.xticks(rotation=20, ha="right")
```

### `plt.legend`

Shows the chart legend.

### `plt.grid`

Adds grid lines.

### `plt.tight_layout`

Fixes chart spacing so labels fit.

### `plt.savefig`

Saves the chart as a file.

### `plt.close`

Closes the chart so the next chart does not mix with it.

### `sns.boxplot`

Creates a boxplot.

Used to show the spread of interactions by cluster.

### DataFrame `.plot()`

```python
device_table.plot(kind="bar", stacked=True)
```

Creates a chart directly from a pandas DataFrame.

The project uses this for stacked bar charts.

## Chart Explanations

### Elbow curve

File:

```text
output/elbow_curve.png
```

Data used:

- scaled user features
- K-Means inertia values for `k = 2` to `6`

X-axis:

```text
Number of clusters (k)
```

Y-axis:

```text
Inertia
```

What to learn:

The elbow curve helps you choose a reasonable number of clusters.

Look for where the line bends.

### Cluster size pie chart

File:

```text
output/cluster_sizes.png
```

Data used:

- `summary["size"]`
- cluster labels

What it shows:

How users are divided across clusters.

What to learn:

You can see whether one cluster is very large or very small.

### Conversion rate bar chart

File:

```text
output/conversion_by_cluster.png
```

Data used:

- `summary["avg_conversion_rate"]`

X-axis:

```text
Cluster labels
```

Y-axis:

```text
Conversion rate (%)
```

What to learn:

You can see which clusters have higher or lower average conversion rates.

The dashed line shows the average conversion rate across clusters.

### Interactions boxplot

File:

```text
output/interactions_by_cluster.png
```

Data used:

- `user_data["cluster_label"]`
- `user_data["total_interactions"]`

X-axis:

```text
Clusters
```

Y-axis:

```text
Total interactions per user
```

What to learn:

You can see how spread out user interactions are inside each cluster.

A boxplot shows more detail than a simple average.

### Average price bar chart

File:

```text
output/price_by_cluster.png
```

Data used:

- `summary["avg_price"]`

X-axis:

```text
Clusters
```

Y-axis:

```text
Average price ($)
```

What to learn:

You can see which clusters interact with higher-priced or lower-priced products.

### Device distribution stacked bar chart

File:

```text
output/device_distribution.png
```

Data used:

- `user_data["cluster_label"]`
- `user_data["primary_device"]`

X-axis:

```text
Clusters
```

Y-axis:

```text
Users (%)
```

What to learn:

You can see the percentage of device types inside each cluster.

Example device types include:

- android
- desktop
- ios
- tablet

### Region distribution stacked bar chart

File:

```text
output/region_distribution.png
```

Data used:

- `user_data["cluster_label"]`
- `user_data["primary_region"]`

X-axis:

```text
Clusters
```

Y-axis:

```text
Users (%)
```

What to learn:

You can see the percentage of regions inside each cluster.

Example regions include:

- AU
- BR
- CA
- DE
- FR
- IN
- JP
- UK
- US

## PDF Report Explanation

The PDF file is:

```text
output/analysis_report.pdf
```

The current PDF contains:

1. Cover page
2. Final processed dataset sample
3. Cluster results
4. Cluster centers
5. Algorithm settings
6. Charts

The PDF is created with ReportLab.

The code builds a list called:

```python
story
```

The story contains paragraphs, tables, images, spacers, and page breaks.

Then this line creates the PDF:

```python
document.build(story)
```

## CSV Output Explanation

### `output/user_segments.csv`

This file has one row per user.

Important columns:

| Column | Meaning |
| --- | --- |
| `user_id` | User ID |
| `total_interactions` | Number of events for the user |
| `total_time_spent` | Total seconds spent |
| `conversion_rate` | Conversions divided by sessions |
| `avg_price` | Average product price |
| `avg_session_length` | Average session length |
| `num_sessions` | Number of sessions |
| `count_add_to_cart` | Add-to-cart count |
| `cluster` | Numeric cluster ID |
| `cluster_label` | Text cluster label |

### `output/cluster_summary.csv`

This file has one row per cluster.

It summarizes the users in each cluster.

Important columns:

| Column | Meaning |
| --- | --- |
| `cluster` | Numeric cluster ID |
| `cluster_label` | Label like `Cluster 0` |
| `size` | Number of users in the cluster |
| `pct_of_users` | Share of users in the cluster |
| `avg_conversion_rate` | Average conversion rate |
| `avg_interactions` | Average interactions |
| `avg_time_per_session` | Average time per session |
| `avg_price` | Average product price |
| `avg_sessions` | Average number of sessions |
| `add_to_cart_user_rate` | Share of users who added to cart |

### `output/cluster_centers.csv`

This file shows the center point of each cluster.

It uses the original feature scale because the code uses:

```python
scaler.inverse_transform(kmeans.cluster_centers_)
```

That makes the centers easier to understand.

## How to Run the Project

### 1. Open a terminal in the project folder

The folder should contain:

```text
main.py
e-commerce website data sheet.csv
requirements.txt
```

### 2. Install dependencies

Run:

```bash
pip install -r requirements.txt
```

This installs:

```text
pandas
numpy
scikit-learn
matplotlib
seaborn
reportlab
pillow
```

### 3. Run the script

Run:

```bash
python main.py
```

### 4. Enter the cluster number `k`

The program will ask:

```text
Enter the number of clusters (k):
```

Type a number and press Enter.

Example:

```text
6
```

The current chart color list has six colors, so a beginner-safe choice is:

```text
2, 3, 4, 5, or 6
```

### 5. Check the output folder

After the script finishes, open:

```text
output/
```

You should see the PDF, CSV files, and charts.

## How to Inspect Variables in Python Interactive Mode

You can run Python in interactive mode like this:

```bash
python -i main.py
```

Important detail:

The project creates variables like `user_data`, `summary`, and `cluster_centers` inside the `main()` function.

Local variables inside a function are not automatically available after the function finishes.

So after `python -i main.py` finishes, you can recreate the variables manually in the interactive console.

Example:

```python
data = load_data()
user_data = make_user_data(data)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])

inertias = make_elbow_curve(scaled_features)
user_data, cluster_centers = run_kmeans(user_data, scaled_features, scaler)
summary = make_cluster_summary(user_data)
chart_paths = make_charts(user_data, summary)
```

Now you can inspect variables:

```python
user_data.head()
summary
cluster_centers
chart_paths
```

You can also inspect columns:

```python
user_data.columns
summary.columns
cluster_centers.columns
```

You can check cluster counts:

```python
user_data["cluster"].value_counts()
```

## Expected Outputs

After running the script successfully, expect:

### PDF

```text
output/analysis_report.pdf
```

### CSV files

```text
output/user_segments.csv
output/cluster_summary.csv
output/cluster_centers.csv
```

### Chart files

```text
output/elbow_curve.png
output/cluster_sizes.png
output/conversion_by_cluster.png
output/interactions_by_cluster.png
output/price_by_cluster.png
output/device_distribution.png
output/region_distribution.png
```

### Temporary Python cache

You may also see:

```text
__pycache__/
output/__pycache__/
```

These are temporary Python cache folders.

They are not important project outputs.

## Troubleshooting

### Error: `ModuleNotFoundError`

Example:

```text
ModuleNotFoundError: No module named 'pandas'
```

Meaning:

Python cannot find a required library.

Fix:

```bash
pip install -r requirements.txt
```

### Error: CSV file not found

Example:

```text
FileNotFoundError
```

Meaning:

The script cannot find:

```text
e-commerce website data sheet.csv
```

Fix:

- make sure the CSV file is in the same folder as `main.py`
- make sure the file name is exactly the same
- run the command from the project folder

### Error: wrong CSV path

The code builds the path like this:

```python
DATA_FILE = PROJECT_DIR / "e-commerce website data sheet.csv"
```

That means the CSV is expected beside `main.py`.

If you move the CSV, update `DATA_FILE`.

### Error: invalid input for `k`

If you type:

```text
three
```

Python cannot convert that to an integer.

The code uses:

```python
int(input(...))
```

Fix:

Type a whole number:

```text
3
```

### Error: chart colors fail when `k` is too large

The code has six cluster colors:

```python
CLUSTER_COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2", "#EDC948"]
```

If you enter more than 6 clusters, the chart code may not have enough colors.

Beginner-safe fix:

Use a `k` value from 2 to 6.

If you want more than 6 clusters, add more colors to `CLUSTER_COLORS`.

### Error: column not found

Example:

```text
KeyError: 'price'
```

Meaning:

The CSV does not have a column the code expects.

Fix:

Check the CSV header row.

The project expects these columns:

```text
session_id, user_id, timestamp_utc, event_index, user_action, product_id, category, brand, price, channel, device_type, region, traffic_source, time_spent_sec, session_length, interaction_count, is_conversion, drop_off_flag
```

### Charts are not saving

Check:

- the `output/` folder exists
- you have permission to write files
- no chart file is open in another program that locks it

The code creates the folder with:

```python
OUTPUT_DIR.mkdir(exist_ok=True)
```

### Python interactive console does not show `user_data`

Reason:

`user_data` is created inside `main()`.

Variables inside a function are local.

Fix:

After running:

```bash
python -i main.py
```

create the variables manually:

```python
data = load_data()
user_data = make_user_data(data)
```

Then continue with the steps shown in the interactive mode section.

### PDF does not update

Make sure the script finished successfully.

The PDF is created in Step 7:

```text
STEP 7: CREATE THE PDF REPORT
```

If the program stops before Step 7, the PDF will not be regenerated.

### Output values look different from this README

The exact cluster results depend on the `k` value you enter.

If you enter `3`, your clusters will differ from a run with `6`.

That is expected.

## Short Summary of the Whole Program

Here is the whole project in simple steps:

1. Load the e-commerce CSV file.
2. Convert important columns to numbers.
3. Check for missing data.
4. Group raw rows into one row per user.
5. Calculate user behavior features.
6. Scale numeric features.
7. Create an elbow curve for `k = 2` to `6`.
8. Ask the user for the number of clusters.
9. Run K-Means.
10. Add cluster labels to users.
11. Summarize each cluster.
12. Create charts.
13. Create a PDF report.
14. Save CSV output files.
15. Print a final success message.

The main idea is:

```text
Raw website events -> user features -> scaled numbers -> K-Means clusters -> charts, CSVs, and PDF report
```
