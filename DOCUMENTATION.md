# Detailed Documentation for `main.py`

 `main.py` file in detail. It is written for someone who is still learning Python, pandas, machine learning, charts, and PDF generation.

The goal is that you can read this document and understand what the program does, why each library is used, what each function does, and how the whole project runs from start to finish.

## What This Project Does

The project analyzes an e-commerce CSV file. The CSV has transaction or event rows, such as product views, clicks, add-to-cart actions, and purchases.

The program:

1. Finds and loads the CSV file.
2. Checks that the required columns are present.
3. Converts important columns to numeric values.
4. Converts timestamps if the timestamp column exists.
5. Prints basic information about the dataset.
6. Groups many transaction rows into one row per user.
7. Creates behavior features for each user.
8. Scales those features.
9. Runs K-Means clustering with 3 clusters.
10. Gives each cluster a business-friendly name.
11. Creates charts.
12. Creates a PDF report.
13. Saves output files.

## Important Beginner Concepts

### CSV File

A CSV file is a table saved as text. CSV means "comma-separated values". Each row is a record, and each column is a field.

In this project, each row is an e-commerce event. One user can appear in many rows.

### DataFrame

`pandas` uses a table object called a `DataFrame`. You can think of it as a spreadsheet inside Python.

Example:

```python
data = pd.read_csv(csv_path)
```

This reads a CSV file and stores it as a pandas DataFrame named `data`.

### Series

A pandas `Series` is one column from a DataFrame.

Example:

```python
data["price"]
```

This gets the `price` column.

### Grouping

Grouping means combining rows that share the same value.

Example:

```python
data.groupby("user_id")
```

This groups all rows that belong to the same user.

### K-Means

K-Means is a clustering algorithm. It groups similar rows together. In this project, each row used by K-Means is one user.

The program uses:

```python
KMeans(n_clusters=3, init="k-means++", random_state=42, n_init=10)
```

That means:

| Part | Meaning |
| --- | --- |
| `n_clusters=3` | Make 3 customer groups. |
| `init="k-means++"` | Use a smarter method to pick starting cluster centers. |
| `random_state=42` | Make the result repeatable each time the program runs. |
| `n_init=10` | Try 10 starting positions and keep the best result. |

### Scaling

K-Means uses distance. If one column has very large numbers and another has small numbers, the large-number column can dominate the result.

`StandardScaler` solves this by putting numeric columns on a similar scale.

### Inertia

Inertia is used in the elbow curve. It measures how close points are to their cluster centers. Lower inertia usually means tighter clusters, but too many clusters can make the result harder to explain.

### Silhouette Score

The silhouette score measures how well rows fit inside their assigned clusters. Higher is better.

### Davies-Bouldin Score

The Davies-Bouldin score measures how compact and separated the clusters are. Lower is better.

## Libraries Used

The import section is at lines 1 to 26.

| Library | Import Line | Used For |
| --- | --- | --- |
| `os` | line 1 | Reading the optional `OUTPUT_DIR` environment variable. |
| `shutil` | line 2 | Copying `main.py` into the output folder. |
| `sys` | line 3 | Printing errors and exiting with an error code. |
| `textwrap` | line 4 | Wrapping long console text so it is easier to read. |
| `date` | line 5 | Getting today's date for reports and summaries. |
| `Path` | line 6 | Working with file and folder paths safely. |
| `matplotlib` | line 8 | Setting the chart backend. |
| `matplotlib.pyplot` | line 13 | Creating and saving charts. |
| `numpy` | line 14 | Numeric calculations such as safe division with `np.where`. |
| `pandas` | line 15 | Loading and processing table data. |
| `seaborn` | line 16 | Making charts look cleaner. |
| `PILImage` | line 17 | Reading image sizes before putting charts in the PDF. |
| `reportlab` imports | lines 18 to 23 | Creating the PDF report. |
| `KMeans` | line 24 | Running K-Means clustering. |
| clustering scores | line 25 | Calculating silhouette and Davies-Bouldin scores. |
| `StandardScaler` | line 26 | Scaling numeric features before clustering. |

## Program Structure

The file has 1,293 lines. It is split into clear sections.

| Lines | Section |
| --- | --- |
| 1-26 | Imports. |
| 29-86 | Project settings and constants. |
| 89-144 | Small helper functions. |
| 147-207 | Loading and exploring the CSV data. |
| 210-289 | Creating user-level data from transaction rows. |
| 292-304 | Scaling features. |
| 307-371 | Elbow curve and K-Means clustering. |
| 374-555 | Cluster summaries, names, insights, and recommendations. |
| 558-726 | Chart creation. |
| 729-1133 | PDF report creation. |
| 1136-1180 | Saving CSV, text summary, and script copy. |
| 1183-1234 | Final console summary. |
| 1237-1293 | Main program and error handling. |

## Lines 1-26: Imports

### Lines 1-6

```python
import os
import shutil
import sys
import textwrap
from datetime import date
from pathlib import Path
```

Line 1 imports `os`. This is used later to read an environment variable named `OUTPUT_DIR`. An environment variable is a setting outside the program.

Line 2 imports `shutil`. This library has file utility functions. The program uses `shutil.copy2()` to copy `main.py` into the output folder.

Line 3 imports `sys`. This is used at the end of the program to print errors to the error stream and exit with `sys.exit(1)` if something fails.

Line 4 imports `textwrap`. The program uses it to split long text into shorter lines for the console output.

Line 5 imports `date` from `datetime`. The program uses `date.today()` to write the current date in the report and text summary.

Line 6 imports `Path` from `pathlib`. `Path` makes file and folder paths easier to work with than plain strings.

### Lines 8-11

```python
import matplotlib

# Agg lets matplotlib save chart files without opening a chart window.
matplotlib.use("Agg")
```

Line 8 imports the main `matplotlib` package.


Line 11 tells matplotlib to use the `"Agg"` backend. A backend is the system matplotlib uses to draw charts. `"Agg"` is useful because this project saves charts as PNG files instead of opening chart windows.

### Lines 13-17

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image as PILImage
```

Line 13 imports `matplotlib.pyplot` and gives it the short name `plt`. Most chart commands use `plt`.

Line 14 imports NumPy as `np`. NumPy is used for numeric operations.

Line 15 imports pandas as `pd`. Pandas handles CSV loading, grouping, filtering, and saving.

Line 16 imports seaborn as `sns`. Seaborn is built on matplotlib and makes nicer statistical charts.

Line 17 imports Pillow's `Image` class as `PILImage`. It is renamed because ReportLab also has an `Image` class. Renaming avoids confusion.

### Lines 18-23

```python
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
```

These lines import pieces of ReportLab, the library used to create the PDF.

`colors` gives access to colors for tables and text.

`TA_CENTER` means text alignment center.

`letter` is the page size used for the PDF.

`ParagraphStyle` creates custom text styles.

`getSampleStyleSheet()` gives default ReportLab styles that can be changed.

`inch` is a measurement unit. For example, `0.55 * inch` is a PDF margin.

The `platypus` import includes PDF building blocks:

| Class | Meaning |
| --- | --- |
| `Image` | Places an image in the PDF. |
| `PageBreak` | Starts a new page. |
| `Paragraph` | Adds styled text. |
| `SimpleDocTemplate` | Creates the PDF document. |
| `Spacer` | Adds blank vertical space. |
| `Table` | Adds a table. |
| `TableStyle` | Styles a table. |

### Lines 24-26

```python
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
```

Line 24 imports K-Means from scikit-learn.

Line 25 imports two scoring functions for the clustering result.

Line 26 imports `StandardScaler`, which scales numeric features before K-Means.

## Lines 29-86: Project Settings

### Lines 29-31

These are separator comments. They make the code easier to scan.

### Lines 33-34

```python
PROJECT_TITLE = "Customer Segmentation Analysis Report"
PROJECT_SUBTITLE = "E-Commerce User Behavioral Clusters"
```

These constants store text used in the PDF report and text summary.

A constant is a value written near the top of the file so it can be reused in many places.

### Lines 36-37

```python
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJECT_DIR / "output")).resolve()
```

Line 36 finds the folder where `main.py` is located.

`__file__` means the path of the current Python file.

`Path(__file__)` turns that path into a Path object.

`.resolve()` turns it into a full absolute path.

`.parent` gets the folder containing the file.

Line 37 sets the output folder.

`os.environ.get("OUTPUT_DIR", PROJECT_DIR / "output")` means:

- If an environment variable named `OUTPUT_DIR` exists, use it.
- Otherwise, use a folder named `output` beside `main.py`.

`Path(...).resolve()` turns the selected output path into a full path.

### Lines 39-42

```python
DATASET_CANDIDATES = [
    "e-commerce_website_data_sheet.csv",
    "e-commerce website data sheet.csv",
]
```

This list stores the accepted CSV filenames. The program checks these names first.

Line 39 starts the list.

Lines 40 and 41 are the allowed names.

Line 42 ends the list.

### Lines 44-61

```python
REQUIRED_COLUMNS = [
    ...
]
```

This list stores the columns that must exist in the dataset.

Each string is a column name. The program checks this list before analysis.

The columns mean:

| Column | Meaning |
| --- | --- |
| `session_id` | Identifies a browsing session. |
| `user_id` | Identifies a user. |
| `user_action` | The action taken, such as view or purchase. |
| `product_id` | Identifies a product. |
| `category` | Product category. |
| `brand` | Product brand. |
| `price` | Product price. |
| `channel` | App, web, or another channel. |
| `device_type` | Device used by the user. |
| `region` | Region of the user. |
| `traffic_source` | Where the user came from. |
| `time_spent_sec` | Time spent in seconds. |
| `session_length` | Length of the session. |
| `interaction_count` | Count of interactions. |
| `is_conversion` | Whether the event became a conversion. |
| `drop_off_flag` | Whether the user dropped off. |

### Lines 63-72

```python
# These are the seven numeric columns used by K-Means.
CLUSTER_FEATURES = [
    ...
]
```

Line 63 is a comment explaining the purpose of the list.

Lines 64-72 define the exact features used for clustering.

These features are created later in the user-level table. K-Means uses only numeric columns, so all seven features are numbers.

### Lines 74-84

```python
CHART_FILES = {
    "elbow": "elbow_curve.png",
    ...
}
```

This dictionary maps a short chart name to a filename.

A dictionary stores key-value pairs.

Example:

```python
"elbow": "elbow_curve.png"
```

The key is `"elbow"`. The value is the actual filename.

This makes chart code shorter because the program can use `CHART_FILES["elbow"]`.

### Line 86

```python
CLUSTER_COLORS = ["#4E79A7", "#F28E2B", "#59A14F"]
```

This list stores three chart colors, one for each cluster.

The strings are hex color codes.

## Lines 89-144: Helper Functions

### Lines 93-96: `print_section()`

```python
def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
```

Line 93 defines a function named `print_section`. It takes one input, `title`.

Line 94 prints a blank line and 80 equal signs. `"\n"` is a newline. `"=" * 80` repeats the equal sign 80 times.

Line 95 prints the section title.

Line 96 prints another divider line.

This function keeps console output organized.

### Lines 99-100: `format_percent()`

```python
def format_percent(value, digits=1):
    return f"{value * 100:.{digits}f}%"
```

Line 99 defines a function that formats a decimal as a percentage.

`digits=1` means the default number of decimal places is 1.

Line 100 multiplies the value by 100 and formats it as text.

Example:

```python
format_percent(0.294)
```

returns:

```text
29.4%
```

### Lines 103-104: `format_money()`

```python
def format_money(value):
    return f"${value:,.2f}"
```

This formats a number as money.

The formatting means:

| Part | Meaning |
| --- | --- |
| `$` | Put a dollar sign at the start. |
| `,` | Add commas for thousands. |
| `.2f` | Show 2 decimal places. |

### Lines 107-108: `wrap_text()`

```python
def wrap_text(value, width=92):
    return "\n".join(textwrap.wrap(str(value), width=width))
```

Line 107 defines the function. It takes text and a maximum width.

Line 108:

- Converts the value to text with `str(value)`.
- Uses `textwrap.wrap()` to split long text into a list of shorter lines.
- Uses `"\n".join(...)` to combine those lines with newline characters.

This is used for long console insights.

### Lines 111-121: `most_common_value()`

```python
def most_common_value(series):
    # mode() gives the most common value. If there is a tie, we use the first one.
    clean_series = series.dropna()
    if clean_series.empty:
        return "Unknown"

    modes = clean_series.mode()
    if modes.empty:
        return str(clean_series.iloc[0])

    return str(modes.iloc[0])
```

This function finds the most common value in a pandas Series.

Line 111 defines the function.

Line 112 is a comment.

Line 113 removes missing values with `dropna()`.

Lines 114-115 return `"Unknown"` if there is nothing left after removing missing values.

Line 117 gets the most common value or values with `.mode()`.

Lines 118-119 handle a backup case where `.mode()` returns nothing.

Line 121 returns the first mode as a string.

This is used to find common device, region, category, and traffic source.

### Lines 124-139: `find_dataset_file()`

This function finds the CSV file.

Lines 125-129 loop through the accepted filenames:

```python
for filename in DATASET_CANDIDATES:
    csv_path = PROJECT_DIR / filename
    if csv_path.exists():
        return csv_path
```

`PROJECT_DIR / filename` joins the folder path with the filename.

`csv_path.exists()` checks whether the file exists.

If a file is found, it returns the path immediately.

Lines 131-134 do fallback search:

```python
matches = sorted(PROJECT_DIR.glob("*commerce*data*sheet*.csv"))
if matches:
    return matches[0]
```

`.glob()` searches for matching files. The `*` means "anything can appear here". This finds CSV files with `commerce`, `data`, and `sheet` in the name.

Lines 136-139 raise an error if no file is found.

### Lines 142-144: `make_output_folder()`

```python
def make_output_folder():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR
```

Line 142 defines the function.

Line 143 creates the output folder.

`parents=True` means parent folders can be created if needed.

`exist_ok=True` means Python should not crash if the folder already exists.

Line 144 returns the output folder path.

## Lines 147-207: Loading and Exploring the Dataset

### Lines 151-154

```python
def load_and_explore(csv_path):
    print_section("STEP 1: LOAD AND EXPLORE THE DATASET")

    data = pd.read_csv(csv_path)
```

Line 151 defines the function. It receives the CSV path.

Line 152 prints a console heading.

Line 154 reads the CSV file into a DataFrame called `data`.

### Lines 156-162

```python
missing_columns = []
for column in REQUIRED_COLUMNS:
    if column not in data.columns:
        missing_columns.append(column)

if missing_columns:
    raise ValueError(f"The dataset is missing required columns: {missing_columns}")
```

Line 156 creates an empty list.

Lines 157-159 check each required column. If a column is missing, it is added to the list.

Lines 161-162 stop the program with a clear error if anything is missing.

This prevents confusing errors later.

### Lines 164-167

```python
if "timestamp_utc" in data.columns:
    data["timestamp_utc"] = pd.to_datetime(data["timestamp_utc"], errors="coerce", utc=True)
```

The timestamp column is optional for parsing. If it exists, it is converted to a real date/time column.

`pd.to_datetime()` converts text dates into pandas datetime values.

`errors="coerce"` means bad dates become missing values instead of crashing.

`utc=True` means pandas treats the timestamps as UTC time.

### Lines 169-176

This list stores columns that should be numeric:

```python
numeric_columns = [
    "price",
    "time_spent_sec",
    ...
]
```

The program later converts these columns to numbers.

### Lines 178-181

```python
for column in numeric_columns:
    data[column] = pd.to_numeric(data[column], errors="coerce")
```

This loop converts each numeric column.

`pd.to_numeric()` tries to turn values into numbers.

`errors="coerce"` changes bad values into `NaN`, which means missing.

### Lines 183-185

```python
if data[numeric_columns].isna().any().any():
    print("Warning: some numeric values could not be converted, so they were filled with 0.")
    data[numeric_columns] = data[numeric_columns].fillna(0)
```

`data[numeric_columns]` selects only the numeric columns.

`.isna()` checks for missing values.

`.any().any()` checks whether any missing value exists anywhere in those columns.

If missing values exist, the program prints a warning and fills them with `0`.

### Lines 187-205

These lines print basic dataset exploration:

| Lines | Output |
| --- | --- |
| 187 | Loaded filename. |
| 188 | Number of rows and columns. |
| 190-191 | Column names. |
| 193-194 | Data types. |
| 196-197 | Summary statistics. |
| 199-200 | Missing values. |
| 202-205 | Basic conversion and drop-off rates. |

Important pandas utilities:

`data.shape` gives `(rows, columns)`.

`data.dtypes` gives the data type of each column.

`data.describe(include="all")` gives summary statistics for numeric and text columns.

`.transpose()` flips rows and columns so the output is easier to read.

`.head(25)` only shows the first 25 rows of the summary.

`.to_string()` prints a DataFrame as plain text.

### Line 207

```python
return data
```

This sends the cleaned DataFrame back to the main program.

## Lines 210-289: Creating User-Level Data

### Lines 214-220

```python
def aggregate_users(data):
    print_section("STEP 2: CREATE USER-LEVEL DATA")

    user_data = (
        data.groupby("user_id")
```

Line 214 defines the function.

Line 215 prints the section heading.

Line 220 starts grouping the DataFrame by `user_id`.

This is important because the original data has many rows per user. The clustering should happen on users, not individual events.

### Lines 221-234: Aggregation

The `.agg()` section creates new columns for each user.

Each line has this pattern:

```python
new_column=("old_column", "calculation")
```

Examples:

| Line | Code | Meaning |
| --- | --- | --- |
| 222 | `total_conversions=("is_conversion", "sum")` | Add conversions for each user. |
| 223 | `avg_price=("price", "mean")` | Average product price for each user. |
| 224 | `total_interactions=("session_id", "size")` | Count rows for each user. |
| 225 | `total_time_spent=("time_spent_sec", "sum")` | Add time spent for each user. |
| 226 | `num_sessions=("session_id", "nunique")` | Count unique sessions. |
| 227 | `primary_category=("category", most_common_value)` | Most common category. |
| 228 | `primary_device=("device_type", most_common_value)` | Most common device. |
| 229 | `primary_region=("region", most_common_value)` | Most common region. |
| 230 | `primary_traffic_source=("traffic_source", most_common_value)` | Most common traffic source. |
| 231 | `primary_channel=("channel", most_common_value)` | Most common channel. |

Line 233 uses `.reset_index()` so `user_id` becomes a normal column again.

### Lines 236-242: Average Session Length

Line 237 groups by both `user_id` and `session_id`, then takes the maximum session length for each session.

Line 238 groups those session values by `user_id` and calculates the average.

Line 239 renames the result to `avg_session_length`.

Line 241 merges that result into `user_data`.

Line 242 fills any missing average session length with `0`.

### Lines 244-263: Counting User Actions

Line 246 creates a crosstab:

```python
action_counts = pd.crosstab(data["user_id"], data["user_action"])
```

`pd.crosstab()` makes a table that counts how often each action appears for each user.

Lines 248-253 map action names to output column names.

Lines 255-263 loop through each action:

- If the action exists, it merges the action count into `user_data`.
- If the action does not exist, it creates a column filled with `0`.
- It fills missing values and converts the result to integers.

### Lines 264-270: Conversion Rate

```python
user_data["conversion_rate"] = np.where(
    user_data["num_sessions"] > 0,
    user_data["total_conversions"] / user_data["num_sessions"],
    0,
)
```

`np.where(condition, value_if_true, value_if_false)` works like an if statement for an entire column.

If `num_sessions` is greater than 0, conversion rate is:

```text
total_conversions / num_sessions
```

Otherwise, it is `0`.

Line 270 clips the result between 0 and 1. This prevents impossible rates below 0 or above 100 percent.

### Lines 272-276: Average Time Per Session

This uses the same `np.where()` idea.

If the user has sessions, average time per session is:

```text
total_time_spent / num_sessions
```

Otherwise it is `0`.

### Lines 278-280: Make Features Numeric

This loop makes sure all clustering features are numeric.

If a value cannot be converted, it becomes missing, then `.fillna(0)` replaces it with `0`.

### Lines 282-289: Print and Return

These lines print:

- how many user records were created
- the clustering feature names
- the first 5 user rows

Line 289 returns the user-level DataFrame.

## Lines 292-304: Scaling Features

### Lines 296-304

```python
def scale_features(user_data):
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])
    print("\nScaled the clustering features with StandardScaler.")
    return scaled_features, scaler
```

Line 296 defines the function.

Lines 297-299 are comments explaining why scaling matters.

Line 300 creates the scaler.

Line 301 fits the scaler and transforms the data.

`fit_transform()` does two things:

1. `fit`: learns the mean and standard deviation of each feature.
2. `transform`: changes the values into scaled values.

Line 303 prints confirmation.

Line 304 returns both the scaled data and the scaler object.

The scaler is returned because it is later used to convert cluster centers back to the original scale.

## Lines 307-371: Elbow Curve and K-Means

### Lines 311-343: `make_elbow_curve()`

Line 311 defines the function.

Line 312 prints the section heading.

Line 314 sets the highest `k` value. It uses the smaller value between 6 and `number of users - 1`.

Line 315-316 stop the program if there are too few users.

Line 318 creates a list of k values, usually `[2, 3, 4, 5, 6]`.

Line 319 creates an empty dictionary for inertia results.

Lines 321-325 loop over each k value:

- Create a K-Means model.
- Fit it to the scaled data.
- Store the inertia.
- Print the inertia.

Line 327 creates the output path for `elbow_curve.png`.

Lines 329-338 create and save the elbow chart:

| Line | Meaning |
| --- | --- |
| 329 | Create a figure 8 inches wide and 5 inches tall. |
| 330 | Plot k values on x-axis and inertia on y-axis. |
| 331 | Add chart title. |
| 332 | Add x-axis label. |
| 333 | Add y-axis label. |
| 334 | Show each k value on the x-axis. |
| 335 | Add light grid lines. |
| 336 | Adjust layout. |
| 337 | Save chart as PNG. |
| 338 | Close the chart to free memory. |

Lines 340-341 print messages.

Line 343 returns the inertia dictionary.

### Lines 346-371: `run_kmeans()`

Line 346 defines the function.

Line 347 prints the section heading.

Lines 349-350 check that there are enough users for 3 clusters.

Lines 352-353 are comments explaining the K-Means step.

Line 354 creates the K-Means model with 3 clusters.

Line 356 copies `user_data`. This avoids changing the original DataFrame by accident.

Line 357 runs K-Means and adds the cluster number to each user:

```python
user_data["cluster"] = kmeans.fit_predict(scaled_features)
```

`fit_predict()` trains the model and returns the cluster label for each row.

Lines 359-363 create a DataFrame of cluster centers.

`kmeans.cluster_centers_` gives centers in scaled units.

`scaler.inverse_transform()` converts those centers back to the original units.

Lines 365-366 print cluster sizes.

Lines 368-369 print average feature values by cluster.

Line 371 returns the updated user data and cluster centers.

## Lines 374-555: Cluster Summary, Names, Insights, and Recommendations

### Lines 378-399: `make_cluster_summary()`

This function summarizes each cluster.

Line 380 groups user data by `cluster`.

Lines 381-393 calculate metrics:

| Output Column | Meaning |
| --- | --- |
| `size` | Number of users in the cluster. |
| `avg_conversion_rate` | Mean conversion rate. |
| `avg_interactions` | Mean total interactions. |
| `avg_time_per_session` | Mean time per session. |
| `avg_price` | Mean product price. |
| `avg_sessions` | Mean number of sessions. |
| `common_device` | Most common device. |
| `common_region` | Most common region. |
| `common_traffic_source` | Most common traffic source. |
| `common_category` | Most common category. |
| `add_to_cart_user_rate` | Percent of users with at least one add-to-cart action. |

Line 394 resets the index so cluster is a normal column.

Line 395 sorts rows by cluster number.

Line 398 calculates each cluster's share of total users.

Line 399 returns the summary.

### Lines 402-434: `choose_cluster_names()`

This function assigns business-friendly names.

Line 404 creates an empty dictionary for names.

Line 405 creates a list to track used names.

Lines 407-411 find special clusters:

- highest conversion
- lowest conversion
- highest interactions
- lowest interactions
- highest price

Lines 413-432 loop through each row in the summary and choose a name.

The rules are:

| Condition | Name |
| --- | --- |
| Highest conversion | `High-Intent Buyers` |
| Lowest conversion and highest interactions | `Window Shoppers` |
| Lowest interactions | `Low-Engagement Visitors` |
| Highest price | `Premium Browsers` |
| Anything else | `Mid-Funnel Prospects` |

Lines 427-429 avoid duplicate names.

Line 431 stores the name in the dictionary.

Line 434 returns the dictionary.

### Lines 437-446: `add_cluster_names()`

This function adds the names to both tables.

Line 438 gets the dictionary from `choose_cluster_names()`.

Lines 440-441 copy the DataFrames.

Line 443 adds `cluster_name` to the user-level data.

Line 444 adds `cluster_name` to the summary data.

Line 446 returns both updated DataFrames.

### Lines 449-480: `print_cluster_summary()`

This function prints the cluster table to the console.

Lines 452-469 select the columns to show.

Lines 471-477 format percentages, money, and decimal places.

Line 479 prints a title.

Line 480 prints the formatted table.

### Lines 483-517: `make_cluster_insights()`

This function creates five written findings.

Lines 484-488 choose important clusters:

- largest segment
- best conversion segment
- weakest conversion segment
- highest price segment
- strongest add-to-cart segment

Lines 490-515 build a list of formatted insight sentences.

Line 517 returns the list.

### Lines 520-555: `recommendations_for_cluster()`

This function returns business recommendations based on the cluster name.

Line 521 converts the name to lowercase so text matching is easier.

Lines 523-528 return recommendations for high-intent buyers.

Lines 530-535 return recommendations for window shoppers.

Lines 537-542 return recommendations for premium browsers.

Lines 544-549 return recommendations for low-engagement visitors.

Lines 551-555 return default recommendations for any other segment.

## Lines 558-726: Chart Creation

### Lines 562-566: `save_chart()`

This helper function saves the current matplotlib chart.

Line 563 uses `plt.tight_layout()` so labels fit better.

Line 564 saves the chart as a PNG.

`dpi=300` means high resolution.

`bbox_inches="tight"` trims extra whitespace.

Line 565 closes the figure.

Line 566 prints the chart path.

### Lines 569-573: `make_chart_paths()`

This creates a dictionary of full chart paths.

It loops through `CHART_FILES` and joins each filename with the output folder.

### Lines 576-592: Start of `create_charts()`

Line 576 defines the chart function.

Line 577 prints the section heading.

Line 579 sets seaborn's chart style.

Line 581 creates all chart paths.

Lines 582-583 make sure the elbow chart already exists.

Lines 585-589 get cluster order, cluster names, and chart colors.

Line 592 prints that the elbow curve was already saved.

### Lines 594-608: Cluster Size Pie Chart

Line 595 creates a new figure.

Lines 596-598 create labels such as `C0: High-Intent Buyers`.

Lines 600-606 create the pie chart.

Important options:

| Option | Meaning |
| --- | --- |
| `summary["size"]` | Values used for pie slices. |
| `labels=labels` | Text beside each slice. |
| `autopct="%1.1f%%"` | Show percentages with 1 decimal place. |
| `startangle=90` | Rotate the chart so it starts at the top. |
| `colors=...` | Use cluster colors. |

Line 607 adds the title.

Line 608 saves the chart.

### Lines 610-619: Conversion Bar Chart

Line 612 converts conversion rates to percentages.

Line 613 creates a bar chart.

Line 614 adds a horizontal average line.

Lines 615-618 add title, label, rotated x-axis names, and legend.

Line 619 saves the chart.

### Lines 621-635: Interactions Boxplot

This chart shows the distribution of user interactions.

`sns.boxplot()` creates a box-and-whisker chart.

Important arguments:

| Argument | Meaning |
| --- | --- |
| `data=user_data` | Use the user-level DataFrame. |
| `x="cluster_name"` | Put cluster names on x-axis. |
| `y="total_interactions"` | Plot interactions on y-axis. |
| `hue="cluster_name"` | Color by cluster name. |
| `palette=color_map` | Use the chosen colors. |
| `legend=False` | Hide extra legend. |

Lines 631-635 add labels and save.

### Lines 637-643: Price Bar Chart

This chart compares average product price by cluster.

Line 639 creates the bars.

Lines 640-642 add title, y-axis label, and rotated x-axis labels.

Line 643 saves the chart.

### Lines 645-671: Scatter Plot

This chart plots users by:

- x-axis: total interactions
- y-axis: conversion rate

Lines 647-657 loop through each cluster and draw its users.

Line 648 filters the user data to one cluster.

Line 649 finds the cluster name.

Line 650 gets the color.

Lines 651-657 draw the scatter points.

Lines 659-666 draw cluster centers as black X marks.

Lines 667-671 add labels, legend, and save.

### Lines 673-682: Device Distribution Chart

Line 674 creates a crosstab that calculates percentages of device type within each cluster.

`normalize="index"` means each row becomes percentages that add to 100.

Line 675 orders rows by cluster names.

Line 676 makes a stacked bar chart.

Lines 677-681 add title, axis labels, rotated labels, and legend.

Line 682 saves the chart.

### Lines 684-693: Region Distribution Chart

This is the same idea as the device chart, but for `primary_region`.

Line 685 creates the percentage table.

Line 687 makes the stacked bar chart.

Line 693 saves the chart.

### Lines 695-724: Heatmap

Lines 696-705 select metrics for the heatmap.

Lines 706-713 rename the columns to shorter display names.

Line 716 standardizes the values:

```python
(heatmap_data - heatmap_data.mean()) / heatmap_data.std(ddof=0).replace(0, 1)
```

This turns each metric into a standardized score, so different metrics can be compared in one heatmap.

Line 717 uses cluster labels as row names.

Line 719 creates the figure.

Line 720 creates the heatmap.

Important options:

| Option | Meaning |
| --- | --- |
| `annot=True` | Write numbers inside cells. |
| `fmt=".2f"` | Show 2 decimal places. |
| `cmap="RdYlGn"` | Use red-yellow-green colors. |
| `center=0` | Make 0 the middle color. |

Lines 721-724 add labels and save.

Line 726 returns all chart paths.

## Lines 729-1133: PDF Report

### Lines 733-788: `make_pdf_styles()`

This function creates styles for text in the PDF.

Line 734 gets default ReportLab styles.

Line 736 starts a dictionary named `styles`.

Each style is a `ParagraphStyle`.

Important style settings:

| Setting | Meaning |
| --- | --- |
| `parent` | Start from an existing style. |
| `fontSize` | Text size. |
| `leading` | Line spacing. |
| `alignment` | Text alignment. |
| `textColor` | Text color. |
| `spaceAfter` | Space after the paragraph. |
| `spaceBefore` | Space before the paragraph. |

The styles are:

| Lines | Style | Used For |
| --- | --- | --- |
| 737-745 | `Title` | Main title page heading. |
| 746-753 | `Subtitle` | Subtitle and date. |
| 754-762 | `Heading` | Main report section titles. |
| 763-771 | `Subheading` | Smaller headings. |
| 772-778 | `Body` | Normal report paragraphs. |
| 779-785 | `Small` | Table cells and captions. |

Line 788 returns the styles dictionary.

### Lines 791-827: `make_table()`

This function creates a ReportLab table.

Line 792 starts an empty list for table rows.

Line 794 loops through each row.

Line 795 starts a list for cells in that row.

Line 796 loops through each cell.

Lines 797-803 create a special white, bold style for the header row.

Lines 804-805 use the normal small style for other rows.

Line 807 turns each cell into a `Paragraph`. ReportLab tables work better when text is stored as paragraphs.

Line 809 adds the row to the table.

Line 811 creates the actual `Table`.

Line 812 starts applying styles.

Lines 815-822 style the table:

| Line | Style |
| --- | --- |
| 815 | Dark blue header background. |
| 816 | Thin grid lines. |
| 817 | Align text at top of cells. |
| 818 | Alternating row backgrounds. |
| 819-822 | Cell padding. |

Line 827 returns the table.

### Lines 830-832: `add_bullet_list()`

This function adds bullet-style lines to the PDF story.

ReportLab uses a list called `story`. Each item in the list becomes part of the PDF.

Line 831 loops through each item.

Line 832 adds a paragraph that starts with `-`.

### Lines 835-846: `add_chart_to_pdf()`

This function inserts a chart image into the PDF.

Line 837 opens the image file with Pillow.

Line 838 gets the image width and height in pixels.

Lines 840-841 set the maximum size allowed in the PDF.

Line 842 calculates a scale value so the image fits inside that space.

Line 844 adds the image to the PDF story.

Line 845 adds a caption.

Line 846 adds small spacing after the chart.

### Lines 849-868: `dataset_overview_rows()`

This function prepares rows for the dataset overview table.

Lines 850-853 check whether the timestamp column exists and has valid dates. If it does, the program creates a date range.

Lines 854-855 use a fallback message if timestamps are not usable.

Lines 857-866 create the table rows:

- transaction rows
- unique users
- number of columns
- date range
- overall conversion rate
- overall drop-off rate
- average product price

Line 868 returns the rows.

### Lines 871-897: `cluster_metric_rows()`

This function prepares rows for the comparative analysis table.

Lines 872-882 create the header row.

Lines 884-895 loop through each cluster and add formatted metrics.

Line 897 returns the table rows.

### Lines 900-1133: `generate_pdf_report()`

This is the largest function. It builds the full PDF.

Line 900 defines the function.

Line 901 prints the PDF section heading.

Line 903 sets the PDF filename.

Line 904 gets the PDF styles.

Lines 906-913 create the `SimpleDocTemplate`.

Important settings:

| Setting | Meaning |
| --- | --- |
| `str(pdf_path)` | Where to save the PDF. |
| `pagesize=letter` | Use letter-size paper. |
| `rightMargin`, `leftMargin`, etc. | Set page margins. |

Line 915 creates the `story` list.

Line 916 creates written insights.

#### Lines 918-930: Title Page

These lines add:

- vertical space
- project title
- subtitle
- generated date
- short description
- page break

`Paragraph()` adds text.

`Spacer()` adds blank space.

`PageBreak()` moves to the next page.

#### Lines 932-943: Executive Summary

These lines add the executive summary heading, a short explanation, a "Main findings" subheading, and the insight bullet list.

#### Lines 945-970: Dataset Overview

These lines add:

- section heading
- paragraph explaining the dataset
- overview table
- sample data table
- page break

Line 957 selects sample columns.

Line 958 takes the first 5 rows.

Line 959 formats price values as money.

Line 960 builds rows for the sample table.

#### Lines 972-1012: Methodology

These lines explain:

- what K-Means does
- why StandardScaler is used
- which features are used
- which k values were tested
- why k=3 is used

Lines 991-1002 create the feature table.

Line 1007 shows the tested k values from the inertia dictionary.

#### Lines 1014-1038: Cluster Profiles

This section loops through each cluster.

For every cluster, it adds:

- cluster heading
- profile table
- recommendations
- spacing

Lines 1019-1032 build the profile rows.

Line 1034 turns those rows into a PDF table.

Line 1036 adds the recommendation bullets.

#### Lines 1040-1061: Visualizations

Lines 1043-1053 list chart keys and captions.

Lines 1055-1059 loop through the charts and add each one to the PDF.

The page breaks after selected charts keep the report readable.

#### Lines 1063-1078: Comparative Analysis

This section adds a paragraph and a table comparing clusters side by side.

The table comes from `cluster_metric_rows(summary)`.

#### Lines 1080-1105: Business Insights and Recommendations

This section explains how the clusters can be used for marketing.

Lines 1090-1092 add recommendations for each cluster.

Lines 1094-1104 add general recommendations.

#### Lines 1107-1128: Technical Details

This section lists:

- algorithm
- number of clusters
- initialization
- random state
- n_init
- scaling method
- silhouette score
- Davies-Bouldin score
- libraries used

Lines 1122-1128 explain what the two scores mean.

#### Lines 1130-1133: Build and Return

Line 1130 builds and saves the PDF.

Line 1131 prints confirmation.

Line 1133 returns the PDF path.

## Lines 1136-1180: Saving Output Files

### Lines 1140-1145

`save_output_files()` starts by saving the user-level dataset with cluster labels:

```python
user_data.to_csv(user_segments_path, index=False)
```

`index=False` means pandas should not write the row number as an extra CSV column.

### Lines 1147-1152

These lines create a copy of the summary table and format columns for the text file.

The original summary stays numeric, but the text version looks nicer.

### Lines 1154-1162

These lines start a list of text lines for `cluster_summary.txt`.

The list includes:

- title
- date
- cluster statistics
- "Top Findings" heading

### Lines 1164-1168

This loop adds each insight to the text file.

Line 1167 writes the text file.

`"\n".join(lines)` combines all lines into one string with line breaks.

`encoding="utf-8"` supports normal text safely.

### Lines 1170-1178

These lines try to copy `main.py` into the output folder.

`try` and `except` are used because copying can fail if there is a permission problem.

Line 1172 gets the current script path.

Line 1173 creates the destination path.

Line 1174 checks that the source and destination are not the same file.

Line 1175 copies the script.

Line 1178 prints a warning if copying fails.

### Line 1180

The function returns the paths of the saved CSV and text summary.

## Lines 1183-1234: Final Console Summary

### Lines 1183-1214

This function prints a final cluster table.

It selects important columns, formats percentages and money, then prints the table.

### Lines 1216-1218

These lines print the top insights. `wrap_text()` keeps long lines readable.

### Lines 1220-1230

These lines check every expected output file.

The file list includes:

- PDF report
- all chart files
- user segment CSV
- text summary
- copied `main.py`

For each file, the program prints whether it was created or missing.

### Lines 1232-1234

These lines print the final success message and output folder path.

## Lines 1237-1293: Main Program and Error Handling

### Lines 1241-1285: `main()`

`main()` is the function that runs the whole project in order.

The order is:

| Lines | Action |
| --- | --- |
| 1242 | Create output folder. |
| 1243 | Find the CSV file. |
| 1245 | Load and explore data. |
| 1246 | Create user-level data. |
| 1248 | Scale features. |
| 1249 | Create elbow curve. |
| 1251 | Run K-Means. |
| 1253 | Make cluster summary. |
| 1254 | Add cluster names. |
| 1255 | Print cluster summary. |
| 1257-1258 | Calculate clustering scores. |
| 1259-1260 | Print clustering scores. |
| 1262 | Create charts. |
| 1263 | Create written insights. |
| 1265-1274 | Generate PDF report. |
| 1276 | Save CSV and text outputs. |
| 1278-1285 | Print final summary. |

This function is like the project checklist.

### Lines 1288-1293: Script Entry Point

```python
if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
```

Line 1288 checks whether this file is being run directly.

If yes, line 1290 runs `main()`.

The `try` block catches errors.

If any error happens, line 1292 prints the error message.

`file=sys.stderr` sends the message to the error output stream.

Line 1293 exits with status code 1, which means the program failed.

## Full Data Flow

The full data flow is:

```text
CSV file
  -> pandas DataFrame
  -> validated and cleaned data
  -> grouped user-level data
  -> scaled numeric features
  -> K-Means clustering
  -> user data with cluster labels
  -> summary tables
  -> charts
  -> PDF report, CSV, text summary
```

## Explanation of the Most Important pandas Operations

### `pd.read_csv()`

Reads a CSV file into a DataFrame.

### `data.columns`

Gives all column names.

### `pd.to_numeric()`

Converts a column to numbers.

### `pd.to_datetime()`

Converts a column to date/time values.

### `data.groupby()`

Groups rows so calculations can be done per user or per cluster.

### `.agg()`

Runs multiple summary calculations at once.

### `.reset_index()`

Turns group labels back into normal columns.

### `pd.crosstab()`

Counts combinations of values, such as user actions per user.

### `.merge()`

Joins one table with another table.

### `.fillna()`

Replaces missing values.

### `.astype(int)`

Changes values to integers.

### `.map()`

Applies a function to each value in a column.

### `.copy()`

Creates a separate copy of a DataFrame so changes do not accidentally affect the original.

## Explanation of the Most Important matplotlib and seaborn Operations

### `plt.figure()`

Starts a new chart.

### `plt.plot()`

Creates a line chart.

### `plt.bar()`

Creates a bar chart.

### `plt.pie()`

Creates a pie chart.

### `plt.scatter()`

Creates a scatter plot.

### `sns.boxplot()`

Creates a boxplot showing distribution.

### `sns.heatmap()`

Creates a colored table where colors represent values.

### `plt.savefig()`

Saves the current chart to a file.

### `plt.close()`

Closes the chart after saving it.

## Explanation of the Most Important ReportLab Ideas

ReportLab builds a PDF from a list called `story`.

Each item in `story` is a PDF element, such as:

- paragraph
- table
- image
- spacer
- page break

At the end, this line builds the PDF:

```python
document.build(story)
```

The program uses helper functions so the PDF code is easier to follow.

## Output Files Explained

| File | Created By | Purpose |
| --- | --- | --- |
| `analysis_report.pdf` | `generate_pdf_report()` | Main report. |
| `user_segments.csv` | `save_output_files()` | User-level data with clusters. |
| `cluster_summary.txt` | `save_output_files()` | Text summary of clusters and findings. |
| `main.py` | `save_output_files()` | Copy of the script used to create outputs. |
| `elbow_curve.png` | `make_elbow_curve()` | Elbow method chart. |
| `cluster_sizes.png` | `create_charts()` | Pie chart of users per cluster. |
| `conversion_by_cluster.png` | `create_charts()` | Bar chart of conversion rate. |
| `interactions_by_cluster.png` | `create_charts()` | Boxplot of interactions. |
| `price_by_cluster.png` | `create_charts()` | Bar chart of average price. |
| `scatter_2d.png` | `create_charts()` | Scatter plot of interactions vs conversion. |
| `device_distribution.png` | `create_charts()` | Stacked bar chart of devices. |
| `region_distribution.png` | `create_charts()` | Stacked bar chart of regions. |
| `heatmap_metrics.png` | `create_charts()` | Heatmap of standardized metrics. |

## How to Explain This Project in Class

A simple explanation:

```text
I used an e-commerce event dataset to group users into customer segments.
First, I loaded and checked the CSV file. Then I grouped the data by user_id
because clustering should compare users, not individual event rows. I created
seven numeric behavior features, scaled them with StandardScaler, and used
K-Means with three clusters. After that, I summarized each cluster, gave it a
business-friendly name, created charts, and generated a PDF report.
```

## Things to Remember

- The program uses real data from the CSV file.
- The cluster values are not hard-coded.
- The charts are created from the calculated results.
- The PDF report is generated from the same results.
- The output folder can be changed with `OUTPUT_DIR`, but by default it is `output/`.
- If the PDF is open in another program, Windows may block the script from overwriting it.

