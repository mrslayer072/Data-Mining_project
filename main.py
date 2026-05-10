import os
import shutil
import sys
from datetime import date
from pathlib import Path

import matplotlib

# Agg lets matplotlib save chart files without opening a chart window.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Basic project settings
# ---------------------------------------------------------------------------

PROJECT_TITLE = "K-Means Cluster Export Report"
PROJECT_SUBTITLE = "E-Commerce Dataset Outputs"

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJECT_DIR / "output")).resolve()

DATASET_CANDIDATES = [
    "e-commerce_website_data_sheet.csv",
    "e-commerce website data sheet.csv",
]

REQUIRED_COLUMNS = [
    "session_id",
    "user_id",
    "user_action",
    "product_id",
    "category",
    "brand",
    "price",
    "channel",
    "device_type",
    "region",
    "traffic_source",
    "time_spent_sec",
    "session_length",
    "interaction_count",
    "is_conversion",
    "drop_off_flag",
]

# These are the seven numeric columns used by K-Means.
CLUSTER_FEATURES = [
    "total_interactions",
    "total_time_spent",
    "conversion_rate",
    "avg_price",
    "avg_session_length",
    "num_sessions",
    "count_add_to_cart",
]

CHART_FILES = {
    "elbow": "elbow_curve.png",
    "cluster_sizes": "cluster_sizes.png",
    "conversion": "conversion_by_cluster.png",
    "interactions": "interactions_by_cluster.png",
    "price": "price_by_cluster.png",
    "scatter": "scatter_2d.png",
    "device": "device_distribution.png",
    "region": "region_distribution.png",
    "heatmap": "heatmap_metrics.png",
}

CLUSTER_COLORS = ["#4E79A7", "#F28E2B", "#59A14F"]


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------

def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def format_percent(value, digits=1):
    return f"{value * 100:.{digits}f}%"


def format_money(value):
    return f"${value:,.2f}"


def most_common_value(series):
    # mode() gives the most common value. If there is a tie, we use the first one.
    clean_series = series.dropna()
    if clean_series.empty:
        return "Unknown"

    modes = clean_series.mode()
    if modes.empty:
        return str(clean_series.iloc[0])

    return str(modes.iloc[0])


def find_dataset_file():
    # First try the exact filenames required for the assignment.
    for filename in DATASET_CANDIDATES:
        csv_path = PROJECT_DIR / filename
        if csv_path.exists():
            return csv_path

    # If the exact name is not found, try a simple fallback search.
    matches = sorted(PROJECT_DIR.glob("*commerce*data*sheet*.csv"))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        "Could not find the CSV file. Expected one of: "
        + ", ".join(DATASET_CANDIDATES)
    )


def make_output_folder():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


# ---------------------------------------------------------------------------
# Step 1: load the dataset and print simple exploration output
# ---------------------------------------------------------------------------

def load_and_explore(csv_path):
    print_section("STEP 1: LOAD AND EXPLORE THE DATASET")

    data = pd.read_csv(csv_path)

    missing_columns = []
    for column in REQUIRED_COLUMNS:
        if column not in data.columns:
            missing_columns.append(column)

    if missing_columns:
        raise ValueError(f"The dataset is missing required columns: {missing_columns}")

    # The timestamp column is useful for the report, but the project can still run
    # if dates have parsing problems.
    if "timestamp_utc" in data.columns:
        data["timestamp_utc"] = pd.to_datetime(data["timestamp_utc"], errors="coerce", utc=True)

    numeric_columns = [
        "price",
        "time_spent_sec",
        "session_length",
        "interaction_count",
        "is_conversion",
        "drop_off_flag",
    ]

    # Convert numeric columns safely. Bad values become NaN, then we replace them
    # with zero so the model does not crash.
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[numeric_columns].isna().any().any():
        print("Warning: some numeric values could not be converted, so they were filled with 0.")
        data[numeric_columns] = data[numeric_columns].fillna(0)

    print(f"Loaded file: {csv_path.name}")
    print(f"Dataset shape: {data.shape[0]:,} rows x {data.shape[1]:,} columns")

    print("\nColumn names:")
    print(", ".join(data.columns))

    print("\nData types:")
    print(data.dtypes.to_string())

    print("\nSummary statistics:")
    print(data.describe(include="all").transpose().head(25).to_string())

    print("\nMissing values:")
    print(data.isna().sum().to_string())

    conversion_rate = data["is_conversion"].mean()
    drop_off_rate = data["drop_off_flag"].mean()
    print(f"\nBasic conversion rate: {format_percent(conversion_rate)}")
    print(f"Basic drop-off rate: {format_percent(drop_off_rate)}")

    return data


# ---------------------------------------------------------------------------
# Step 2: turn transaction rows into one row per user
# ---------------------------------------------------------------------------

def aggregate_users(data):
    print_section("STEP 2: CREATE USER-LEVEL DATA")

    # K-Means should cluster users, not individual transaction rows.
    # This groupby creates one row for each user_id.
    user_data = (
        data.groupby("user_id")
        .agg(
            total_conversions=("is_conversion", "sum"),
            avg_price=("price", "mean"),
            total_interactions=("session_id", "size"),
            total_time_spent=("time_spent_sec", "sum"),
            num_sessions=("session_id", "nunique"),
            primary_category=("category", most_common_value),
            primary_device=("device_type", most_common_value),
            primary_region=("region", most_common_value),
            primary_traffic_source=("traffic_source", most_common_value),
            primary_channel=("channel", most_common_value),
        )
        .reset_index()
    )

    # Average session length is calculated per session first, then averaged per user.
    session_lengths = data.groupby(["user_id", "session_id"])["session_length"].max()
    average_session_lengths = session_lengths.groupby("user_id").mean()
    average_session_lengths = average_session_lengths.rename("avg_session_length")

    user_data = user_data.merge(average_session_lengths, left_on="user_id", right_index=True, how="left")
    user_data["avg_session_length"] = user_data["avg_session_length"].fillna(0)

    # Count the main user actions. If an action is missing from the dataset, its
    # count should simply be zero.
    action_counts = pd.crosstab(data["user_id"], data["user_action"])

    action_columns = {
        "view": "count_views",
        "click": "count_clicks",
        "add_to_cart": "count_add_to_cart",
        "purchase": "count_purchases",
    }

    for action_name, new_column in action_columns.items():
        if action_name in action_counts.columns:
            counts = action_counts[[action_name]].rename(columns={action_name: new_column})
            user_data = user_data.merge(counts, left_on="user_id", right_index=True, how="left")
        else:
            user_data[new_column] = 0

        user_data[new_column] = user_data[new_column].fillna(0).astype(int)

    # Conversion rate is conversions divided by number of sessions.
    user_data["conversion_rate"] = np.where(
        user_data["num_sessions"] > 0,
        user_data["total_conversions"] / user_data["num_sessions"],
        0,
    )
    user_data["conversion_rate"] = user_data["conversion_rate"].clip(0, 1)

    user_data["avg_time_per_session"] = np.where(
        user_data["num_sessions"] > 0,
        user_data["total_time_spent"] / user_data["num_sessions"],
        0,
    )

    # Make sure every clustering feature is numeric.
    for feature in CLUSTER_FEATURES:
        user_data[feature] = pd.to_numeric(user_data[feature], errors="coerce").fillna(0)

    print(f"Created {len(user_data):,} user records from {len(data):,} transaction rows.")
    print("\nClustering features:")
    print(", ".join(CLUSTER_FEATURES))

    print("\nFirst 5 user records:")
    print(user_data.head().to_string(index=False))

    return user_data


# ---------------------------------------------------------------------------
# Step 3: scale the features before K-Means
# ---------------------------------------------------------------------------

def scale_features(user_data):
    # Scaling is important because K-Means uses distance.
    # Without scaling, large columns like total_time_spent would overpower
    # smaller columns like conversion_rate.
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])

    print("\nScaled the clustering features with StandardScaler.")
    return scaled_features, scaler


# ---------------------------------------------------------------------------
# Step 4: elbow curve and K-Means clustering
# ---------------------------------------------------------------------------

def make_elbow_curve(scaled_features, output_folder):
    print_section("STEP 3: MAKE THE ELBOW CURVE")

    max_k = min(6, len(scaled_features) - 1)
    if max_k < 3:
        raise ValueError("At least 4 users are needed to test k values for the elbow curve.")

    k_values = list(range(2, max_k + 1))
    inertias = {}

    for k in k_values:
        model = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        model.fit(scaled_features)
        inertias[k] = model.inertia_
        print(f"k={k}: inertia={model.inertia_:,.2f}")

    chart_path = output_folder / CHART_FILES["elbow"]

    plt.figure(figsize=(8, 5))
    plt.plot(list(inertias.keys()), list(inertias.values()), marker="o")
    plt.title("Elbow Curve for K-Means")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.xticks(k_values)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("The final project uses k=3.")
    print(f"Saved elbow curve: {chart_path}")

    return inertias


def run_kmeans(user_data, scaled_features, scaler):
    print_section("STEP 4: RUN K-MEANS CLUSTERING")

    if len(user_data) < 3:
        raise ValueError("At least 3 users are required because this project uses k=3.")

    # K-Means groups similar users together. The algorithm uses the scaled
    # features, then we attach the final cluster number back to each user.
    kmeans = KMeans(n_clusters=3, init="k-means++", random_state=42, n_init=10)

    user_data = user_data.copy()
    user_data["cluster"] = kmeans.fit_predict(scaled_features)

    cluster_centers = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=CLUSTER_FEATURES,
    )
    cluster_centers["cluster"] = cluster_centers.index

    print("Cluster sizes:")
    print(user_data["cluster"].value_counts().sort_index().to_string())

    print("\nAverage feature values by cluster:")
    print(user_data.groupby("cluster")[CLUSTER_FEATURES].mean().round(3).to_string())

    return user_data, cluster_centers


# ---------------------------------------------------------------------------
# Step 5: summarize and label the clusters
# ---------------------------------------------------------------------------

def make_cluster_summary(user_data):
    summary = (
        user_data.groupby("cluster")
        .agg(
            size=("user_id", "count"),
            avg_conversion_rate=("conversion_rate", "mean"),
            avg_interactions=("total_interactions", "mean"),
            avg_time_per_session=("avg_time_per_session", "mean"),
            avg_price=("avg_price", "mean"),
            avg_sessions=("num_sessions", "mean"),
            common_device=("primary_device", most_common_value),
            common_region=("primary_region", most_common_value),
            common_traffic_source=("primary_traffic_source", most_common_value),
            common_category=("primary_category", most_common_value),
            add_to_cart_user_rate=("count_add_to_cart", lambda column: (column > 0).mean()),
        )
        .reset_index()
        .sort_values("cluster")
    )

    summary["pct_of_users"] = summary["size"] / summary["size"].sum()
    return summary


def make_cluster_labels(summary):
    return {int(row["cluster"]): f"Cluster {int(row['cluster'])}" for _, row in summary.iterrows()}


def add_cluster_labels(user_data, summary):
    cluster_labels = make_cluster_labels(summary)

    user_data = user_data.copy()
    summary = summary.copy()

    user_data["cluster_label"] = user_data["cluster"].map(cluster_labels)
    summary["cluster_label"] = summary["cluster"].map(cluster_labels)

    return user_data, summary


def cluster_summary_columns():
    return [
        "cluster",
        "cluster_label",
        "size",
        "pct_of_users",
        "avg_conversion_rate",
        "avg_interactions",
        "avg_time_per_session",
        "avg_price",
        "avg_sessions",
        "add_to_cart_user_rate",
    ]


def print_cluster_summary(summary):
    print_section("STEP 5: SUMMARIZE THE CLUSTERS")

    display = summary[cluster_summary_columns()].copy()

    display["pct_of_users"] = display["pct_of_users"].map(format_percent)
    display["avg_conversion_rate"] = display["avg_conversion_rate"].map(format_percent)
    display["avg_interactions"] = display["avg_interactions"].map(lambda value: f"{value:.2f}")
    display["avg_time_per_session"] = display["avg_time_per_session"].map(lambda value: f"{value:.2f}")
    display["avg_price"] = display["avg_price"].map(format_money)
    display["avg_sessions"] = display["avg_sessions"].map(lambda value: f"{value:.2f}")
    display["add_to_cart_user_rate"] = display["add_to_cart_user_rate"].map(format_percent)

    print("Cluster summary:")
    print(display.to_string(index=False))


# ---------------------------------------------------------------------------
# Step 6: make the required charts
# ---------------------------------------------------------------------------

def save_chart(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved chart: {path}")


def make_chart_paths(output_folder):
    chart_paths = {}
    for key, filename in CHART_FILES.items():
        chart_paths[key] = output_folder / filename
    return chart_paths


def create_charts(user_data, summary, cluster_centers, output_folder):
    print_section("STEP 6: CREATE CHARTS")

    sns.set_theme(style="whitegrid")

    chart_paths = make_chart_paths(output_folder)
    if not chart_paths["elbow"].exists():
        raise FileNotFoundError("The elbow curve was not created before the chart step.")

    cluster_order = summary["cluster"].astype(int).tolist()
    cluster_labels = summary["cluster_label"].tolist()
    color_map = {}
    for index, label in enumerate(cluster_labels):
        color_map[label] = CLUSTER_COLORS[index % len(CLUSTER_COLORS)]

    # Chart 1 was already created in make_elbow_curve().
    print(f"Elbow curve already saved: {chart_paths['elbow']}")

    # Chart 2: cluster sizes
    plt.figure(figsize=(7, 6))
    labels = []
    for _, row in summary.iterrows():
        labels.append(row["cluster_label"])

    plt.pie(
        summary["size"],
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=CLUSTER_COLORS[: len(summary)],
    )
    plt.title("User Distribution by Cluster")
    save_chart(chart_paths["cluster_sizes"])

    # Chart 3: average conversion rate by cluster
    plt.figure(figsize=(8, 5))
    conversion_values = summary["avg_conversion_rate"] * 100
    plt.bar(cluster_labels, conversion_values, color=[color_map[label] for label in cluster_labels])
    plt.axhline(conversion_values.mean(), color="gray", linestyle="--", label="Average")
    plt.title("Average Conversion Rate by Cluster")
    plt.ylabel("Conversion rate (%)")
    plt.xticks(rotation=20, ha="right")
    plt.legend()
    save_chart(chart_paths["conversion"])

    # Chart 4: interaction count distribution
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=user_data,
        x="cluster_label",
        y="total_interactions",
        hue="cluster_label",
        palette=color_map,
        legend=False,
    )
    plt.title("Interactions by Cluster")
    plt.xlabel("")
    plt.ylabel("Total interactions per user")
    plt.xticks(rotation=20, ha="right")
    save_chart(chart_paths["interactions"])

    # Chart 5: average product price
    plt.figure(figsize=(8, 5))
    plt.bar(cluster_labels, summary["avg_price"], color=[color_map[label] for label in cluster_labels])
    plt.title("Average Product Price by Cluster")
    plt.ylabel("Average price ($)")
    plt.xticks(rotation=20, ha="right")
    save_chart(chart_paths["price"])

    # Chart 6: a simple 2D scatter plot
    plt.figure(figsize=(8, 5))
    for cluster in cluster_order:
        cluster_rows = user_data[user_data["cluster"] == cluster]
        cluster_label = summary.loc[summary["cluster"] == cluster, "cluster_label"].iloc[0]
        color = color_map[cluster_label]
        plt.scatter(
            cluster_rows["total_interactions"],
            cluster_rows["conversion_rate"] * 100,
            label=cluster_label,
            alpha=0.65,
            color=color,
        )

    plt.scatter(
        cluster_centers["total_interactions"],
        cluster_centers["conversion_rate"] * 100,
        marker="X",
        s=180,
        color="black",
        label="Centers",
    )
    plt.title("Interactions vs Conversion Rate")
    plt.xlabel("Total interactions")
    plt.ylabel("Conversion rate (%)")
    plt.legend(fontsize=8)
    save_chart(chart_paths["scatter"])

    # Chart 7: device distribution
    device_table = pd.crosstab(user_data["cluster_label"], user_data["primary_device"], normalize="index") * 100
    device_table = device_table.reindex(cluster_labels)
    device_table.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="Set2")
    plt.title("Device Distribution by Cluster")
    plt.xlabel("")
    plt.ylabel("Users (%)")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Device", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_chart(chart_paths["device"])

    # Chart 8: region distribution
    region_table = pd.crosstab(user_data["cluster_label"], user_data["primary_region"], normalize="index") * 100
    region_table = region_table.reindex(cluster_labels)
    region_table.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="tab20")
    plt.title("Region Distribution by Cluster")
    plt.xlabel("")
    plt.ylabel("Users (%)")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_chart(chart_paths["region"])

    # Chart 9: heatmap of important metrics
    heatmap_data = summary[
        [
            "avg_conversion_rate",
            "avg_interactions",
            "avg_time_per_session",
            "avg_price",
            "avg_sessions",
            "add_to_cart_user_rate",
        ]
    ].copy()
    heatmap_data.columns = [
        "Conversion",
        "Interactions",
        "Time/Session",
        "Price",
        "Sessions",
        "Cart Users",
    ]

    # Standardize these summary metrics so they can be compared in one heatmap.
    heatmap_data = (heatmap_data - heatmap_data.mean()) / heatmap_data.std(ddof=0).replace(0, 1)
    heatmap_data.index = cluster_labels

    plt.figure(figsize=(9, 5))
    sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="RdYlGn", center=0)
    plt.title("Standardized Cluster Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Cluster")
    save_chart(chart_paths["heatmap"])

    return chart_paths


# ---------------------------------------------------------------------------
# Step 7: create the PDF report
# ---------------------------------------------------------------------------

def make_pdf_styles():
    base_styles = getSampleStyleSheet()

    styles = {
        "Title": ParagraphStyle(
            "StudentTitle",
            parent=base_styles["Title"],
            fontSize=24,
            leading=30,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1F4E79"),
            spaceAfter=18,
        ),
        "Subtitle": ParagraphStyle(
            "StudentSubtitle",
            parent=base_styles["Normal"],
            fontSize=13,
            leading=18,
            alignment=TA_CENTER,
            spaceAfter=14,
        ),
        "Heading": ParagraphStyle(
            "StudentHeading",
            parent=base_styles["Heading1"],
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=6,
            spaceAfter=10,
        ),
        "Subheading": ParagraphStyle(
            "StudentSubheading",
            parent=base_styles["Heading2"],
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#2F6F4E"),
            spaceBefore=8,
            spaceAfter=5,
        ),
        "Body": ParagraphStyle(
            "StudentBody",
            parent=base_styles["BodyText"],
            fontSize=9.5,
            leading=13,
            spaceAfter=7,
        ),
        "Small": ParagraphStyle(
            "StudentSmall",
            parent=base_styles["BodyText"],
            fontSize=8,
            leading=10,
            spaceAfter=3,
        ),
    }

    return styles


def make_table(rows, column_widths, styles):
    table_rows = []

    for row_number, row in enumerate(rows):
        row_cells = []
        for cell in row:
            if row_number == 0:
                cell_style = ParagraphStyle(
                    "HeaderCell",
                    parent=styles["Small"],
                    textColor=colors.white,
                    fontName="Helvetica-Bold",
                )
            else:
                cell_style = styles["Small"]

            row_cells.append(Paragraph(str(cell), cell_style))

        table_rows.append(row_cells)

    table = Table(table_rows, colWidths=column_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.gray),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )

    return table


def add_chart_to_pdf(story, chart_path, caption, styles):
    # Read the image size so it fits nicely on the PDF page.
    with PILImage.open(chart_path) as chart_image:
        image_width, image_height = chart_image.size

    max_width = 6.7 * inch
    max_height = 4.3 * inch
    scale = min(max_width / image_width, max_height / image_height)

    story.append(Image(str(chart_path), width=image_width * scale, height=image_height * scale))
    story.append(Paragraph(caption, styles["Small"]))
    story.append(Spacer(1, 0.1 * inch))


def dataset_overview_rows(data, user_data):
    if "timestamp_utc" in data.columns and data["timestamp_utc"].notna().any():
        first_date = data["timestamp_utc"].min().strftime("%Y-%m-%d")
        last_date = data["timestamp_utc"].max().strftime("%Y-%m-%d")
        date_range = f"{first_date} to {last_date}"
    else:
        date_range = "No usable timestamp column"

    rows = [
        ["Metric", "Value"],
        ["Transaction rows", f"{len(data):,}"],
        ["Unique users", f"{user_data['user_id'].nunique():,}"],
        ["Columns", f"{data.shape[1]:,}"],
        ["Date range", date_range],
        ["Overall conversion rate", format_percent(data["is_conversion"].mean())],
        ["Overall drop-off rate", format_percent(data["drop_off_flag"].mean())],
        ["Average product price", format_money(data["price"].mean())],
    ]

    return rows


def dataset_column_rows(data):
    rows = [["Column", "Data type", "Missing values"]]

    for column in data.columns:
        rows.append([column, str(data[column].dtype), f"{int(data[column].isna().sum()):,}"])

    return rows


def format_report_value(value):
    if pd.isna(value):
        return ""

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, (np.integer, int)):
        return f"{int(value):,}"

    if isinstance(value, (np.floating, float)):
        return f"{float(value):.3f}".rstrip("0").rstrip(".")

    return str(value)


def rows_from_dataframe(dataframe, columns):
    table = [columns]

    for _, row in dataframe[columns].iterrows():
        table.append([format_report_value(row[column]) for column in columns])

    return table


def final_user_export(user_data):
    export_columns = ["user_id"] + CLUSTER_FEATURES + ["cluster", "cluster_label"]
    return user_data[export_columns].copy()


def formatted_cluster_summary(summary):
    display = summary[cluster_summary_columns()].copy()

    display["pct_of_users"] = display["pct_of_users"].map(format_percent)
    display["avg_conversion_rate"] = display["avg_conversion_rate"].map(format_percent)
    display["avg_interactions"] = display["avg_interactions"].map(lambda value: f"{value:.2f}")
    display["avg_time_per_session"] = display["avg_time_per_session"].map(lambda value: f"{value:.2f}")
    display["avg_price"] = display["avg_price"].map(format_money)
    display["avg_sessions"] = display["avg_sessions"].map(lambda value: f"{value:.2f}")
    display["add_to_cart_user_rate"] = display["add_to_cart_user_rate"].map(format_percent)

    return display


def formatted_cluster_centers(cluster_centers, summary):
    center_export = cluster_centers.sort_values("cluster").copy()
    label_map = summary.set_index("cluster")["cluster_label"].to_dict()
    center_export["cluster_label"] = center_export["cluster"].map(label_map)
    center_export = center_export[["cluster", "cluster_label"] + CLUSTER_FEATURES]

    for feature in CLUSTER_FEATURES:
        center_export[feature] = center_export[feature].map(lambda value: f"{value:.3f}".rstrip("0").rstrip("."))

    return center_export


def cluster_metric_rows(summary):
    rows = [
        [
            "Cluster",
            "Users",
            "Conversion",
            "Interactions",
            "Time/Session",
            "Avg Price",
            "Cart User Rate",
        ]
    ]

    for _, row in summary.iterrows():
        rows.append(
            [
                row["cluster_label"],
                f"{int(row['size']):,} ({format_percent(row['pct_of_users'])})",
                format_percent(row["avg_conversion_rate"]),
                f"{row['avg_interactions']:.2f}",
                f"{row['avg_time_per_session']:.1f}s",
                format_money(row["avg_price"]),
                format_percent(row["add_to_cart_user_rate"]),
            ]
        )

    return rows


def generate_pdf_report(
    data,
    user_data,
    summary,
    cluster_centers,
    chart_paths,
    inertias,
    silhouette,
    davies_bouldin,
    output_folder,
):
    print_section("STEP 7: CREATE THE PDF REPORT")

    pdf_path = output_folder / "analysis_report.pdf"
    styles = make_pdf_styles()

    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )

    story = []

    # Title page
    story.append(Spacer(1, 2.0 * inch))
    story.append(Paragraph(PROJECT_TITLE, styles["Title"]))
    story.append(Paragraph(PROJECT_SUBTITLE, styles["Subtitle"]))
    story.append(Paragraph(f"Generated on {date.today().isoformat()}", styles["Subtitle"]))
    story.append(PageBreak())

    # Dataset overview
    story.append(Paragraph("1. Dataset Overview", styles["Heading"]))
    story.append(make_table(dataset_overview_rows(data, user_data), [2.4 * inch, 4.1 * inch], styles))
    story.append(Spacer(1, 0.15 * inch))

    sample_columns = ["session_id", "user_id", "user_action", "category", "price", "device_type", "region"]
    sample_data = data[sample_columns].head(5).copy()
    sample_rows = rows_from_dataframe(sample_data, sample_columns)

    story.append(Paragraph("Input Data Sample", styles["Subheading"]))
    story.append(
        make_table(
            sample_rows,
            [0.85 * inch, 0.75 * inch, 0.85 * inch, 1.0 * inch, 0.65 * inch, 0.85 * inch, 0.55 * inch],
            styles,
        )
    )
    story.append(PageBreak())

    story.append(Paragraph("Column Metadata", styles["Heading"]))
    story.append(make_table(dataset_column_rows(data), [2.7 * inch, 1.9 * inch, 1.4 * inch], styles))
    story.append(PageBreak())

    # Final processed dataset
    story.append(Paragraph("2. Final Processed Dataset", styles["Heading"]))
    final_export = final_user_export(user_data)
    final_preview_columns = [
        "user_id",
        "total_interactions",
        "total_time_spent",
        "conversion_rate",
        "avg_price",
        "avg_session_length",
        "num_sessions",
        "count_add_to_cart",
        "cluster_label",
    ]
    story.append(Paragraph("Final Dataset Sample", styles["Subheading"]))
    story.append(
        make_table(
            rows_from_dataframe(final_export.head(5), final_preview_columns),
            [0.75 * inch, 0.75 * inch, 0.75 * inch, 0.7 * inch, 0.7 * inch, 0.75 * inch, 0.65 * inch, 0.75 * inch, 0.8 * inch],
            styles,
        )
    )
    story.append(PageBreak())

    # Cluster results
    story.append(Paragraph("3. Cluster Results", styles["Heading"]))
    story.append(Paragraph("Cluster Counts and Numeric Summaries", styles["Subheading"]))
    story.append(
        make_table(
            cluster_metric_rows(summary),
            [1.15 * inch, 1.0 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch, 0.85 * inch, 0.9 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 0.15 * inch))

    center_columns = ["cluster_label"] + CLUSTER_FEATURES
    story.append(Paragraph("Cluster Centers", styles["Subheading"]))
    story.append(
        make_table(
            rows_from_dataframe(formatted_cluster_centers(cluster_centers, summary), center_columns),
            [0.8 * inch, 0.82 * inch, 0.82 * inch, 0.76 * inch, 0.76 * inch, 0.82 * inch, 0.72 * inch, 0.82 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 0.15 * inch))

    technical_rows = [
        ["Item", "Value"],
        ["Algorithm", "K-Means clustering"],
        ["Number of clusters", "3"],
        ["Initialization", "k-means++"],
        ["Random state", "42"],
        ["n_init", "10"],
        ["Scaling method", "StandardScaler"],
        ["Elbow k values", ", ".join(str(k) for k in inertias.keys())],
        ["Silhouette score", f"{silhouette:.4f}"],
        ["Davies-Bouldin score", f"{davies_bouldin:.4f}"],
    ]
    story.append(Paragraph("Algorithm Settings and Scores", styles["Subheading"]))
    story.append(make_table(technical_rows, [2.1 * inch, 4.4 * inch], styles))
    story.append(PageBreak())

    # Visualizations
    story.append(Paragraph("4. Charts", styles["Heading"]))

    chart_captions = [
        ("elbow", "Elbow Curve"),
        ("cluster_sizes", "Cluster Distribution"),
        ("conversion", "Average Conversion Rate by Cluster"),
        ("interactions", "Interactions by Cluster"),
        ("price", "Average Product Price by Cluster"),
        ("scatter", "Interactions vs Conversion Rate"),
        ("device", "Device Distribution by Cluster"),
        ("region", "Region Distribution by Cluster"),
        ("heatmap", "Standardized Cluster Metrics"),
    ]

    for index, chart_info in enumerate(chart_captions):
        chart_key, caption = chart_info
        add_chart_to_pdf(story, chart_paths[chart_key], caption, styles)
        if index in [1, 3, 5, 7]:
            story.append(PageBreak())

    document.build(story)
    print(f"Saved PDF report: {pdf_path}")

    return pdf_path


# ---------------------------------------------------------------------------
# Step 8: save CSV, text summary, and script copy
# ---------------------------------------------------------------------------

def save_output_files(data, user_data, summary, cluster_centers, output_folder):
    print_section("STEP 8: SAVE OUTPUT FILES")

    final_export = final_user_export(user_data)

    user_segments_path = output_folder / "user_segments.csv"
    final_export.to_csv(user_segments_path, index=False)
    print(f"Saved final clustered dataset CSV: {user_segments_path}")

    cluster_summary_csv_path = output_folder / "cluster_summary.csv"
    summary[cluster_summary_columns()].to_csv(cluster_summary_csv_path, index=False)
    print(f"Saved cluster summary CSV: {cluster_summary_csv_path}")

    cluster_centers_path = output_folder / "cluster_centers.csv"
    formatted_cluster_centers(cluster_centers, summary).to_csv(cluster_centers_path, index=False)
    print(f"Saved cluster centers CSV: {cluster_centers_path}")

    summary_path = output_folder / "cluster_summary.txt"
    text_summary = formatted_cluster_summary(summary)
    text_centers = formatted_cluster_centers(cluster_centers, summary)

    overview_rows = dataset_overview_rows(data, user_data)
    column_rows = dataset_column_rows(data)

    lines = [
        PROJECT_TITLE,
        f"Generated: {date.today().isoformat()}",
        "",
        "Dataset Overview",
        pd.DataFrame(overview_rows[1:], columns=overview_rows[0]).to_string(index=False),
        "",
        "Column Metadata",
        pd.DataFrame(column_rows[1:], columns=column_rows[0]).to_string(index=False),
        "",
        "Input Data Sample",
        data.head(5).to_string(index=False),
        "",
        "Final Processed Dataset Sample",
        final_export.head(5).to_string(index=False),
        "",
        "Cluster Counts and Numeric Summaries",
        text_summary.to_string(index=False),
        "",
        "Cluster Centers",
        text_centers.to_string(index=False),
    ]

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved text summary: {summary_path}")

    # Saving a copy of the script makes the output folder easier to submit.
    try:
        script_path = Path(__file__).resolve()
        script_copy_path = output_folder / "main.py"
        if script_path != script_copy_path.resolve():
            shutil.copy2(script_path, script_copy_path)
            print(f"Saved script copy: {script_copy_path}")
    except Exception as error:
        print(f"Warning: could not copy main.py into the output folder: {error}")

    return user_segments_path, cluster_summary_csv_path, cluster_centers_path, summary_path


def print_final_summary(summary, output_folder, pdf_path, chart_paths, extra_paths):
    print_section("STEP 9: FINAL CONSOLE SUMMARY")

    print("Final cluster table:")
    final_table = formatted_cluster_summary(summary)
    print(final_table.to_string(index=False))

    print("\nFiles created:")
    all_files = [pdf_path]
    all_files.extend(chart_paths.values())
    all_files.extend(extra_paths)
    all_files.append(output_folder / "main.py")

    for file_path in all_files:
        if file_path.exists():
            print(f"- created: {file_path}")
        else:
            print(f"- missing: {file_path}")

    print("\nSUCCESS: K-Means clustering export complete.")
    print(f"Main PDF report: {pdf_path}")
    print(f"All outputs saved in: {output_folder}")


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def main():
    output_folder = make_output_folder()
    csv_path = find_dataset_file()

    data = load_and_explore(csv_path)
    user_data = aggregate_users(data)

    scaled_features, scaler = scale_features(user_data)
    inertias = make_elbow_curve(scaled_features, output_folder)

    user_data, cluster_centers = run_kmeans(user_data, scaled_features, scaler)

    summary = make_cluster_summary(user_data)
    user_data, summary = add_cluster_labels(user_data, summary)
    print_cluster_summary(summary)

    silhouette = silhouette_score(scaled_features, user_data["cluster"])
    davies_bouldin = davies_bouldin_score(scaled_features, user_data["cluster"])
    print(f"\nSilhouette score: {silhouette:.4f}")
    print(f"Davies-Bouldin score: {davies_bouldin:.4f}")

    chart_paths = create_charts(user_data, summary, cluster_centers, output_folder)

    pdf_path = generate_pdf_report(
        data,
        user_data,
        summary,
        cluster_centers,
        chart_paths,
        inertias,
        silhouette,
        davies_bouldin,
        output_folder,
    )

    extra_paths = save_output_files(data, user_data, summary, cluster_centers, output_folder)

    print_final_summary(
        summary,
        output_folder,
        pdf_path,
        chart_paths,
        extra_paths,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
