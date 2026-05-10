import shutil
from datetime import date
from pathlib import Path

import matplotlib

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


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "e-commerce website data sheet.csv"
OUTPUT_DIR = PROJECT_DIR / "output"

NUMERIC_COLUMNS = [
    "price",
    "time_spent_sec",
    "session_length",
    "interaction_count",
    "is_conversion",
    "drop_off_flag",
]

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
    "device": "device_distribution.png",
    "region": "region_distribution.png",
}

CLUSTER_COLORS = ["#4E79A7", "#F28E2B", "#59A14F"]


def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def percent(value):
    return f"{value * 100:.1f}%"


def money(value):
    return f"${value:,.2f}"


def common_value(series):
    return str(series.mode().iloc[0])


def load_data():
    print_section("STEP 1: LOAD DATASET AND CHECK MISSING DATA")

    data = pd.read_csv(DATA_FILE)

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column])

    if data.isna().sum().sum() > 0:
        raise ValueError("Missing data found.")

    return data


def make_user_data(data):
    print_section("STEP 2: CREATE USER-LEVEL DATA")

    print("\nRaw cleaned data after Step 1:")
    print(data.head().to_string())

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
    print("\nUser data after grouping and aggregation:")
    print(user_data.head().to_string())

    session_lengths = data.groupby(["user_id", "session_id"])["session_length"].max()
    average_session_lengths = session_lengths.groupby("user_id").mean().rename("avg_session_length")
    print("\nSession lengths after grouping by user_id and session_id:")
    print(session_lengths.head().to_string())
    print("\nAverage session lengths per user:")
    print(average_session_lengths.head().to_string())

    user_data = user_data.merge(average_session_lengths, left_on="user_id", right_index=True)
    print("\nUser data after merging average session length:")
    print(user_data.head().to_string())

    action_counts = pd.crosstab(data["user_id"], data["user_action"])
    action_counts = action_counts[["view", "click", "add_to_cart", "purchase"]]
    action_counts = action_counts.rename(
        columns={
            "view": "count_views",
            "click": "count_clicks",
            "add_to_cart": "count_add_to_cart",
            "purchase": "count_purchases",
        }
    )
    print("\nAction counts per user:")
    print(action_counts.head().to_string())

    user_data = user_data.merge(action_counts, left_on="user_id", right_index=True)
    print("\nUser data after merging action counts:")
    print(user_data.head().to_string())

    user_data["conversion_rate"] = user_data["total_conversions"] / user_data["num_sessions"]
    user_data["conversion_rate"] = user_data["conversion_rate"].clip(0, 1)
    user_data["avg_time_per_session"] = user_data["total_time_spent"] / user_data["num_sessions"]
    print("\nFinal user data after calculated columns:")
    print(user_data.head().to_string())

    print(f"Created {len(user_data):,} user records.")
    print("Clustering features:")
    print(", ".join(CLUSTER_FEATURES))

    return user_data


def make_elbow_curve(scaled_features):
    print_section("STEP 3: MAKE THE ELBOW CURVE")

    inertias = {}
    for k in range(2, 7):
        model = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        model.fit(scaled_features)
        inertias[k] = model.inertia_
        print(f"k={k}: inertia={model.inertia_:,.2f}")

    chart_path = OUTPUT_DIR / CHART_FILES["elbow"]
    plt.figure(figsize=(8, 5))
    plt.plot(list(inertias.keys()), list(inertias.values()), marker="o")
    plt.title("Elbow Curve for K-Means")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.xticks(list(inertias.keys()))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved elbow curve: {chart_path}")
    return inertias


def run_kmeans(user_data, scaled_features, scaler):
    print_section("STEP 4: RUN K-MEANS CLUSTERING")

    kmeans = KMeans(n_clusters=3, init="k-means++", random_state=42, n_init=10)
    user_data["cluster"] = kmeans.fit_predict(scaled_features)

    cluster_centers = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=CLUSTER_FEATURES,
    )
    cluster_centers["cluster"] = cluster_centers.index
    cluster_centers["cluster_label"] = cluster_centers["cluster"].map(lambda value: f"Cluster {value}")

    print("Cluster sizes:")
    print(user_data["cluster"].value_counts().sort_index().to_string())

    return user_data, cluster_centers


def make_cluster_summary(user_data):
    print_section("STEP 5: SUMMARIZE THE CLUSTERS")

    summary = (
        user_data.groupby("cluster")
        .agg(
            size=("user_id", "count"),
            avg_conversion_rate=("conversion_rate", "mean"),
            avg_interactions=("total_interactions", "mean"),
            avg_time_per_session=("avg_time_per_session", "mean"),
            avg_price=("avg_price", "mean"),
            avg_sessions=("num_sessions", "mean"),
            add_to_cart_user_rate=("count_add_to_cart", lambda column: (column > 0).mean()),
        )
        .reset_index()
        .sort_values("cluster")
    )

    summary["pct_of_users"] = summary["size"] / summary["size"].sum()
    summary["cluster_label"] = summary["cluster"].map(lambda value: f"Cluster {value}")
    user_data["cluster_label"] = user_data["cluster"].map(lambda value: f"Cluster {value}")

    print(summary.to_string(index=False))
    return summary


def save_current_chart(path):
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved chart: {path}")


def make_charts(user_data, summary):
    print_section("STEP 6: CREATE CHARTS")

    sns.set_theme(style="whitegrid")

    chart_paths = {key: OUTPUT_DIR / filename for key, filename in CHART_FILES.items()}
    cluster_labels = summary["cluster_label"].tolist()
    color_map = {label: CLUSTER_COLORS[index] for index, label in enumerate(cluster_labels)}

    plt.figure(figsize=(7, 6))
    plt.pie(
        summary["size"],
        labels=cluster_labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=CLUSTER_COLORS,
    )
    plt.title("User Distribution by Cluster")
    save_current_chart(chart_paths["cluster_sizes"])

    plt.figure(figsize=(8, 5))
    conversion_values = summary["avg_conversion_rate"] * 100
    plt.bar(cluster_labels, conversion_values, color=[color_map[label] for label in cluster_labels])
    plt.axhline(conversion_values.mean(), color="gray", linestyle="--", label="Average")
    plt.title("Average Conversion Rate by Cluster")
    plt.ylabel("Conversion rate (%)")
    plt.legend()
    save_current_chart(chart_paths["conversion"])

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
    save_current_chart(chart_paths["interactions"])

    plt.figure(figsize=(8, 5))
    plt.bar(cluster_labels, summary["avg_price"], color=[color_map[label] for label in cluster_labels])
    plt.title("Average Product Price by Cluster")
    plt.ylabel("Average price ($)")
    save_current_chart(chart_paths["price"])

    device_table = pd.crosstab(user_data["cluster_label"], user_data["primary_device"], normalize="index") * 100
    device_table = device_table.reindex(cluster_labels)
    device_table.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="Set2")
    plt.title("Device Distribution by Cluster")
    plt.xlabel("")
    plt.ylabel("Users (%)")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Device", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_current_chart(chart_paths["device"])

    region_table = pd.crosstab(user_data["cluster_label"], user_data["primary_region"], normalize="index") * 100
    region_table = region_table.reindex(cluster_labels)
    region_table.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="tab20")
    plt.title("Region Distribution by Cluster")
    plt.xlabel("")
    plt.ylabel("Users (%)")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_current_chart(chart_paths["region"])

    chart_paths["elbow"] = OUTPUT_DIR / CHART_FILES["elbow"]
    return chart_paths


def pdf_table(rows, widths, styles):
    table_rows = []
    for row_number, row in enumerate(rows):
        cells = []
        for value in row:
            style = styles["Small"]
            if row_number == 0:
                style = ParagraphStyle(
                    "HeaderCell",
                    parent=styles["Small"],
                    textColor=colors.white,
                    fontName="Helvetica-Bold",
                )
            cells.append(Paragraph(str(value), style))
        table_rows.append(cells)

    table = Table(table_rows, colWidths=widths, repeatRows=1)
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


def simple_value(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer, int)):
        return f"{int(value):,}"
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.3f}".rstrip("0").rstrip(".")
    return str(value)


def dataframe_rows(dataframe, columns):
    rows = [columns]
    for _, row in dataframe[columns].iterrows():
        rows.append([simple_value(row[column]) for column in columns])
    return rows


def add_chart(story, path, caption, styles):
    with PILImage.open(path) as image:
        image_width, image_height = image.size

    scale = min((6.7 * inch) / image_width, (4.3 * inch) / image_height)
    story.append(Image(str(path), width=image_width * scale, height=image_height * scale))
    story.append(Paragraph(caption, styles["Small"]))
    story.append(Spacer(1, 0.1 * inch))


def make_pdf(data, user_data, summary, cluster_centers, inertias, silhouette, davies_bouldin, chart_paths):
    print_section("STEP 7: CREATE THE PDF REPORT")

    base_styles = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "Title",
            parent=base_styles["Title"],
            fontSize=24,
            leading=30,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1F4E79"),
            spaceAfter=18,
        ),
        "Subtitle": ParagraphStyle(
            "Subtitle",
            parent=base_styles["Normal"],
            fontSize=13,
            leading=18,
            alignment=TA_CENTER,
            spaceAfter=14,
        ),
        "Heading": ParagraphStyle(
            "Heading",
            parent=base_styles["Heading1"],
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=6,
            spaceAfter=10,
        ),
        "Subheading": ParagraphStyle(
            "Subheading",
            parent=base_styles["Heading2"],
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#2F6F4E"),
            spaceBefore=8,
            spaceAfter=5,
        ),
        "Small": ParagraphStyle("Small", parent=base_styles["BodyText"], fontSize=8, leading=10, spaceAfter=3),
    }

    pdf_path = OUTPUT_DIR / "analysis_report.pdf"
    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )

    story = []
    story.append(Spacer(1, 2.0 * inch))
    story.append(Paragraph("K-Means Cluster Export Report", styles["Title"]))
    story.append(Paragraph("E-Commerce Dataset Outputs", styles["Subtitle"]))
    story.append(Paragraph(f"Generated on {date.today().isoformat()}", styles["Subtitle"]))
    story.append(PageBreak())

    dates = pd.to_datetime(data["timestamp_utc"])
    overview_rows = [
        ["Metric", "Value"],
        ["Transaction rows", f"{len(data):,}"],
        ["Unique users", f"{user_data['user_id'].nunique():,}"],
        ["Columns", f"{data.shape[1]:,}"],
        ["Date range", f"{dates.min().strftime('%Y-%m-%d')} to {dates.max().strftime('%Y-%m-%d')}"],
        ["Overall conversion rate", percent(data["is_conversion"].mean())],
        ["Overall drop-off rate", percent(data["drop_off_flag"].mean())],
        ["Average product price", money(data["price"].mean())],
    ]

    story.append(Paragraph("1. Dataset Overview", styles["Heading"]))
    story.append(pdf_table(overview_rows, [2.4 * inch, 4.1 * inch], styles))
    story.append(Spacer(1, 0.15 * inch))

    sample_columns = ["session_id", "user_id", "user_action", "category", "price", "device_type", "region"]
    story.append(Paragraph("Input Data Sample", styles["Subheading"]))
    story.append(
        pdf_table(
            dataframe_rows(data.head(5), sample_columns),
            [0.85 * inch, 0.75 * inch, 0.85 * inch, 1.0 * inch, 0.65 * inch, 0.85 * inch, 0.55 * inch],
            styles,
        )
    )
    story.append(PageBreak())

    column_rows = [["Column", "Data type", "Missing values"]]
    for column in data.columns:
        column_rows.append([column, str(data[column].dtype), int(data[column].isna().sum())])
    story.append(Paragraph("Column Metadata", styles["Heading"]))
    story.append(pdf_table(column_rows, [2.7 * inch, 1.9 * inch, 1.4 * inch], styles))
    story.append(PageBreak())

    final_export = user_data[["user_id"] + CLUSTER_FEATURES + ["cluster", "cluster_label"]]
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
    story.append(Paragraph("2. Final Processed Dataset", styles["Heading"]))
    story.append(Paragraph("Final Dataset Sample", styles["Subheading"]))
    story.append(
        pdf_table(
            dataframe_rows(final_export.head(5), final_preview_columns),
            [
                0.75 * inch,
                0.75 * inch,
                0.75 * inch,
                0.7 * inch,
                0.7 * inch,
                0.75 * inch,
                0.65 * inch,
                0.75 * inch,
                0.8 * inch,
            ],
            styles,
        )
    )
    story.append(PageBreak())

    cluster_rows = [
        ["Cluster", "Users", "Conversion", "Interactions", "Time/Session", "Avg Price", "Cart User Rate"]
    ]
    for _, row in summary.iterrows():
        cluster_rows.append(
            [
                row["cluster_label"],
                f"{int(row['size']):,} ({percent(row['pct_of_users'])})",
                percent(row["avg_conversion_rate"]),
                f"{row['avg_interactions']:.2f}",
                f"{row['avg_time_per_session']:.1f}s",
                money(row["avg_price"]),
                percent(row["add_to_cart_user_rate"]),
            ]
        )

    center_columns = ["cluster_label"] + CLUSTER_FEATURES
    story.append(Paragraph("3. Cluster Results", styles["Heading"]))
    story.append(Paragraph("Cluster Counts and Numeric Summaries", styles["Subheading"]))
    story.append(
        pdf_table(
            cluster_rows,
            [1.15 * inch, 1.0 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch, 0.85 * inch, 0.9 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Cluster Centers", styles["Subheading"]))
    story.append(
        pdf_table(
            dataframe_rows(cluster_centers[center_columns], center_columns),
            [0.8 * inch, 0.82 * inch, 0.82 * inch, 0.76 * inch, 0.76 * inch, 0.82 * inch, 0.72 * inch, 0.82 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 0.15 * inch))

    settings_rows = [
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
    story.append(pdf_table(settings_rows, [2.1 * inch, 4.4 * inch], styles))
    story.append(PageBreak())

    story.append(Paragraph("4. Charts", styles["Heading"]))
    chart_captions = [
        ("elbow", "Elbow Curve"),
        ("cluster_sizes", "Cluster Distribution"),
        ("conversion", "Average Conversion Rate by Cluster"),
        ("interactions", "Interactions by Cluster"),
        ("price", "Average Product Price by Cluster"),
        ("device", "Device Distribution by Cluster"),
        ("region", "Region Distribution by Cluster"),
    ]

    for index, (chart_key, caption) in enumerate(chart_captions):
        add_chart(story, chart_paths[chart_key], caption, styles)
        if index in [1, 3, 5]:
            story.append(PageBreak())

    document.build(story)
    print(f"Saved PDF report: {pdf_path}")
    return pdf_path


def save_outputs(user_data, summary, cluster_centers):
    print_section("STEP 8: SAVE OUTPUT FILES")

    final_export = user_data[["user_id"] + CLUSTER_FEATURES + ["cluster", "cluster_label"]]
    summary_columns = [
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
    center_columns = ["cluster", "cluster_label"] + CLUSTER_FEATURES

    user_segments_path = OUTPUT_DIR / "user_segments.csv"
    cluster_summary_path = OUTPUT_DIR / "cluster_summary.csv"
    cluster_centers_path = OUTPUT_DIR / "cluster_centers.csv"

    final_export.to_csv(user_segments_path, index=False)
    summary[summary_columns].to_csv(cluster_summary_path, index=False)
    cluster_centers[center_columns].to_csv(cluster_centers_path, index=False)

    shutil.copy2(Path(__file__).resolve(), OUTPUT_DIR / "main.py")

    print(f"Saved final clustered dataset CSV: {user_segments_path}")
    print(f"Saved cluster summary CSV: {cluster_summary_path}")
    print(f"Saved cluster centers CSV: {cluster_centers_path}")

    return [user_segments_path, cluster_summary_path, cluster_centers_path, OUTPUT_DIR / "main.py"]


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    data = load_data()
    user_data = make_user_data(data)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(user_data[CLUSTER_FEATURES])
    print("\nScaled the clustering features with StandardScaler.")

    inertias = make_elbow_curve(scaled_features)
    user_data, cluster_centers = run_kmeans(user_data, scaled_features, scaler)
    summary = make_cluster_summary(user_data)

    silhouette = silhouette_score(scaled_features, user_data["cluster"])
    davies_bouldin = davies_bouldin_score(scaled_features, user_data["cluster"])
    print(f"\nSilhouette score: {silhouette:.4f}")
    print(f"Davies-Bouldin score: {davies_bouldin:.4f}")

    chart_paths = make_charts(user_data, summary)
    pdf_path = make_pdf(data, user_data, summary, cluster_centers, inertias, silhouette, davies_bouldin, chart_paths)
    extra_files = save_outputs(user_data, summary, cluster_centers)

    print_section("STEP 9: FINAL CONSOLE SUMMARY")
    print("Final cluster table:")
    print(summary.to_string(index=False))

    print("\nFiles created:")
    print(f"- created: {pdf_path}")
    for path in chart_paths.values():
        print(f"- created: {path}")
    for path in extra_files:
        print(f"- created: {path}")

    print("\nSUCCESS: K-Means clustering export complete.")
    print(f"All outputs saved in: {OUTPUT_DIR}")


main()
