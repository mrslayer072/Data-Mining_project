python basics:
terminal 
low level high level
python.exe
interpreted vs compiled

python basic syntax
variables
datatypes
functions
loops
data structures
objects oriented and classes
libraries 
pip and import 

the data Cleaning:
the data format (here csv)
the data is checked for missing values 
the data is aggregated around users and each user becomes a vector with numerical features
then the numbers of each feature are scaled to a number that fits all the numbers


the algorithms used: 
then Kmeans uses their numerical features to group them into 3 clusters by comparing all their numerical features together
k means takes a k=x
chooses x centroids
then puts the users around the centeroids
then if the centeroids needs change it changes them
if the users around them needs to be moved to another cluster then they're clusters are changed too
the elbow method is used to try different Ks to choose one ranging from 1 to 6 and 3 is chosen although 4 could also be a fitting K number
then the clusters are named manually



notes:
what we do with the data
the Kmeans and the Elbow method
the steps:
data cleaning and validating
what each lib does
the algorithm used 


used libs:
In the English `main.py`, each library is used for this:

| Library | What it does in this project |
| --- | --- |
| `os` | Reads the optional `OUTPUT_DIR` environment variable so the output folder can be changed. |
| `shutil` | Copies `main.py` into the output folder after the program runs. |
| `sys` | Prints errors and exits the program with an error code if something fails. |
| `textwrap` | Wraps long insight text so console output is easier to read. |
| `datetime.date` | Adds today’s date to the report and summary file. |
| `pathlib.Path` | Handles file and folder paths cleanly, like finding the CSV and output folder. |
| `matplotlib` / `matplotlib.pyplot` | Creates and saves charts as PNG files. |
| `numpy` | Does numeric calculations, especially safe column calculations with `np.where()`. |
| `pandas` | Loads the CSV, cleans data, groups rows by user, creates summaries, and saves CSV output. |
| `seaborn` | Makes some charts easier and cleaner, such as boxplots and heatmaps. |
| `Pillow` / `PIL` | Reads chart image sizes before inserting them into the PDF. |
| `reportlab` | Creates the PDF report, including text, tables, images, spacing, and pages. |
| `scikit-learn` / `sklearn.cluster.KMeans` | Runs the K-Means clustering model. |
| `sklearn.preprocessing.StandardScaler` | Scales numeric features before K-Means so all features are treated fairly. |
| `sklearn.metrics` | Calculates clustering quality scores: silhouette score and Davies-Bouldin score. |

The most important ones are `pandas` for data work, `scikit-learn` for clustering, `matplotlib/seaborn` for charts, and `reportlab` for the PDF report.