
#Import required libraries
import streamlit as st
import pandas as pd

#Configure the dashboard page
st.set_page_config(
    page_title="Countries Data Dashboard",
    layout="wide"
)

#Display the dashboard title and introduction
st.title("Countries Data Analysis Dashboard")
st.write("Explore country data, compare regions, and view machine learning results.")

#Load the processed dataset and machine learning results
df = pd.read_csv("countries_milestone2.csv")
predictions = pd.read_csv("model_predictions.csv")
confusion_matrix = pd.read_csv("confusion_matrix.csv", index_col=0)
feature_importance = pd.read_csv("feature_importance.csv")


#Create interactive filters for the dataset
st.sidebar.header("Dashboard Filters")

regions = ["All"] + sorted(df["region"].dropna().unique().tolist())
selected_region = st.sidebar.selectbox("Choose a region", regions)

categories = ["All"] + sorted(df["population_category"].dropna().unique().tolist())
selected_category = st.sidebar.selectbox("Population category", categories)

search = st.sidebar.text_input("Search for a country")

#Filter the dataset based on user selections
filtered_df = df.copy()

if selected_region != "All":
    filtered_df = filtered_df[filtered_df["region"] == selected_region]

if selected_category != "All":
    filtered_df = filtered_df[
        filtered_df["population_category"] == selected_category
    ]

if search:
    filtered_df = filtered_df[
        filtered_df["country"].str.contains(search, case=False, na=False)
    ]

#Display key dataset statistics
st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Countries / Territories", len(filtered_df))
col2.metric("Regions Represented", filtered_df["region"].nunique())
col3.metric(
    "Average Population Density",
    round(filtered_df["population_density"].mean(), 2)
)

#Display the filtered country data
st.header("1. Country Data Table")

st.dataframe(
    filtered_df[
        [
            "country",
            "region",
            "population",
            "area_km2",
            "population_density",
            "num_languages",
            "num_borders"
        ]
    ],
    use_container_width=True
)

#Visualize total population by region
st.header("2. Total Population by Region")

population_by_region = (
    filtered_df.groupby("region")["population"]
    .sum()
    .sort_values(ascending=False)
)

st.bar_chart(population_by_region)

#Compare average population density across regions
st.header("3. Average Population Density by Region")

density_by_region = (
    filtered_df.groupby("region")["population_density"]
    .mean()
    .sort_values(ascending=False)
)

st.bar_chart(density_by_region)

#Visualize countries by population category
st.header("4. Countries by Population Category")

population_categories = (
    filtered_df["population_category"]
    .value_counts()
)

st.bar_chart(population_categories)

#Display machine learning evaluation results
st.header("5. Machine Learning Results")

st.write(
    "A Decision Tree Classifier was trained to predict the recorded "
    "region of a country using numerical country features."
)

#Calculate model accuracy using the saved predictions
accuracy = (
    predictions["Actual Region"] == predictions["Predicted Region"]
).mean()

st.metric("Model Test Accuracy", f"{accuracy:.2%}")

#Display the confusion matrix
st.subheader("Confusion Matrix")
st.dataframe(confusion_matrix, use_container_width=True)

#Visualize feature importance
st.subheader("Feature Importance")

feature_col = next(
    (c for c in feature_importance.columns if "feature" in c.lower()),
    feature_importance.columns[0]
)

importance_col = next(
    (c for c in feature_importance.columns if "importance" in c.lower()),
    feature_importance.columns[-1]
)

importance_chart = feature_importance.set_index(feature_col)[importance_col]
st.bar_chart(importance_chart)


#Display actual and predicted region labels
st.subheader("Actual vs Predicted Regions")
st.dataframe(predictions, use_container_width=True)

#Display a note about model predictions
st.caption(
    "Note: The model predicts the region labels recorded in the dataset. "
    "Its predictions should not be treated as definitive geographical facts."
)
