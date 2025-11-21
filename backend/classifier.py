import pandas as pd
import plotly.express as px

# Load the CSV file
df = pd.read_csv("ASAP2_train_sourcetexts.csv")

# See what columns exist
#print("Columns:", df.columns.tolist())

# Check how many rows/essays are in the dataset
#print("Total essays:", len(df))

print(df.columns.tolist())



#print(df["score"].value_counts())

df["length"] = df["assignment"].str.len()

df = df.sort_values("length")

print(df["length"].max())
print(df.columns.tolist())

fig = px.histogram(df, x="length", nbins=100, title="Length Distribution")
fig.show()
print("done")
