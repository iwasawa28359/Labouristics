import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Here we generate a random dataset to simulate a bussiness's orders set with multimodal distribution, each single dataset represnts the amount of each purchase 
np.random.seed(42)

#Simulate a mobile app channel
mobile_orders = np.random.normal(loc=50, scale=10,size=120)

#Simulate an in-store channel
in_store_orders = np.random.normal(loc=75, scale=12,size=100)

#Simulate an online web bimodal channel
online_orders = np.random.normal(loc=90, scale=12,size=110)
online_b2b_orders = np.random.normal(loc=135, scale=15, size=79)
online = np.concatenate([online_orders, online_b2b_orders])

#We define some anomalies to represent outliers in the dataset
outliers = np.random.normal(loc=290, scale=99, size=10)

out_channel = ['Mobile', 'Mobile', 'Mobile', 'In-Store', 'In-Store', 'In-Store', 'Online', 'Online', 'Online', 'Online']

#We combine all datastes into a single one naming the channels and the amount for each order
channels = (['Mobile'] * len(mobile_orders) +
            ['In-Store'] * len(in_store_orders) +
            ['Online'] * len(online) +
            out_channel
)

amounts = np.concatenate([mobile_orders, in_store_orders, online, outliers])

df_orders_raw = pd.DataFrame({"order_id": range(2101,2101+len(amounts)), "channel": channels, "order_amount_usd": np.round(amounts, 2)})

#Now we replicate a realistic issue: 3duplicate orders and 2 missing orders
df_orders_raw = pd.concat([df_orders_raw, df_orders_raw.iloc[0:3]], ignore_index=True)
df_orders_raw.loc[len(df_orders_raw)] = [3234, 'Online', None]
df_orders_raw.loc[len(df_orders_raw)] = [3245, 'Online', None]

#Now load the dataset into a relational database in memory and create a table called orders
conn = sqlite3.connect(":memory:")
df_orders_raw.to_sql("orders", conn, if_exists="replace", index=False)

#SQL query to check the data in the table
query = """
SELECT channel,
        COUNT(DISTINCT order_id) AS unique_orders,
        COUNT(*) AS total_orders,
        COUNT(*) - COUNT(order_amount_usd) AS missing_orders,
        ROUND(AVG(order_amount_usd), 2) AS raw_average_order_amount
FROM orders
GROUP BY channel
ORDER BY raw_average_order_amount DESC;
"""
print("SQL query to check the data in the table:")
print(pd.read_sql_query(query, conn))

#Here we clean the dataset by removing duplicates and missing values, and then we calculate the average order amount per channel
cleaned_query = """
SELECT DISTINCT order_id, channel, order_amount_usd
FROM orders
WHERE order_amount_usd IS NOT NULL
"""

clean_df = pd.read_sql_query(cleaned_query, conn)
conn.close()

#On this section we do Pandas analysis to calculate the average order amount per channel and detect the anomalies in the dataset
clean_df["channel_mean"] = clean_df.groupby("channel")["order_amount_usd"].transform("mean")
clean_df["channel_std"] = clean_df.groupby("channel")["order_amount_usd"].transform("std")

clean_df["z_score"] = (clean_df["order_amount_usd"] - clean_df["channel_mean"]) / clean_df["channel_std"]
clean_df["anomaly"] = clean_df["z_score"].abs() > 3

clean_means = (clean_df[~clean_df["anomaly"]].groupby("channel")["order_amount_usd"].mean().round(2))

#print(clean_df[~~clean_df["anomaly"]])

#Now we make a visual representation of the data to show the differences between the raw and cleaned datasets, highlighting the anomalies detected in the dataset
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
order_channels = ["Online", "In-Store", "Mobile"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
fig.patch.set_facecolor("white")

#Bar plot for cleaned dataset
normal_df = clean_df[~clean_df["anomaly"]]
sns.barplot(data=normal_df, x="channel", y="order_amount_usd", order=order_channels, ax=axes[0], color="#b0bec5", errorbar=None)
axes[0].set_title("Cleaned Dataset: Similar Average Order Values", fontsize=12, fontweight="bold", loc="left", pad=12, color="#263238")
axes[0].set_xlabel("")
axes[0].set_ylabel("Order Amount (USD)", fontsize=10, color="#455a64")
axes[0].set_ylim(0,120)

for container in axes[0].containers:
    axes[0].bar_label(container, fmt="%.0f", padding=4, fontweight="bold", color="#37474f")

#Violin plus swarm plot for cleaned dataset
sns.violinplot(data=normal_df, x="channel", y="order_amount_usd", order=order_channels, ax=axes[1], inner=None, linewidth=1, color="#eceff1")
sns.swarmplot(data=normal_df, x="channel", y="order_amount_usd", order=order_channels, ax=axes[1], size=4, hue="channel", palette={"Online": "#1565c0", "In-Store": "#90a4ae", "Mobile": "#90a4ae"}, legend=False)

axes[1].set_title("Revealing the distribution: Two Distinct Buyer Tiers", fontsize=12, fontweight="bold", loc="left", pad=12, color="#1565c0")
axes[1].set_xlabel("")
axes[1].set_ylabel("")
axes[1].set_ylim(20,195)

#Annotations for the two peaks on Online channel
axes[1].annotate(
    "B2B / Bulk Segment (~$135)",
    xy=(0.15, 135),
    xytext=(0.55, 165),
    arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.2),
    fontsize=9,
    fontweight="bold",
    color="#1565c0",
)
axes[1].annotate(
    "Retail Segment (~$90)",
    xy=(0.15, 90),
    xytext=(0.55, 62),
    arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.2),
    fontsize=9,
    fontweight="bold",
    color="#1565c0",
)

#Declutter the axes
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cfd8dc")
    ax.spines["bottom"].set_color("#cfd8dc")
    ax.tick_params(colors="#455a64")
    ax.grid(False)

plt.tight_layout()
plt.savefig("chart_1_why_averages_lie.png", dpi=300, bbox_inches="tight")
plt.close()

#Second visualization of z-score anomaly detection
fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
fig.patch.set_facecolor("white")

sns.stripplot(data=clean_df, x="channel", y="order_amount_usd", order=order_channels, color="#b0bec5", alpha=0.65, jitter=0.22, size=5, ax=ax)
sns.stripplot(data=clean_df[clean_df["anomaly"]], x="channel", y="order_amount_usd", order=order_channels, color="#d84315", jitter=0.05, size=9, edgecolor="white", linewidth=1, ax=ax)

#Labeling each anomaly
for _, row in clean_df[clean_df["anomaly"]].iterrows():
    x_pos = order_channels.index(row["channel"])
    ax.text(
        x_pos + 0.08,
        row["order_amount_usd"],
        f"${row['order_amount_usd']:.0f} (Z={row['z_score']:.1f})",
        fontsize=8.5,
        fontweight="bold",
        color="#d84315",
        va="center",
    )

ax.set_title(
    "Z-Score Anomaly Detection with |Z|>3",
    fontsize=13,
    fontweight="bold",
    loc="left",
    pad=14,
    color="#263238",
)
ax.set_xlabel("")
ax.set_ylabel("Order Amount (USD)", fontsize=10, color="#455a64")
ax.set_ylim(0, 450)

#Declutter the axes
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#cfd8dc")
ax.spines["bottom"].set_color("#cfd8dc")
ax.tick_params(colors="#455a64")
ax.grid(False)

plt.tight_layout()
plt.savefig("chart_2_z_score_anomaly_detection.png", dpi=300, bbox_inches="tight")
plt.close()
print("Charts saved as 'chart_1_why_averages_lie.png' and 'chart_2_z_score_anomaly_detection.png'.")