# %% [markdown]
# # Customer segmentation with clustering (unsupervised learning)
#
# **Business question:** a wholesale distributor sells to 440 clients (restaurants, cafés, hotels and retail shops). Can we find natural
# **groups of clients with similar buying habits**, without being told who is who, so each group can get its own offers?
#
# **Data:** UCI *Wholesale customers*: annual spending (in monetary units) on six product types per client, plus `Channel` and `Region`.
# We **hide `Channel`** (1 = hotel/restaurant/café, 2 = retail) while clustering, then use it at the end to see whether the clusters found something real.
#
# **Steps:** explore → log-transform and scale → choose *k* (elbow + silhouette) → K-means → profile the segments → visualise with PCA → compare with hierarchical clustering → check against `Channel`.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

df = pd.read_csv("data/wholesale_customers.csv")
spend_cols = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
print(df.shape)
df[spend_cols].describe().T.round(0)

# %% [markdown]
# ## 1. Explore: spending is very skewed
# A few clients spend 10–20 times more than the median. K-means uses distances, so those giants would dominate.
# A **log transform** evens things out, then **standardising** puts every product on the same scale.

# %%
fig, axes = plt.subplots(2, 6, figsize=(18, 5))
for i, c in enumerate(spend_cols):
    sns.histplot(df[c], bins=30, ax=axes[0, i]).set_title(c)
    sns.histplot(np.log1p(df[c]), bins=30, ax=axes[1, i], color="seagreen").set_title(f"log {c}")
plt.tight_layout()
plt.show()

# %%
from sklearn.preprocessing import StandardScaler

X_log = np.log1p(df[spend_cols])
X = StandardScaler().fit_transform(X_log)

plt.figure(figsize=(6, 5))
sns.heatmap(X_log.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, cbar=False)
plt.title("Grocery, Milk and Detergents/Paper move together")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. How many segments? Elbow and silhouette
# - **Elbow:** inertia (total distance to cluster centres) always drops as *k* grows. Look for where the drop flattens.
# - **Silhouette:** how well each point fits its own cluster compared with the next nearest one (−1 to 1, higher is better).

# %%
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(list(ks), inertia, "o-"); axes[0].set(title="Elbow method", xlabel="k", ylabel="inertia")
axes[1].plot(list(ks), sil, "o-", color="darkorange"); axes[1].set(title="Silhouette score", xlabel="k")
plt.tight_layout()
plt.show()
pd.DataFrame({"k": list(ks), "silhouette": np.round(sil, 3)}).set_index("k").T

# %% [markdown]
# The silhouette score is highest at **k = 2**, and the elbow bends around 2–3. We take **k = 2** for the main segmentation
# (simple, and the clearest separation), and later look at k = 3 to see what extra detail it adds.

# %%
km = KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE).fit(X)
df["segment"] = km.labels_
df["segment"].value_counts().sort_index()

# %% [markdown]
# ## 3. Profile the segments
# Medians in the original money units are easier to read than scaled numbers.

# %%
profile = df.groupby("segment")[spend_cols].median().round(0)
profile["clients"] = df["segment"].value_counts().sort_index()
profile

# %%
(df.groupby("segment")[spend_cols].median().T).plot.bar(figsize=(9, 4), logy=True,
    title="Median annual spend by segment (log scale)")
plt.ylabel("spend")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# %% [markdown]
# One segment buys a lot of **Grocery, Milk and Detergents/Paper** (the shape of a **retail shop** restocking shelves).
# The other buys relatively more **Fresh and Frozen** food (the shape of a **restaurant or hotel kitchen**).
#
# ## 4. See the segments with PCA
# PCA squeezes the six spending columns into two new axes that keep as much of the variation as possible, purely for plotting.

# %%
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=RANDOM_STATE)
pcs = pca.fit_transform(X)
print("Variance kept by 2 components:", pca.explained_variance_ratio_.round(3), "total", pca.explained_variance_ratio_.sum().round(3))

plt.figure(figsize=(7, 5))
sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=df["segment"], palette="Set1", s=35)
centres = pca.transform(km.cluster_centers_)
plt.scatter(centres[:, 0], centres[:, 1], marker="X", s=250, c="black", label="centres")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title("K-means segments in PCA space"); plt.legend()
plt.tight_layout()
plt.show()

pd.DataFrame(pca.components_, columns=spend_cols, index=["PC1", "PC2"]).round(2)

# %% [markdown]
# ## 5. A second opinion: hierarchical clustering
# Agglomerative (Ward) clustering builds groups bottom-up. If it finds roughly the same split, we can trust the segments more.

# %%
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

Z = linkage(X, method="ward")
plt.figure(figsize=(11, 3.8))
dendrogram(Z, truncate_mode="lastp", p=30, no_labels=True)
plt.title("Ward dendrogram (last 30 merges)")
plt.tight_layout()
plt.show()

agg = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(X)
print(f"Agreement between K-means and hierarchical (adjusted Rand index): {adjusted_rand_score(km.labels_, agg):.2f}")

# %% [markdown]
# ## 6. Did the clusters find something real? Compare with the hidden `Channel`

# %%
ct = pd.crosstab(df["segment"], df["Channel"].map({1: "Hotel/Restaurant/Café", 2: "Retail"}))
print(ct)
print(f"\nAdjusted Rand index vs Channel: {adjusted_rand_score(df['Channel'], df['segment']):.2f}")
majority = ct.max(axis=1).sum() / ct.values.sum()
print(f"Clients whose segment matches their segment's main channel: {majority:.1%}")

# %% [markdown]
# Without ever seeing `Channel`, K-means largely rediscovered the **retail vs restaurant/hotel** split from spending habits alone.
#
# ## 7. What does k = 3 add?

# %%
km3 = KMeans(n_clusters=3, n_init=20, random_state=RANDOM_STATE).fit(X)
p3 = df.assign(seg3=km3.labels_).groupby("seg3")[spend_cols].median().round(0)
p3["clients"] = pd.Series(km3.labels_).value_counts().sort_index()
p3

# %% [markdown]
# ## Takeaways
# - **Scale matters** for distance-based methods: log + standardise before clustering skewed money data.
# - Use **both** the elbow and silhouette to choose *k*, then sanity-check that the segments make business sense.
# - Two different algorithms agreeing (K-means and Ward) makes the result more trustworthy.
# - The segments line up well with the real business channels, so a distributor could plan shelf-stock promotions for one group and fresh-produce deals for the other.
