# Customer segmentation with clustering

Finding natural groups of wholesale clients from their spending alone (**unsupervised learning**).

**Notebook:** [`segmentation.ipynb`](segmentation.ipynb) (the readable source is [`segmentation.py`](segmentation.py))

## Dataset
[UCI Wholesale customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers) (CC BY 4.0) in `data/wholesale_customers.csv`.
It covers 440 clients of a Portuguese distributor, with annual spending on Fresh, Milk, Grocery, Frozen, Detergents/Paper and Delicatessen products.
The `Channel` column (hotel/restaurant/café vs retail) is **hidden during clustering** and only used afterwards to check the result.

## Process
1. Explore. Spending is heavily skewed, so it is log-transformed, then standardised.
2. Choose *k* with the elbow method and silhouette scores. Silhouette is highest at k = 2 (0.29).
3. Run K-means, then profile each segment by median spend.
4. Visualise in two dimensions with PCA (71% of the variance kept).
5. Get a second opinion from hierarchical clustering (Ward linkage). It agrees with K-means at adjusted Rand index 0.64.
6. Validate against the hidden `Channel` labels.
7. Look at what k = 3 adds.

## Results
| Segment | Clients | Buying pattern | Matches |
|---|---|---|---|
| 0 | 252 | More **Fresh** and **Frozen**, little grocery or detergent | 244 are hotels, restaurants or cafés |
| 1 | 188 | Lots of **Grocery, Milk, Detergents/Paper** | 134 are retail shops |

Without ever seeing the labels, the clusters match the real business channel for **85.9%** of clients
(adjusted Rand index 0.51). A distributor could use them for targeted offers: shelf-stock deals for retailers and fresh-produce deals for kitchens.

## Run it yourself
```bash
pip install -r requirements.txt
jupyter notebook segmentation.ipynb
```
