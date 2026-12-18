# Tutorial 10: Cluster Evaluation — Complete Answers & Solutions

> Reference solutions and explanations for `Week10/tutorial10.ipynb` (using `Week10/iris.csv` and the K-means implementation from `Week9/tutorial09.ipynb`).

---

## 1. Setup & K-means Code from Tutorial 9 (Cell 3)

Copy the data import, min-max normalization, and K-means helper functions from Tutorial 9 (`tutorial09.ipynb`). As suggested in the notebook, `print(diff)` inside `k_means()` is commented out to keep the output clean.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# print only part of the data
np.set_printoptions(precision=4, threshold=20, edgeitems=5)

iris_original = pd.read_csv('iris.csv')
# remove target values (unsupervised learning)
iris = iris_original.drop(columns='class').values

# min-max normalization to [0, 1]
feature_min = np.min(iris, axis=0)
feature_max = np.max(iris, axis=0)
feature_range = feature_max - feature_min
iris = (iris - feature_min) / feature_range


def get_initial_centroids(K, n):
    return np.random.rand(K, n)


def get_dist(data, centroids, cluster):
    differences = data - centroids[cluster]
    return np.sqrt(np.sum(differences ** 2, axis=1, keepdims=True))


def get_dists(data, centroids):
    distances = [get_dist(data, centroids, k) for k in range(centroids.shape[0])]
    return np.concatenate(distances, axis=1)


def get_clusters(data, centroids):
    return np.argmin(get_dists(data, centroids), axis=1)


def get_centroid(data, clusters, cluster):
    return np.mean(data[clusters == cluster], axis=0)


def get_centroids(data, clusters):
    present_clusters = np.unique(clusters)
    return np.vstack([get_centroid(data, clusters, cluster) for cluster in present_clusters])


def k_means(data, K):
    epsilon = 1e-10
    centroids = get_initial_centroids(K, data.shape[1])
    while True:
        clusters = get_clusters(data, centroids)
        new_centroids = get_centroids(data, clusters)
        if new_centroids.shape[0] < K:
            return None, None
        diff = np.sum(np.abs(new_centroids - centroids))
        # print(diff)
        if diff <= epsilon:
            return new_centroids, clusters
        centroids = new_centroids
    return centroids, clusters
```

---

## 2. Sum of Squared Errors (SSE) (Cells 5–7)

The Sum of Squared Errors (SSE) measures cluster cohesion as the total squared Euclidean distance from each data point to its assigned centroid:

$$\text{SSE} = \sum_{k=0}^{K-1} \sum_{x \in C_k} \|x - c_k\|_2^2 = \sum_{i=0}^{M-1} \|x_i - c_{\text{clusters}[i]}\|_2^2$$

```python
def get_sse(data, centroids, clusters):
    # calc and return the SSE for the given clustering
    return float(np.sum((data - centroids[clusters]) ** 2))
```

*(Alternatively, looping over clusters: `sum(np.sum((data[clusters == k] - centroids[k]) ** 2) for k in range(centroids.shape[0]))`.)*

**Test call & verified output:**

```python
np.random.seed(1234)
centroids, clusters = k_means(iris, 3)
print("SSE: ", get_sse(iris, centroids, clusters))
```

```text
SSE:  10.908274989622528
```

---

## 3. Multiple-Run K-means Wrapper (Cells 8–11)

Because K-means depends on random centroid initialization and can get stuck in poor local minima (or collapse a cluster), `k_means_wrapper` runs K-means `runs` times and returns the valid run with the lowest SSE.

```python
def k_means_wrapper(data, K, runs):
    # initialize
    best_sse = np.inf
    best_centroids = None
    best_clusters = None
    for run in range(runs):
        # run K-means and
        curr_centroids, curr_clusters = k_means(data, K)
        # test whether the run was successful
        if curr_centroids is not None:
            # calculate and print SSE,
            curr_sse = get_sse(data, curr_centroids, curr_clusters)
            print(curr_sse)
            # keep the best results
            if curr_sse < best_sse:
                best_sse = curr_sse
                best_centroids = curr_centroids
                best_clusters = curr_clusters
    return best_sse, best_centroids, best_clusters
```

**Test call & verified output:**

```python
np.random.seed(1234)
k_means_wrapper(iris, 3, 10)
```

```text
10.908274989622528
6.998114004826762
6.998114004826762
7.138647703985377
6.998114004826762
6.998114004826762
7.138647703985377
7.138647703985377
7.138647703985377
6.998114004826762

(6.998114004826762,
 array([[0.44125683, 0.30737705, 0.57571548, 0.54918033],
        [0.70726496, 0.4508547 , 0.79704476, 0.82478632],
        [0.19611111, 0.59083333, 0.07864407, 0.06      ]]),
 array([2, 2, 2, ..., 1, 1, 0]))
```

---

## 4. Comparing Clusterings & Using Class Labels (Cells 12–14)

**Question:** *Compare the resulting clustering to the first clustering you saw after the initial K-means run. To interpret it, look at the `iris_original` data frame and look at the class labels.*

In `iris_original`, the 150 rows are ordered by species:
- Rows `0–49`: `Iris-setosa`
- Rows `50–99`: `Iris-versicolor`
- Rows `100–149`: `Iris-virginica`

We can check how the clusters map to the true species using `pd.crosstab()` with `clusters` (from Cell 6) and `best_clusters` (unpacked from `k_means_wrapper(iris, 3, 10)` — note that Cell 10 in the notebook calls `k_means_wrapper(iris, 3, 10)` without storing its return value):

```python
# Initial single run (uses clusters from Cell 6)
print(pd.crosstab(iris_original['class'], clusters))

# Best run from k_means_wrapper (unpacking the 3rd return value: best_clusters)
np.random.seed(1234)
_, _, best_clusters = k_means_wrapper(iris, 3, 10)
print(pd.crosstab(iris_original['class'], best_clusters))
```

1. **Initial single run (`SSE = 10.9083`, `SC = 0.4977`)** — poor local minimum:

   | True Class | Cluster 0 | Cluster 1 | Cluster 2 |
   | --- | ---: | ---: | ---: |
   | `Iris-setosa` | 18 | 0 | 32 |
   | `Iris-versicolor` | 4 | 46 | 0 |
   | `Iris-virginica` | 0 | 50 | 0 |

   - `Iris-setosa` was mistakenly **split** across Cluster 0 (18 points) and Cluster 2 (32 points).
   - `Iris-versicolor` (46 points) and `Iris-virginica` (all 50 points) were **merged** into Cluster 1.

2. **Best run from `k_means_wrapper` (`SSE = 6.9981`, `SC = 0.5043`)** — much better clustering:

   | True Class | Cluster 0 | Cluster 1 | Cluster 2 |
   | --- | ---: | ---: | ---: |
   | `Iris-setosa` | 0 | 0 | 50 |
   | `Iris-versicolor` | 47 | 3 | 0 |
   | `Iris-virginica` | 14 | 36 | 0 |

   - All 50 `Iris-setosa` samples are placed cleanly in **Cluster 2** (100% pure).
   - Most `Iris-versicolor` samples (47/50) are in **Cluster 0** and most `Iris-virginica` samples (36/50) are in **Cluster 1**, with 17 boundary points swapped (`3` Versicolor in Cluster 1, `14` Virginica in Cluster 0), giving $133/150 \approx 88.7\%$ agreement with the true species.
   - **How class labels help evaluate clustering:** Even though K-means is unsupervised (labels are withheld during training), comparing clusters against known labels afterward (via a contingency table / purity / accuracy after cluster-to-class matching) provides an **external evaluation**. It confirms that multiple restarts (`k_means_wrapper`) escaped the bad local minimum and shows that `Setosa` is linearly/geometrically separable while `Versicolor` and `Virginica` overlap slightly in feature space.

---

## 5. Silhouette Coefficient (SC) (Cells 15–18)

For each data point $i$:
- $a_i$: mean Euclidean distance from point $i$ to all **other** points in its own cluster $C(i)$ (excluding $i$ itself, i.e., dividing by $|C(i)| - 1$).
- $b_i$: minimum over all other clusters $C_k \neq C(i)$ of the mean Euclidean distance from point $i$ to all points in $C_k$.
- Silhouette coefficient for point $i$:
  $$s_i = \frac{b_i - a_i}{\max(a_i, b_i)} \in [-1, 1]$$
  (If a cluster contains only 1 point, $s_i = 0$ by convention.)

```python
def get_silhouette_i(data, clusters, item):
    own_cluster = clusters[item]
    own_points = data[np.where(clusters == own_cluster)]
    if len(own_points) <= 1:
        return 0.0
    # calc a_i (exclude distance from point to itself, which is 0)
    dists_own = np.sqrt(np.sum((own_points - data[item]) ** 2, axis=1))
    a_i = np.sum(dists_own) / (len(own_points) - 1)

    b_i = np.inf
    cluster_ids = np.unique(clusters)
    for cluster in cluster_ids:
        if cluster == own_cluster:
            continue
        # calc curr_b_i for cluster
        other_points = data[np.where(clusters == cluster)]
        curr_b_i = np.mean(np.sqrt(np.sum((other_points - data[item]) ** 2, axis=1)))
        b_i = np.minimum(b_i, curr_b_i)

    # calculate sc using a_i and b_i
    denom = np.maximum(a_i, b_i)
    return 0.0 if denom == 0 else float((b_i - a_i) / denom)


def get_silhouette(data, clusters):
    # return the mean silhouette coefficient for all data points i
    return float(np.mean([get_silhouette_i(data, clusters, i) for i in range(data.shape[0])]))
```

**Test call & verified output:**

```python
# test call (uses clusters from the initial Cell 6 k_means run)
print("SC: ", get_silhouette(iris, clusters))
```

```text
SC:  0.49766753566126076
```

*(Note: Cell 10 did not reassign `clusters`, so `clusters` in Cell 17 still holds the initial run's assignments and gives `0.49766753566126076`. On `best_clusters` from `k_means_wrapper`, the Silhouette Coefficient improves to `0.5043188549150883`.)*

---

## 6. Finding the Number of Clusters $K$ (Cells 19–25)

Remember to comment out `print(curr_sse)` inside `k_means_wrapper()` before running the loop over $K \in \{2, \dots, 8\}$.

```python
def find_number_of_clusters(data, K_min, K_max, runs):
    result = np.empty([K_max - K_min + 1, 3])
    for K in range(K_min, K_max + 1):
        # call k_means_wrapper(),
        sse, centroids, clusters = k_means_wrapper(data, K, runs)
        # test if the run was successful,
        # calculate silhouette coefficient
        if centroids is not None:
            sc = get_silhouette(data, clusters)
        else:
            sc = np.nan
        result[K - K_min] = [K, sse, sc]
    return result
```

**Test call & plots (Cells 22–24):**

```python
result = find_number_of_clusters(iris, 2, 8, 20)
print(result)

# plot SSE
plt.plot(result[:, 0], result[:, 1])
plt.xlabel("K")
plt.ylabel("SSE")
plt.show()

# plot silhouette coefficient
plt.plot(result[:, 0], result[:, 2])
plt.xlabel("K")
plt.ylabel("Silhouette Coefficient")
plt.show()
```

*(Optional from Cell 19: to inspect a 2D scatter plot for each $K$, e.g. petal length vs. petal width, inside the loop in `find_number_of_clusters` you can plot `plt.scatter(data[:, 2], data[:, 3], c=clusters, cmap='rainbow')`.)*

**Observed values (continuing from Cell 10's RNG state after `np.random.seed(1234)`, `runs=20`):**

| $K$ | Best SSE | Silhouette Coefficient (SC) |
| ---: | ---: | ---: |
| 2 | 12.1437 | **0.6295** |
| 3 | **6.9981** | 0.5043 |
| 4 | 5.5328 | 0.4446 |
| 5 | 4.5774 | 0.3522 |
| 6 | 3.9147 | 0.3504 |
| 7 | 3.7085 | 0.3118 |
| 8 | 3.2881 | 0.3286 |

*(Small variations for $K \ge 5$ can occur across different random seeds.)*

### Interpretation (Cell 25)

1. **SSE (Elbow Method):** SSE drops sharply from $K=2$ (`12.14`) to $K=3$ (`7.00`), after which improvements flatten out much more slowly (`5.53`, `4.58`, `3.91`, ...). This clear "elbow" points to **$K = 3$**.
2. **Silhouette Coefficient:** SC reaches its clear maximum at **$K = 2$** (`0.6295`), noticeably higher than at $K = 3$ (`0.5043`), and keeps decreasing for larger $K$. Thus, the Silhouette Coefficient favors **$K = 2$**.
3. **Why they differ (using the scatter plots):** The pairwise scatter plots (`iris-scatter.png`) show that `Iris-setosa` forms a compact, completely isolated cluster (especially along `petal length` and `petal width`), while `Iris-versicolor` and `Iris-virginica` sit right next to each other and partially overlap at their boundary.
   - Geometrically, the dataset looks like **2 well-separated clusters** (`Setosa` vs. `Versicolor + Virginica`), which is why **$K=2$ maximizes the Silhouette Coefficient**.
   - Splitting the `Versicolor + Virginica` region into two sub-clusters (**$K=3$**) cuts SSE nearly in half (explaining the SSE elbow at $K=3$) and recovers the 3 biological species, at the cost of a slightly lower SC due to points near the overlapping boundary.

---

## 7. Hopkins Statistic (Cells 26–33)

### Nearest-Neighbor Distance (Cells 27–29)

When `point` is itself a row of `data` (like `iris[0, :]`), its distance to itself is `0`. To return the distance to the nearest *other* point in `data`, we filter for strictly positive distances (`dists > 0`):

```python
def get_nn_dist(data, point):
    # return distance to nearest neighbor of point in data
    dists = np.sqrt(np.sum((data - point) ** 2, axis=1))
    nonzero = dists[dists > 0]
    if len(nonzero) == 0:
        return 0.0
    return float(np.min(nonzero))
```

**Test call & verified output:**

```python
print("NN random: ", get_nn_dist(iris, np.random.rand(4)))
print("NN data: ", get_nn_dist(iris, iris[0, :]))
```

```text
NN random:  0.6898643410351861
NN data:  0.03254041656427033
```

*(Note: `NN random` matches `0.6898643410351861` when continuing directly from the notebook's RNG sequence above, and varies otherwise.)*

### Hopkins Statistic Function & Interpretation (Cells 30–33)

1. Generate `npoints` uniformly distributed random points $y_1, \dots, y_p$ inside the feature bounds `[min, max]` per column (for min-max normalized `iris`, this is $[0, 1)^4$).
2. Sample `npoints` actual data points $x_1, \dots, x_p$ without replacement from `data`.
3. Compute nearest-neighbor distances $u_i = \text{get\_nn\_dist}(\text{data}, y_i)$ for the random points and $w_i = \text{get\_nn\_dist}(\text{data}, x_i)$ for the sampled data points.
4. Compute the Hopkins statistic:
   $$H = \frac{\sum_{i=1}^{p} u_i}{\sum_{i=1}^{p} u_i + \sum_{i=1}^{p} w_i}$$

```python
def get_hopkins_statistic(data, npoints):
    # create npoints random points,
    d_min = np.min(data, axis=0)
    d_max = np.max(data, axis=0)
    rand_points = np.random.uniform(d_min, d_max, size=(npoints, data.shape[1]))

    # sample npoints data points,
    sample_idx = np.random.choice(data.shape[0], size=npoints, replace=False)
    sample_points = data[sample_idx]

    # call get_nn_dist for these points,
    u_sum = np.sum([get_nn_dist(data, p) for p in rand_points])
    w_sum = np.sum([get_nn_dist(data, p) for p in sample_points])

    # calculate Hopkins statistic
    return float(u_sum / (u_sum + w_sum))
```

**Test call (`npoints = 15`):**

```python
print("H: ", get_hopkins_statistic(iris, 15))
```

```text
H:  0.8359564197050207
```

*(Across 10 independent trials with `npoints = 15`, `H` typically falls around **`0.80` – `0.87`**, mean **`~0.838`**.)*

### Interpretation

- **$H \approx 0.5$**: Points are uniformly/randomly distributed (no meaningful cluster structure; $u_i \approx w_i$).
- **$H \to 1.0$** (typically $H > 0.75$): Random points in feature space are much farther from the data than real data points are from each other ($u_i \gg w_i$), indicating **strong clustering tendency**.
- **$H \to 0.0$**: Points are regularly spaced (e.g., on a grid).
- Since $H \approx 0.84 \gg 0.5$ on the Iris dataset, the data clearly exhibits **strong clustering tendency**, confirming that applying clustering algorithms like K-means is meaningful.

*(Note: Some textbooks/libraries define the Hopkins statistic inversely as $H' = \frac{\sum w_i}{\sum u_i + \sum w_i} = 1 - H$. Under that inverted convention, you get $H' \approx 0.16$, where values close to $0$ indicate strong clustering tendency.)*
