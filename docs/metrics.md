Calculating a statistics vector for a graph, $g(y)$, is a crucial component of ERGMs. 
Formally, $g$ is a function that receives a graph and returns a vector $g(y) \in \mathbb{R}^q$ with some statistics on that graph. These statistics can be as simple as counting the number of edges in the graph, calculating the number of triangles, or even more complex statistics that depend on exogenous variables for each node.

pyERGM provides a collection of metrics that can be used to calculate these statistics. These metrics are implemented as classes that inherit from the `Metric` class.

## The `Metric` class
Every metric in pyERGM is inherited from the `Metric` class, which defines the interface for calculating statistics on graphs. The method a metric implements is `calculate_for_sample`, which calculates the statistics for a whole sample of graphs at once (see [Creating custom metrics](../custom_metrics/)). To calculate the statistics of a single graph, use the `calculate` method that every metric inherits from `Metric`.

```python
pyERGM.metrics.Metric.calculate(input: np.ndarray)
```
**Parameters**:

* **input** (*np.ndarray*) - The input graph for which to calculate the statistics, represented as an adjacency matrix of shape `(n, n)`.

**Returns**:

* **result** (*scalar or np.ndarray*) - The calculated statistics. A metric with a single statistic (e.g., `NumberOfEdgesDirected`) returns a scalar, and a metric with multiple statistics (e.g., `InDegree`) returns a vector of length `num_statistics`. The metrics that weight edges by exogenous attributes (`NodeMatch`, `NodeAttrSum`, `NodeAttrSumOut`, `NodeAttrSumIn` and `SumDistancesConnectedNeurons`) return a vector of length 1.

`calculate_for_sample(networks_sample)` receives a sample of graphs as an array of shape `(n, n, sample_size)`, and returns an array of shape `(sample_size,)` for a metric with a single statistic, or `(num_statistics, sample_size)` for a metric with multiple statistics (`(1, sample_size)` for the exogenous-weighted metrics above).

### Examples
#### Basic metrics
As our first example, we will calculate two statistics for a directed graph with 4 nodes -

* The number of edges in the graph
* The number of reciprocal edges in the graph (i.e. how many node pairs have reciprocal edges between them).

```python
import numpy as np
from pyERGM.metrics import NumberOfEdgesDirected, TotalReciprocity

# Create a connectivity matrix for a directed graph with 4 nodes
W = np.array([
    [0, 1, 0, 0],
    [1, 0, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 0]
])


num_edges = NumberOfEdgesDirected()
total_reciprocity = TotalReciprocity()

print(f"Number of edges: {num_edges.calculate(W)}")
print(f"Total reciprocity: {total_reciprocity.calculate(W)}")
```

Output:
```
Number of edges: 6.0
Total reciprocity: 1.0
```

As expected, the graph has 6 edges and 1 reciprocal edge between nodes 1 and 2.

#### Metrics with multiple statistics
As opposed to the `NumberOfEdgesDirected` metric which returns a scalar, some metrics return a vector of statistics. For example, the `InDegree` and `OutDegree` metrics calculate the indegrees and outdegrees of each node in the graph.

```python
from pyERGM.metrics import InDegree, OutDegree

indeg = InDegree()
outdeg = OutDegree()

print(f"In-degree: {indeg.calculate(W)}")
print(f"Out-degree: {outdeg.calculate(W)}")
```

Output:
```
In-degree: [2 2 1 1]
Out-degree: [1 2 2 1]
```

#### Exogenous metrics
So far we've seen metrics that are only based on the graph's connectivity matrix. However, there are many scenarios in which the graph nodes & edges have additional attributes that are external to the connectivity matrix. For example, in a graph that represents a social network, each node might have an attribute representing the age of a person. These are called **exogenous attributes**. 

The exogenous attributes are passed to the metric as a collection of external attributes. The order of these attributes should correspond to the node order in the connectivity matrix.

In the following example, we take a graph with 3 nodes, and assign a number to each node. We then wish to sum these attributes across nodes that are connected to each other. This is done using the `NodeAttrSum` metric.

```python
from pyERGM.metrics import NodeAttrSum

W = np.array([
    [0, 1, 0],
    [1, 0, 0],
    [1, 0, 0],
])

# For each of the 3 nodes in W, we assign a number.
# The order of these attributes corresponds to the node order in the connectivity matrix.
external_attributes = [2, 1, 5]

node_attr_metric = NodeAttrSum(external_attributes, is_directed=True)

print(f"Sum of attributes: {node_attr_metric.calculate(W)}")
```

Output:
```
Sum of attributes: [13.]
```

Let's verify this calculation, by observing the attribute sum for every edge - 

* Edge 1 $\rightarrow$ 2 : 2 + 1 = 3
* Edge 2 $\rightarrow$ 1 : 1 + 2 = 3
* Edge 3 $\rightarrow$ 1 : 5 + 2 = 7

which sums up to 13.

## A collection of metrics
It is often the case that an ERGM uses more than a single metric. To facilitate this, pyERGM provides a `MetricsCollection` class that can be used to collect multiple metrics together.

When an ERGM is initialized, it receives a list of metrics. For example - 
    
```python
from pyERGM import ERGM
from pyERGM.metrics import NumberOfEdgesUndirected, NumberOfTrianglesUndirected

num_nodes = 10
metrics = [NumberOfEdgesUndirected(), NumberOfTrianglesUndirected()]
model = ERGM(num_nodes, metrics, is_directed=False)
```

The `MetricsCollection` object is initialized behind the scenes by the ERGM constructor, and is used throughout the model's lifecycle to calculate the statistics vector for the graph.


## Collinearity between metrics
Collinearity is a common issue in regression models, where two or more variables have some form of linear relationship. The degree to which the variables are correlated varies from perfect collinearity, where a pair of variables is perfectly correlated, to weaker forms of collinearity, in which the variables are correlated but not perfectly so. Collinearity can lead to issues in the optimization process, as well as in the interpretation of the model's coefficients.

As an example, let's take an undirected graph with 4 nodes, and calculate two metrics - one that counts the number of edges, and one that counts the degree of every node in the graph.

1. `NumberOfEdgesUndirected`
2. `UndirectedDegree`


```python
from pyERGM.metrics import NumberOfEdgesUndirected, UndirectedDegree

W = np.array([
    [0, 1, 1, 1],
    [1, 0, 1, 0],
    [1, 1, 0, 0],
    [1, 0, 0, 0],
])

num_edges = NumberOfEdgesUndirected()
degrees = UndirectedDegree()

print(f"Number of edges: {num_edges.calculate(W)}")
print(f"Degrees: {degrees.calculate(W)}")
```

Output:
```
Number of edges: 4.0
Degrees: [3 2 2 1]
```

In this example, there exists perfect collinearity between the number of edges and the degrees of the nodes. By definition, in an undirected graph the sum of degrees equals twice the number of edges, deeming one of these regressors to be redundant. This means that any regression model that includes all 5 regressors (the number of edges and the 4 degrees) will have perfect collinearity, which can lead to issues in the optimization process. 

The most straightforward solution is to remove one of the conflicting statistics. pyERGM offers two ways to handle such issues - 

**Automatic removal** - The `MetricsCollection` class provides a tool for automatically detecting and removing collinear statistics. This is the default setting, and can be turned off with the `fix_collinearity=False` flag in the ERGM constructor. (*TODO - elaborate on the algorithm*).

**Manual removal** - As the user building the model, you can manually remove statistics that you know are collinear, in either of the following ways - 

1. <ins>Removing a full metric</ins> - Removing the metric from the list of metrics passed to the ERGM constructor is the most straightforward way to fix collinearity, but it might not always be the best solution. In the example above, removing `UndirectedDegree` loses the per-node degrees, and removing `NumberOfEdgesUndirected` loses a single, easily interpretable parameter, while ignoring a single degree (as described next) keeps both.
2. <ins>Ignoring a specific metric statistic</ins> - The built-in metrics with a statistic per node, per node pair or per type pair (`InDegree`, `OutDegree`, `UndirectedDegree`, `Reciprocity`, `NumberOfEdgesTypesDirected` and `NumberOfEdgesTypesUndirected`) accept an `indices_from_user` argument in their constructor - a list of indices of statistics to ignore. The ignored statistics are excluded once the metric is part of a model (an `ERGM` or a `MetricsCollection`); calling the metric's `calculate` directly still returns all of its statistics.
The order of indices within the metric depends on the metric type - 
    * If the metric statistics depend only on the graph's connectivity matrix (e.g. `UndirectedDegree`), the indices correspond to the original ordering of the nodes in the graph. 
    * In `Reciprocity`, which has a statistic per unordered node pair, the indices follow the order of `np.triu_indices(n, k=1)`, i.e. `(0, 1), (0, 2), ..., (0, n-1), (1, 2), ...`.
    * If the metric statistics depend on exogenous attributes, the indices correspond to the lexicographic ordering of the unique values of the exogenous attributes passed to the metric, i.e. `sorted(set(external_attributes))`.
    In a metric such as `NumberOfEdgesTypesDirected` that creates statistics for type pairs, the ordering is the lexicographic ordering of the cartesian product of the node types. For example if `external_attributes=["A", "A", "B"]`, the metric will produce features for type pairs `["AA", "AB", "BA", "BB"]`, in a lexicographical ordering. In `NumberOfEdgesTypesUndirected` the pairs are unordered, so each pair appears once - `["AA", "AB", "BB"]`.


Let's see how we could have fixed the collinearity issue in the previous example.

**Automatic fixing** - 
```python
from pyERGM import ERGM
from pyERGM.metrics import NumberOfEdgesUndirected, UndirectedDegree

num_edges = NumberOfEdgesUndirected()
degrees = UndirectedDegree()

model = ERGM(4, [num_edges, degrees], is_directed=False, fix_collinearity=True)
```

The collinearity fixer removed the 0-th feature of the `UndirectedDegree` metric (if logging is enabled at the `INFO` level, e.g., with `pyERGM.set_log_level("INFO")`, it logs `Removing the 0 feature of undirected_degree`). We can verify this by running - 

```python
print("Ignored features -")
print(model.get_ignored_features())

print("Remaining features -")
print(tuple(model.get_model_parameters().keys()))
```

with outputs -
```
Ignored features -
('undirected_degree_1',)
Remaining features -
('num_edges_undirected', 'undirected_degree_2', 'undirected_degree_3', 'undirected_degree_4')
```

Note that the names of the features are 1-based (`undirected_degree_1` is the degree of node 0).

**Ignoring the first statistic in** `UndirectedDegree` -
```python
from pyERGM import ERGM
from pyERGM.metrics import NumberOfEdgesUndirected, UndirectedDegree

num_edges = NumberOfEdgesUndirected()
degrees = UndirectedDegree(indices_from_user=[0])

model = ERGM(4, [num_edges, degrees], is_directed=False, fix_collinearity=False)

print(f"Model features: {tuple(model.get_model_parameters().keys())}")
print(f"Model statistics: {model.calculate_statistics(W)}")
```

Output:
```
Model features: ('num_edges_undirected', 'undirected_degree_2', 'undirected_degree_3', 'undirected_degree_4')
Model statistics: [4. 2. 2. 1.]
```
