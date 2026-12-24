pyERGM offers a simple and straightforward way to create custom metrics. 

Generally speaking, any sort of statistic that can be calculated from a graph can be implemented as a metric.
All you need to do is - 

1. Create a new class that inherits from the `Metric` class
2. Implement a `calculate_for_sample` function that receives a sample of graphs and returns the calculated statistics for each of them.

Once that is done, the metric's `calculate` function (inherited from `Metric`) calculates the statistics of a single graph.

## A first example

Let's begin with a very simple metric, that counts the number of nodes in a directed graph, with in-degree $d \geq \frac{n}{2}$ - 

```python
import numpy as np
from pyERGM.metrics import Metric

class NumberOfBigIndegreeNodes(Metric):
    def __init__(self):
        super().__init__()
        self._is_directed = True
        self._is_edge_independent = False

    def calculate_for_sample(self, networks_sample: np.ndarray):
        # networks_sample has shape (n, n, sample_size)
        n = networks_sample.shape[0]

        indeg = np.sum(networks_sample, axis=0)  # shape (n, sample_size)
        big_indegree_nodes = np.sum(indeg >= n/2, axis=0)  # shape (sample_size,)

        return big_indegree_nodes
``` 

which would then be used as follows - 
    
```python
num_big_indegree_nodes = NumberOfBigIndegreeNodes()

W = np.array([
    [0, 1, 0, 0],
    [1, 0, 0, 1],
    [1, 0, 0, 0],
    [1, 0, 1, 0]
])
num_of_big_indegree_nodes = num_big_indegree_nodes.calculate(W)
print(f"# of nodes with in-degree >= n/2: {num_of_big_indegree_nodes}")
```

Output - 
```
# of nodes with in-degree >= n/2: 1
```

<br>
Let's break down the steps in the above example -

1. We began by creating a new class `NumberOfBigIndegreeNodes` that inherits from the `Metric` class.
2. The `__init__()` function deals with 2 important attributes of the metric - 
    * `self._is_directed = True` indicates that the metric is designed to work with directed graphs.
    * `self._is_edge_independent = False` indicates that the metric is not edge independent: the change in the statistic caused by toggling an edge `i -> j` depends on other edges in the graph (here, on the other edges into `j`). Models using this metric are therefore fit with `MCMLE`. See [Edge and dyad independence](#edge-and-dyad-independence) below.
3. The `calculate_for_sample` function receives a sample of graphs as a numpy array of shape `(n, n, sample_size)`, where `networks_sample[:, :, k]` is the adjacency matrix of the `k`-th graph. It calculates the number of nodes with in-degree greater than or equal to $\frac{n}{2}$ in each graph, and returns a numpy array of shape `(sample_size,)` - one value per graph. pyERGM calls it on whole samples of graphs (e.g., the networks sampled during `MCMLE`), so it is worth computing all graphs at once with numpy operations over the last axis rather than looping over them.
4. The inherited `calculate` function wraps a single adjacency matrix as a sample of size 1, calls `calculate_for_sample`, and returns the single value.

## Supporting multiple statistics
Some metrics return multiple statistics. For example, the `InDegree` metric calculates the indegree of each node in the graph. To support multiple statistics, a metric needs two things -

* `calculate_for_sample` should return a numpy array of shape `(num_statistics, sample_size)` - one row per statistic, one column per graph. For a single graph, `calculate` then returns a vector of length `num_statistics`.
* The metric should implement `_get_total_feature_count()`, which returns how many statistics it calculates. When the metric is part of a model, `self._n_nodes` holds the number of nodes in the graph.

Moreover, metrics with multiple statistics should also support ignoring some of their statistics, which allows pyERGM to exclude them from the model (see the [Introduction to graph metrics](../metrics/) page for more information). Your new metric should allow the user to pass a list of indices to ignore to the metric constructor, and it has to save it as `self._indices_from_user`. When the metric is added to a model, pyERGM turns this list into a boolean mask, `self._indices_to_ignore`, and may add indices to it (e.g., to fix collinearity). `calculate_for_sample` should then pass its result through `self._handle_indices_to_ignore()`, which drops the rows of the ignored statistics.

For example, a metric that calculates the out-degree of each node -

```python
from copy import deepcopy

import numpy as np
from pyERGM.metrics import Metric

class MetricWithMultipleStatistics(Metric):
    def __init__(self, indices_from_user=None):
        super().__init__()
        self._is_directed = True
        self._is_edge_independent = True
        self._indices_from_user = deepcopy(indices_from_user)

    def _get_total_feature_count(self):
        # One statistic per node
        return self._n_nodes

    def calculate_for_sample(self, networks_sample: np.ndarray):
        statistics = np.sum(networks_sample, axis=1)  # shape (n, sample_size)
        return self._handle_indices_to_ignore(statistics)
```

which would then be used as follows -

```python
W = np.array([
    [0, 1, 0, 0],
    [1, 0, 0, 1],
    [1, 0, 0, 0],
    [1, 0, 1, 0]
])

out_degrees = MetricWithMultipleStatistics()
print(f"Out-degrees: {out_degrees.calculate(W)}")
```

Output -
```
Out-degrees: [1 2 1 2]
```

As with the built-in metrics, the indices passed to the constructor take effect once the metric is part of a model.

## Creating exogenous metrics
Metrics that use exogenous variables are based on the same principles as the previous example. The only difference is that the `__init__` method now receives a collection of exogenous variables that will be used in the `calculate_for_sample` function. 

As an example, let's create a directed metric that receives an exogenous type for each node, and counts the number of connections between nodes of the same type - 
(This is for illustration; the built-in `NodeMatch` metric already calculates this statistic.)

```python
import numpy as np
from pyERGM.metrics import Metric

class NumberOfConnectionsBetweenSameType(Metric):
    def __init__(self, exogenous_types):
        super().__init__()
        self._is_directed = True
        self._is_edge_independent = True
        self._exogenous_types = np.asarray(exogenous_types)

    def calculate_for_sample(self, networks_sample: np.ndarray):
        # same_type[i, j] is True if nodes i and j are of the same type
        same_type = self._exogenous_types[:, None] == self._exogenous_types[None, :]

        # For each graph in the sample, count the edges i -> j between nodes of the same type
        num_connections = np.einsum("ijk,ij->k", networks_sample, same_type)

        return num_connections
```

Now let's verify the behavior of the metric - 

```python
W = np.array([
    [0, 1, 0, 0],
    [1, 0, 0, 1],
    [1, 0, 0, 0],
    [1, 0, 1, 0]
])

types = [1, 1, 2, 1]

num_connections_same_type = NumberOfConnectionsBetweenSameType(types)
num_connections = num_connections_same_type.calculate(W)
print(f"# of connections between nodes of the same type: {num_connections}")
```

Output - 
```
# of connections between nodes of the same type: 4
```

There are 3 nodes of the same type (nodes 1, 2, and 4 are all of type `1`), and there are 4 connections between them - 
```
1 --> 2 , 2 --> 1, 2 --> 4, 4 --> 1
```

## Additional settings and configurations
### Naming a metric
A metric should be named in a way that is descriptive of what it calculates. The metric name is used for the names of the model parameters (e.g., the keys returned by `ERGM.get_model_parameters()`). By default, a metric is named after its class name (e.g., `NumberOfBigIndegreeNodes`). A custom name can be set by implementing a `__str__()` function in the metric class. For example, the `NumberOfBigIndegreeNodes` metric could be named as follows - 

```python
class NumberOfBigIndegreeNodes(Metric):
    # __init__ and calculate_for_sample as above

    def __str__(self):
        return "num_big_indegree_nodes"
```

### Edge and dyad independence
Two attributes describe how a metric's statistics depend on the graph, and together they decide how a model is fit when `optimization_scheme` is `AUTO` (the default):

* `self._is_edge_independent` - the change statistic of an edge `i -> j` (the change in the statistic caused by toggling that edge) does not depend on any other edge. *Defaults to `True`*.
* `self._is_dyadic_independent` - the change statistics of the dyad `{i, j}` depend only on the state of that dyad (the edges `i -> j` and `j -> i`), not on edges in other dyads. For example, toggling `i -> j` changes `TotalReciprocity` only if `j -> i` exists, so `TotalReciprocity` is dyad independent but not edge independent. Edge independence implies dyad independence. If left unset, the attribute takes the value of `_is_edge_independent`, so an edge-dependent metric is treated as dyad dependent unless it sets `self._is_dyadic_independent = True`. Setting `_is_edge_independent = True` together with `_is_dyadic_independent = False` raises a `ValueError`.

The optimization scheme is chosen as follows -

* If all metrics are edge independent, the model is fit with `MPLE` (a logistic regression over edges).
* Otherwise, if the graph is directed and all metrics are dyad independent, the model is fit with `MPLE_RECIPROCITY` (a multinomial logistic regression over the 4 states of each dyad).
* Otherwise, the model is fit with `MCMLE`.

In both MPLE cases the pseudo-likelihood equals the likelihood, so the fit is the maximum likelihood estimate. In an undirected graph a dyad is a single edge, so an edge-dependent undirected model is fit with `MCMLE`.

For example, a custom metric counting reciprocated dyads declares itself dyad independent, so a model with it and `NumberOfEdgesDirected` is fit with `MPLE_RECIPROCITY` -

```python
import numpy as np
from pyERGM.metrics import Metric

class MutualDyads(Metric):
    def __init__(self):
        super().__init__()
        self._is_directed = True
        self._is_edge_independent = False
        self._is_dyadic_independent = True

    def calculate_for_sample(self, networks_sample: np.ndarray):
        # networks_sample has shape (n, n, sample_size)
        return np.einsum("ijk,jik->k", networks_sample, networks_sample) / 2
```

### Speeding up metric calculations
TODO

## Testing your metric
It is recommended that you test the behavior of your metric to ensure that it behaves as expected. This can be done by writing simple test functions and running them on a variety of graphs. Some things to consider when testing your metric -

* Does the `calculate` method return the correct results? Does `calculate_for_sample` return, for a sample of graphs stacked along the last axis, the same results as `calculate` on each graph separately?
* Does a metric with multiple statistics implement `_get_total_feature_count()` and correctly handle ignored indices? Namely, does it allow for the exclusion of certain statistics?
* If the metric is edge dependent, does it set `_is_edge_independent = False`? If it is nevertheless dyad independent, does it set `_is_dyadic_independent = True` (allowing `MPLE_RECIPROCITY`), and are its change statistics for a dyad really unaffected by edges in other dyads?

