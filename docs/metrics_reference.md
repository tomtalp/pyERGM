# Metrics Reference

This page provides a quick reference for all available metrics in pyERGM.

In the tables below, `n` is the number of nodes and `k` is the number of distinct node types. Metrics that take
`indices_from_user` drop the statistics at those indices (for example, to avoid collinearity). The Independence column
says whether a metric is edge independent, dyad independent, or neither, which determines the fitting method (see
[Edge and dyad independence](custom_metrics.md#edge-and-dyad-independence)).

## Edge-Based Metrics

| Metric | Directed | Undirected | Statistics | Independence | Description |
|--------|----------|------------|------------|--------------|-------------|
| `NumberOfEdgesDirected` | ✓ | | 1 | Edge | Total count of edges in a directed network |
| `NumberOfEdgesUndirected` | | ✓ | 1 | Edge | Total count of edges in an undirected network |
| `NumberOfTrianglesDirected` | ✓ | | 1 | Neither | Count of directed 3-cycles in a directed network |
| `NumberOfTrianglesUndirected` | | ✓ | 1 | Neither | Count of triangles in an undirected network |

## Degree Metrics

| Metric | Directed | Undirected | Statistics | Independence | Description |
|--------|----------|------------|------------|--------------|-------------|
| `InDegree` | ✓ | | `n` | Edge | In-degree of each node. Accepts `indices_from_user` (node indices) |
| `OutDegree` | ✓ | | `n` | Edge | Out-degree of each node. Accepts `indices_from_user` (node indices) |
| `UndirectedDegree` | | ✓ | `n` | Edge | Degree of each node. Accepts `indices_from_user` (node indices) |

## Reciprocity Metrics

| Metric | Directed | Undirected | Statistics | Independence | Description |
|--------|----------|------------|------------|--------------|-------------|
| `Reciprocity` | ✓ | | `n(n-1)/2` | Dyad | One indicator per node pair `{i, j}` (1 if both `i -> j` and `j -> i` exist), in `np.triu_indices(n, 1)` order. Accepts `indices_from_user` (pair indices in that order) |
| `TotalReciprocity` | ✓ | | 1 | Dyad | Total count of reciprocated node pairs (mutual dyads) |

## Type-Based Metrics

| Metric | Directed | Undirected | Statistics | Independence | Description |
|--------|----------|------------|------------|--------------|-------------|
| `NumberOfEdgesTypesDirected` | ✓ | | `k²` | Edge | Edge counts for each ordered pair of node types. Accepts `indices_from_user` |
| `NumberOfEdgesTypesUndirected` | | ✓ | `k(k+1)/2` | Edge | Edge counts for each unordered pair of node types. Accepts `indices_from_user` |

## Node Attribute Metrics

| Metric | Directed | Undirected | Statistics | Independence | Description |
|--------|----------|------------|------------|--------------|-------------|
| `NodeMatch` | ✓ | ✓ | 1 | Edge | Count of edges whose two endpoints have the same value of a categorical attribute |
| `NodeAttrSum` | ✓ | ✓ | 1 | Edge | Sum over edges `(i, j)` of `attr[i] + attr[j]` |
| `NodeAttrSumOut` | ✓ | | 1 | Edge | Sum over edges `i -> j` of the source's attribute `attr[i]` |
| `NodeAttrSumIn` | ✓ | | 1 | Edge | Sum over edges `i -> j` of the target's attribute `attr[j]` |
| `SumDistancesConnectedNeurons` | ✓ | ✓ | 1 | Edge | Sum of Euclidean distances between connected nodes |

---

For detailed API documentation, see the [API Reference](api/metrics.md).
