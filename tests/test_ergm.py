import unittest
from unittest.mock import patch, MagicMock

import numpy as np
from scipy.optimize import minimize, OptimizeResult
from pyERGM.utils import *
from pyERGM.metrics import *
from pyERGM.ergm import ERGM
from pyERGM.datasets import sampson_matrix
from mple_test_utils import ccc
from pyERGM.constants import (
    OptimizationScheme, SamplingMethod, ConvergenceCriterion,
    Reduction, ThetaInitMethod, DyadStateIdx
)
import sys
from scipy.linalg import eigh


class BruteForceERGM(ERGM):
    """
    Exact ERGM implementation via exhaustive enumeration of all networks.

    This class computes ERGM quantities exactly by enumerating all possible networks
    and calculating statistics, weights, and normalization constants. This is only
    tractable for very small networks (≤5 nodes directed, ≤7 nodes undirected).

    Primarily used for testing and validation of approximate methods.

    Parameters
    ----------
    n_nodes : int
        Number of nodes. Must be ≤5 for directed or ≤7 for undirected networks.
    metrics_collection : Collection[Metric]
        Collection of metrics to compute.
    is_directed : bool, optional
        Whether the network is directed. Default is False.
    initial_thetas : dict, optional
        Initial parameter values. If None, randomly initialized.

    Attributes
    ----------
    MAX_NODES_BRUTE_FORCE_DIRECTED : int
        Maximum nodes for directed networks (5).
    MAX_NODES_BRUTE_FORCE_NOT_DIRECTED : int
        Maximum nodes for undirected networks (7).
    """
    # The maximum number of nodes that is allowed for carrying brute force calculations (i.e. iterating the whole space
    # of networks and calculating stuff exactly). This becomes not tractable above this limit.
    MAX_NODES_BRUTE_FORCE_DIRECTED = 5
    MAX_NODES_BRUTE_FORCE_NOT_DIRECTED = 7

    def __init__(
            self,
            n_nodes,
            metrics_collection: Sequence[Metric],
            is_directed=False,
            initial_thetas=None
    ):
        super().__init__(
            n_nodes,
            metrics_collection,
            is_directed,
            initial_thetas=initial_thetas
        )

        if is_directed:
            num_connections = (n_nodes ** 2 - n_nodes)
        else:
            num_connections = (n_nodes ** 2 - n_nodes) // 2

        self._num_nets = 2 ** num_connections

        self._num_features = self._metrics_collection.num_of_features

        all_networks = np.zeros((self._n_nodes, self._n_nodes, self._num_nets))
        for i in range(self._num_nets):
            all_networks[:, :, i] = construct_adj_mat_from_int(i, self._n_nodes, is_directed=is_directed)

        self.all_features_by_all_nets = self._metrics_collection.calculate_sample_statistics(all_networks)
        self._all_weights, self._normalization_factor = self._calc_all_weights()

    def _calc_all_weights(self):
        all_weights = np.exp(np.sum(self._thetas[:, None] * self.all_features_by_all_nets, axis=0))
        normalization_factor = all_weights.sum()
        return all_weights, normalization_factor

    def _validate_net_size(self):
        return (
                (self._is_directed and self._n_nodes <= BruteForceERGM.MAX_NODES_BRUTE_FORCE_DIRECTED)
                or
                (not self._is_directed and self._n_nodes <= BruteForceERGM.MAX_NODES_BRUTE_FORCE_NOT_DIRECTED)
        )

    def calculate_weight(self, W: np.ndarray):
        adj_mat_idx = construct_int_from_adj_mat(W, self._is_directed)
        return self._all_weights[adj_mat_idx]

    def calculate_probability(self, W: np.ndarray):
        return self.calculate_weight(W) / self._normalization_factor

    def generate_networks_for_sample(self, sample_size, sampling_method=SamplingMethod.EXACT):
        if sampling_method != SamplingMethod.EXACT:
            raise ValueError("BruteForceERGM supports only exact sampling (this is its whole purpose)")

        all_nets_probs = self._all_weights / self._normalization_factor
        sampled_idx = np.random.choice(all_nets_probs.size, p=all_nets_probs, size=sample_size)
        return np.stack([construct_adj_mat_from_int(i, self._n_nodes, self._is_directed) for i in sampled_idx], axis=-1)

    def calc_expected_features(self):
        """
        Calculate the expected values of all features under the model.

        Returns
        -------
        np.ndarray
            Expected feature values (sufficient statistics) under the current model.
        """
        all_probs = self._all_weights / self._normalization_factor

        expected_features = self.all_features_by_all_nets @ all_probs
        return expected_features

    def fit(self, observed_networks, gtol=None):
        """
        Fit the model parameters to observed network(s) using exact likelihood.

        Uses scipy.optimize.minimize to maximize the exact log-likelihood by
        enumerating all possible networks.

        Parameters
        ----------
        observed_networks : np.ndarray
            Observed network(s) of shape (n, n) or (n, n, num_networks).
        gtol : float, optional
            Gradient tolerance passed to the optimizer. If None, scipy's default is used.

        Returns
        -------
        OptimizeResult
            Optimization result object from scipy.optimize.minimize.
        """

        def nll(thetas, observed_networks):
            model = BruteForceERGM(self._n_nodes, list(self._metrics_collection.metrics),
                                   initial_thetas={feat_name: thetas[i] for i, feat_name in
                                                   enumerate(self._metrics_collection.get_parameter_names())},
                                   is_directed=self._is_directed)
            log_z = np.log(model._normalization_factor)
            observed_networks_log_weights = np.log(np.array(
                [model.calculate_weight(observed_networks[..., i]) for i in range(observed_networks.shape[2])]))
            return (log_z - observed_networks_log_weights).sum()

        def nll_grad(thetas, observed_networks):
            model = BruteForceERGM(self._n_nodes, list(self._metrics_collection.metrics),
                                   initial_thetas={feat_name: thetas[i] for i, feat_name in
                                                   enumerate(self._metrics_collection.get_parameter_names())},
                                   is_directed=self._is_directed)
            mean_observed_features = model._metrics_collection.calculate_sample_statistics(observed_networks).mean(
                axis=1)
            expected_features = model.calc_expected_features()
            return expected_features - mean_observed_features

        def after_iteration_callback(intermediate_result: OptimizeResult):
            self.optimization_iter += 1
            cur_time = time.time()
            logger.info(f'iteration: {self.optimization_iter}, time from start '
                        f'training: {cur_time - self.optimization_start_time} '
                        f'log likelihood: {-intermediate_result.fun}')

        if observed_networks.ndim == 2:
            observed_networks = observed_networks[..., np.newaxis]

        self.optimization_iter = 0
        logger.info("BruteForceERGM optimization started")
        self.optimization_start_time = time.time()
        options = None if gtol is None else {"gtol": gtol}
        res = minimize(nll, self._thetas, args=(observed_networks,), jac=nll_grad, callback=after_iteration_callback,
                       options=options)
        self._thetas = res.x
        self._all_weights, self._normalization_factor = self._calc_all_weights()
        return res


class TestERGM(unittest.TestCase):
    def setUp(self):
        self.metrics = [NumberOfEdgesUndirected(), NumberOfTrianglesUndirected()]
        self.n_nodes = 3

        self.thetas = {str(m): 1 for m in self.metrics}

    def test_distributed_edge_dependent_raises(self):
        """Test that distributed mode raises error for edge-dependent models"""

        with self.assertRaises(ValueError):
            ERGM(
                self.n_nodes,
                [NumberOfEdgesDirected(), Reciprocity()],
                is_directed=True,
                is_distributed_optimization=True
            )

    def test_benchmark_er_convergence(self, n=5, p=0.1, is_directed=False):
        set_seed(9873645)
        print(f"Running an ERGM bruteforce fit with {n} nodes, p={p}, directed={is_directed}")
        num_pos_connect = n * (n - 1)

        if not is_directed:
            num_pos_connect //= 2

        ground_truth_num_edges = round(num_pos_connect * p)
        ground_truth_p = ground_truth_num_edges / num_pos_connect
        ground_truth_theta = np.array([np.log(ground_truth_p / (1 - ground_truth_p))])

        adj_mat_no_diag = np.zeros(num_pos_connect)
        on_indices = np.random.choice(num_pos_connect, size=ground_truth_num_edges, replace=False).astype(int)
        adj_mat_no_diag[on_indices] = 1
        adj_mat = np.zeros((n, n))

        if not is_directed:
            upper_triangle_indices = np.triu_indices(n, k=1)
            adj_mat[upper_triangle_indices] = adj_mat_no_diag
            lower_triangle_indices_aligned = (upper_triangle_indices[1], upper_triangle_indices[0])
            adj_mat[lower_triangle_indices_aligned] = adj_mat_no_diag
        else:
            adj_mat[~np.eye(n, dtype=bool)] = adj_mat_no_diag

        number_of_edges_metric = NumberOfEdgesDirected() if is_directed else NumberOfEdgesUndirected()
        model = BruteForceERGM(n, [number_of_edges_metric], is_directed=is_directed)
        model.fit(adj_mat)

        print(f"ground truth theta: {ground_truth_theta}")
        print(f"fit theta: {model._thetas}")

        for t_model, t_ground_truth in zip(model._thetas, ground_truth_theta):
            self.assertAlmostEqual(t_model, t_ground_truth, places=5)

        non_synapses_indices = np.where(adj_mat_no_diag == 0)[0]
        prediction = ground_truth_p * np.ones(adj_mat_no_diag.size)
        prediction[non_synapses_indices] = 1 - ground_truth_p
        true_log_like = np.log(prediction).sum()
        print(f"true log likelihood: {true_log_like}")

        number_of_edges_metric = NumberOfEdgesDirected() if is_directed else NumberOfEdgesUndirected()
        model_with_true_theta = BruteForceERGM(n, [number_of_edges_metric],
                                               initial_thetas={str(number_of_edges_metric): ground_truth_theta[0]},
                                               is_directed=is_directed)

        ground_truth_model_log_like = np.log(model_with_true_theta.calculate_weight(adj_mat)) - np.log(
            model_with_true_theta._normalization_factor)

        print(f"model with true theta log like: {ground_truth_model_log_like}")
        print(f"normalization factor: {model_with_true_theta._normalization_factor}")

    def test_fit_small_ER_network(self):
        set_seed(14976)
        n = 4
        p = 0.25
        for is_directed in [True, False]:

            num_pos_connect = n * (n - 1)
            if not is_directed:
                num_pos_connect //= 2

            ground_truth_num_edges = round(num_pos_connect * p)
            ground_truth_p = ground_truth_num_edges / num_pos_connect
            ground_truth_theta = np.log(ground_truth_p / (1 - ground_truth_p))

            adj_mat_no_diag = np.zeros(num_pos_connect)
            on_indices = np.random.choice(num_pos_connect, size=ground_truth_num_edges, replace=False).astype(int)
            adj_mat_no_diag[on_indices] = 1
            adj_mat = np.zeros((n, n))

            if not is_directed:
                upper_triangle_indices = np.triu_indices(n, k=1)
                adj_mat[upper_triangle_indices] = adj_mat_no_diag
                lower_triangle_indices_aligned = (upper_triangle_indices[1], upper_triangle_indices[0])
                adj_mat[lower_triangle_indices_aligned] = adj_mat_no_diag
            else:
                adj_mat[~np.eye(n, dtype=bool)] = adj_mat_no_diag

            W = adj_mat

            ergm = ERGM(n,
                        [NumberOfEdgesDirected() if is_directed else NumberOfEdgesUndirected()],
                        is_directed=is_directed,
                        )

            ergm.fit(W, lr=0.01, opt_steps=300, sliding_grad_window_k=10, mcmc_sample_size=200,
                     mcmc_steps_per_sample=10)

            fit_theta = ergm._thetas[0]
            self.assertAlmostEqual(fit_theta, ground_truth_theta, places=5)

    def test_MPLE(self):
        n = 4

        M1 = np.array([
            [0, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 1, 0]
        ])

        types = ["A", "A", "B", "B"]
        metrics = [NumberOfEdgesTypesDirected(types)]
        model = ERGM(n, metrics, is_directed=True)
        result = model.fit(M1)

        self.assertTrue(result.success)

        inferred_probas_per_type_pairs = list(np.exp(model._thetas) / (1 + np.exp(model._thetas)))

        real_densities_per_type = get_edge_density_per_type_pairs(M1, types)
        real_densities_per_type = list(real_densities_per_type.values())

        for inferred_proba, real_density in zip(inferred_probas_per_type_pairs, real_densities_per_type):
            self.assertAlmostEqual(inferred_proba, real_density, places=7)

    def test_MPLE_convergence_with_auto_LR_decay(self):
        n = 4

        M1 = np.array([
            [0, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 1, 0]
        ])

        types = ["A", "A", "B", "B"]
        metrics = [NumberOfEdgesTypesDirected(types)]
        model = ERGM(n, metrics, is_directed=True)
        model.fit(M1)

        inferred_probas_per_type_pairs = list(np.exp(model._thetas) / (1 + np.exp(model._thetas)))

        real_densities_per_type = get_edge_density_per_type_pairs(M1, types)
        real_densities_per_type = list(real_densities_per_type.values())

        for inferred_proba, real_density in zip(inferred_probas_per_type_pairs, real_densities_per_type):
            self.assertAlmostEqual(inferred_proba, real_density, places=4)

    def test_sampson_MCMLE(self):
        set_seed(1234)
        metrics = [NumberOfEdgesDirected(), OutDegree(), InDegree(), TotalReciprocity()]
        n_nodes = sampson_matrix.shape[0]

        mcmle_model = ERGM(n_nodes, metrics, is_directed=True)

        convergence_result = mcmle_model.fit(sampson_matrix,
                                             opt_steps=10,
                                             lr=1,
                                             convergence_criterion=ConvergenceCriterion.MODEL_BOOTSTRAP,
                                             mcmc_burn_in=0,
                                             mcmc_steps_per_sample=n_nodes ** 2,
                                             mcmc_sample_size=1000,
                                             num_model_sub_samples=10,
                                             model_subsample_size=1000,
                                             bootstrap_convergence_confidence=0.95,
                                             bootstrap_convergence_num_stds_away_thr=1,
                                             optimization_scheme=OptimizationScheme.MCMLE
                                             )

        model_thethas = mcmle_model._thetas

        expected_values = {"edges": -1.1761, "sender2": -0.2945, "sender3": 1.4141, "sender4": 0.3662,
                           "sender5": 0.1315,
                           "sender6": 1.2148, "sender7": 0.6055,
                           "sender8": 1.3609, "sender9": 0.6402, "sender10": 2.0639, "sender11": 1.4355,
                           "sender12": -0.1681,
                           "sender13": -0.2322, "sender14": 0.5841, "sender15": 1.8600,
                           "sender16": 1.4317, "sender17": 1.2211, "sender18": 1.8724, "receiver2": -0.1522,
                           "receiver3": -3.0453,
                           "receiver4": -1.7596, "receiver5": -0.8198, "receiver6": -3.3922,
                           "receiver7": -1.6074, "receiver8": -2.2656, "receiver9": -2.2069, "receiver10": -3.9189,
                           "receiver11": -3.0257, "receiver12": -0.9457, "receiver13": -1.4749, "receiver14": -1.5950,
                           "receiver15": -3.3147, "receiver16": -3.0567, "receiver17": -3.4436, "receiver18": -3.3239,
                           "mutual": 3.6918
                           }
        expected_thetas = np.array(list(expected_values.values()))

        thetas_ccc = ccc(model_thethas, expected_thetas)
        self.assertTrue(thetas_ccc > 0.99)
        self.assertTrue(convergence_result.success)

    def test_assigning_model_initial_thetas(self):
        n_nodes = 5
        metrics_1 = [NumberOfEdgesDirected(), NodeAttrSum(np.arange(1, n_nodes + 1), is_directed=True, name="linear"),
                     NodeAttrSum(np.arange(1, n_nodes + 1) ** 2, is_directed=True, name="quadratic"),
                     NumberOfEdgesTypesDirected(['A', 'B', 'A', 'A', 'B'], name="Attributes1"),
                     NumberOfEdgesTypesDirected(['A', 'B', 'D', 'C', 'B'], name="Attributes2")]
        model_1 = ERGM(n_nodes=n_nodes, metrics_collection=metrics_1, is_directed=True)
        model_1._metrics_collection.get_parameter_names()

        model_1_params = model_1.get_model_parameters()

        # Note: NumberOfEdgesTypesDirected must use the same attribute arrays to produce matching parameter names
        metrics_2 = [NumberOfEdgesDirected(),
                     NodeAttrSum(np.arange(n_nodes + 1, 1, -1), is_directed=True, name="linear"),
                     NodeAttrSum(6 * np.arange(1, n_nodes + 1), is_directed=True, name="quadratic"),
                     NumberOfEdgesTypesDirected(['B', 'B', 'B', 'A', 'A'], name="Attributes1"),
                     NumberOfEdgesTypesDirected(['B', 'A', 'D', 'B', 'C'], name="Attributes2")]

        model_2 = ERGM(n_nodes=n_nodes, metrics_collection=metrics_2, is_directed=True, initial_thetas=model_1_params)

        self.assertTrue(model_2.get_model_parameters() == model_1_params)

    def test_initial_thetas_with_unnamed_duplicates_raises_error(self):
        """Test that using initial_thetas with unnamed duplicate metrics raises an error."""
        n_nodes = 5
        W = np.array([[0, 0, 1, 1, 0],
                      [1, 0, 0, 0, 1],
                      [0, 0, 0, 0, 1],
                      [0, 1, 0, 0, 0],
                      [0, 1, 0, 1, 0]])

        # Model with named metrics (should work)
        metrics_named = [NumberOfEdgesDirected(),
                         NodeAttrSum(np.arange(1, n_nodes + 1), is_directed=True, name="linear"),
                         NodeAttrSum(np.arange(1, n_nodes + 1) ** 2, is_directed=True, name="quadratic")]
        model_named = ERGM(n_nodes=n_nodes, metrics_collection=metrics_named, is_directed=True)
        model_named.fit(W)
        named_params = model_named.get_model_parameters()

        # Model with unnamed duplicate metrics should raise error when using initial_thetas
        metrics_unnamed = [NumberOfEdgesDirected(),
                           NodeAttrSum(np.arange(1, n_nodes + 1), is_directed=True),
                           NodeAttrSum(np.arange(1, n_nodes + 1) ** 2, is_directed=True)]

        with self.assertRaises(ValueError) as context:
            ERGM(n_nodes=n_nodes, metrics_collection=metrics_unnamed, is_directed=True, initial_thetas=named_params)

        self.assertIn(
            "Cannot set parameters from a dictionary when the model contains unnamed duplicate metrics",
            str(context.exception)
        )
        self.assertIn("NodeAttrSum", str(context.exception))

    def test_calculate_prediction(self):
        n_nodes = 4
        W = np.array([[0, 1, 0, 1],
                      [0, 0, 1, 1],
                      [1, 0, 0, 0],
                      [0, 0, 1, 0]])

        metrics = [NumberOfEdgesDirected()]
        model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        model.fit(W)

        model_2 = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True,
                       initial_thetas=model.get_model_parameters())
        model_2_av_mat = model_2.get_mple_prediction(W)
        expected_model_2_av_mat = 0.5 * np.ones((n_nodes, n_nodes))
        expected_model_2_av_mat[np.diag_indices(n_nodes)] = 0
        self.assertTrue(np.abs(model_2_av_mat - expected_model_2_av_mat).max() < 1e-10)

    def test_sampson_MPLE_RECIPROCITY(self):
        set_seed(8765)

        metrics = [NumberOfEdgesDirected(), OutDegree(), InDegree(), TotalReciprocity()]
        n_nodes = sampson_matrix.shape[0]

        mcmle_model = ERGM(n_nodes, metrics, is_directed=True)

        convergence_result = mcmle_model.fit(sampson_matrix,
                                             opt_steps=10,
                                             lr=1,
                                             convergence_criterion=ConvergenceCriterion.MODEL_BOOTSTRAP,
                                             mcmc_burn_in=0,
                                             mcmc_steps_per_sample=n_nodes ** 2,
                                             mcmc_sample_size=1000,
                                             num_model_sub_samples=10,
                                             model_subsample_size=1000,
                                             bootstrap_convergence_confidence=0.95,
                                             bootstrap_convergence_num_stds_away_thr=1,
                                             optimization_scheme=OptimizationScheme.MPLE_RECIPROCITY
                                             )

        model_thethas = mcmle_model._thetas

        expected_values = {"edges": -1.1761, "sender2": -0.2945, "sender3": 1.4141, "sender4": 0.3662,
                           "sender5": 0.1315,
                           "sender6": 1.2148, "sender7": 0.6055,
                           "sender8": 1.3609, "sender9": 0.6402, "sender10": 2.0639, "sender11": 1.4355,
                           "sender12": -0.1681,
                           "sender13": -0.2322, "sender14": 0.5841, "sender15": 1.8600,
                           "sender16": 1.4317, "sender17": 1.2211, "sender18": 1.8724, "receiver2": -0.1522,
                           "receiver3": -3.0453,
                           "receiver4": -1.7596, "receiver5": -0.8198, "receiver6": -3.3922,
                           "receiver7": -1.6074, "receiver8": -2.2656, "receiver9": -2.2069, "receiver10": -3.9189,
                           "receiver11": -3.0257, "receiver12": -0.9457, "receiver13": -1.4749, "receiver14": -1.5950,
                           "receiver15": -3.3147, "receiver16": -3.0567, "receiver17": -3.4436, "receiver18": -3.3239,
                           "mutual": 3.6918
                           }
        expected_thetas = np.array(list(expected_values.values()))

        thetas_ccc = ccc(model_thethas, expected_thetas)
        self.assertTrue(thetas_ccc > 0.99)
        self.assertTrue(convergence_result.success)

    def test_mple_reciprocity_sampling(self):
        set_seed(8765)
        metrics = [NumberOfEdgesDirected(), OutDegree(), InDegree(), TotalReciprocity()]
        n_nodes = sampson_matrix.shape[0]

        mcmle_model = ERGM(n_nodes, metrics, is_directed=True)

        convergence_result = mcmle_model.fit(sampson_matrix,
                                             optimization_scheme=OptimizationScheme.MPLE_RECIPROCITY
                                             )

        sample_size = 10
        sampled_networks = mcmle_model.generate_networks_for_sample(sampling_method=SamplingMethod.EXACT,
                                                                    sample_size=sample_size)

        self.assertEqual(sampled_networks.shape, (n_nodes, n_nodes, sample_size))
        self.assertEqual(convergence_result.success, True)

    def test_model_initialization_from_existing_params(self):
        set_seed(1234)
        metrics = [NumberOfEdgesDirected(), OutDegree(), InDegree(), TotalReciprocity()]
        n_nodes = sampson_matrix.shape[0]

        mcmle_model = ERGM(n_nodes, metrics, is_directed=True)

        model_params = mcmle_model.get_model_parameters()

        new_model = ERGM(n_nodes, metrics, is_directed=True, initial_thetas=model_params)

        # If there's a problem with copying the parameters, this will throw an error.
        new_model.generate_networks_for_sample(sample_size=10)

    def test_likelihood_calculations(self):
        set_seed(1234)

        # Independent model
        metrics = [NumberOfEdgesDirected()]
        observed_net = np.array([
            [0, 1, 1, 1],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0]
        ])
        observed_p = observed_net.sum() / (observed_net.size - observed_net.shape[0])

        expected_theta = np.log(observed_p / (1 - observed_p))  # log odds ratio for p

        model = ERGM(n_nodes=4, metrics_collection=metrics, is_directed=True)
        result = model.fit(observed_net)
        self.assertTrue(result.success)

        np.testing.assert_allclose(model._thetas, expected_theta, rtol=0, atol=1e-7)

        network_for_likelihood = np.array([
            [0, 1, 1, 1],
            [1, 0, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0]
        ])

        expected_individual_likes = np.zeros(network_for_likelihood.shape)
        expected_individual_likes[network_for_likelihood == 1] = observed_p
        expected_individual_likes[network_for_likelihood == 0] = 1 - observed_p
        expected_individual_likes[np.diag_indices(network_for_likelihood.shape[0])] = 1

        all_edges_likes = model.calc_model_log_likelihood(network_for_likelihood, reduction=Reduction.NONE)
        np.testing.assert_allclose(all_edges_likes, np.log(expected_individual_likes), rtol=0, atol=1e-7)

        log_like_sum = model.calc_model_log_likelihood(network_for_likelihood, reduction=Reduction.SUM, log_base=10)
        np.testing.assert_allclose(log_like_sum, np.log10(expected_individual_likes).sum(), rtol=0, atol=1e-7)

        # Model with reciprocity
        metrics = [TotalReciprocity()]
        observed_net = np.array([
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0]
        ])
        observed_reciprocity_p = (observed_net * observed_net.T).sum() / (observed_net.size - observed_net.shape[0])
        # The other three dyad states are equally likely, so P(mutual) = e^theta / (3 + e^theta) = observed_reciprocity_p.
        expected_theta = np.log(3 * observed_reciprocity_p / (1 - observed_reciprocity_p))

        model = ERGM(n_nodes=4, metrics_collection=metrics, is_directed=True)

        result = model.fit(observed_net)
        self.assertTrue(result.success)

        np.testing.assert_allclose(model._thetas, expected_theta, rtol=0, atol=1e-7)

        network_for_likelihood = np.array([
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0]
        ])

        dyad_states_for_likelihood = convert_connectivity_to_dyad_states(network_for_likelihood)
        reciprocal_dyads_indices = np.where(dyad_states_for_likelihood[:, DyadStateIdx.RECIPROCAL_IDX.value] == 1)[0]

        all_dyad_likes = model.calc_model_log_likelihood(network_for_likelihood, reduction=Reduction.NONE)
        np.testing.assert_allclose(all_dyad_likes[reciprocal_dyads_indices], np.log(observed_reciprocity_p),
                                   rtol=0, atol=1e-7)

        brute_force_ergm = BruteForceERGM(n_nodes=4, metrics_collection=metrics, is_directed=True,
                                          initial_thetas=model.get_model_parameters())
        true_likelihood_net_for_like = brute_force_ergm.calculate_probability(network_for_likelihood)
        calculated_likelihood = np.exp(model.calc_model_log_likelihood(network_for_likelihood, reduction=Reduction.SUM))
        # Measured relative disagreement: 1e-15 (the model is dyad-independent, so MPLE is exact).
        np.testing.assert_allclose(true_likelihood_net_for_like, calculated_likelihood, rtol=1e-10)

    def test_mple_multiple_observed_networks(self):
        set_seed(9876)
        metrics = [NumberOfEdgesDirected(), OutDegree()]
        n_nodes = 4
        base_brute_force_model = BruteForceERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        sample_size = 100
        sample = base_brute_force_model.generate_networks_for_sample(sample_size=sample_size)
        reference_brute_force_model = BruteForceERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        reference_result = reference_brute_force_model.fit(sample, gtol=1e-12)

        tested_model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        tested_model.fit(sample)

        self.assertLess(np.abs(reference_result.jac).max(), 1e-8)
        np.testing.assert_allclose(tested_model._thetas, reference_brute_force_model._thetas, rtol=0, atol=2e-6)

    def test_mple_reciprocity_multiple_observed_networks(self):
        set_seed(347865)
        metrics = [NumberOfEdgesDirected(), TotalReciprocity()]
        n_nodes = 4
        sample_size = 100
        base_brute_force_model = BruteForceERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        sample = base_brute_force_model.generate_networks_for_sample(sample_size=sample_size)
        reference_brute_force_model = BruteForceERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        reference_result = reference_brute_force_model.fit(sample, gtol=1e-12)
        tested_model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        tested_model.fit(sample)

        self.assertLess(np.abs(reference_result.jac).max(), 1e-8)
        np.testing.assert_allclose(tested_model._thetas, reference_brute_force_model._thetas, rtol=0, atol=1e-6)

    def test_get_mple_reciprocity_prediction(self):
        set_seed(348976)
        metrics = [NumberOfEdgesDirected(), TotalReciprocity()]
        n_nodes = 15
        net = generate_binomial_tensor(net_size=n_nodes, num_samples=1)
        train_model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        train_model.fit(net)
        test_model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True,
                          initial_thetas=train_model.get_model_parameters())
        self.assertTrue(np.all(
            np.abs(test_model.get_mple_reciprocity_prediction() - train_model._exact_dyadic_distributions) < 1e-10))

    def test_reciprocity_with_collinear_total_reciprocity(self):
        set_seed(8723)
        n_nodes = 6
        # TotalReciprocity is the sum of Reciprocity, so the collinearity fixer drops one Reciprocity statistic.
        model = ERGM(n_nodes, [NumberOfEdgesDirected(), Reciprocity(), TotalReciprocity()], is_directed=True)
        ignored = model.get_ignored_features()
        self.assertEqual(len(ignored), 1)
        self.assertTrue(ignored[0].startswith(f"{Reciprocity()}_"))

        net = generate_binomial_tensor(n_nodes, 1)
        self.assertEqual(model.calculate_statistics(net[..., 0]).shape, (model._metrics_collection.num_of_features,))
        self.assertTrue(model.fit(net).success)

    def _assert_log_likelihoods_match(self, make_tested_model, reference_model, network):
        for reduction in (Reduction.SUM, Reduction.NONE):
            with self.subTest(reduction=reduction):
                # A fresh tested model per reduction: the first likelihood call caches the edge probabilities.
                # Same thetas and regressors on both sides. Measured relative disagreement: 0 (bit-identical).
                np.testing.assert_allclose(
                    make_tested_model().calc_model_log_likelihood(network, reduction=reduction),
                    reference_model.calc_model_log_likelihood(network, reduction=reduction),
                    rtol=1e-12,
                )

    def test_log_likelihood_with_initial_thetas_matches_fitted_model(self):
        """A model given a fitted model's thetas via initial_thetas has the fitted model's log-likelihood."""
        set_seed(4321)
        n_nodes = 30
        directed_nets = [generate_erdos_renyi_matrix(n_nodes, 0.2, True) for _ in range(2)]
        undirected_nets = [generate_erdos_renyi_matrix(n_nodes, 0.2, False) for _ in range(2)]
        mask = np.random.rand(n_nodes, n_nodes) < 0.7
        mask[np.diag_indices(n_nodes)] = False

        cases = {
            "edges_directed": (lambda: [NumberOfEdgesDirected()], True, None, directed_nets),
            "edges_undirected": (lambda: [NumberOfEdgesUndirected()], False, None, undirected_nets),
            "edges_directed_masked": (lambda: [NumberOfEdgesDirected()], True, mask, directed_nets),
            "edges_reciprocity": (lambda: [NumberOfEdgesDirected(), TotalReciprocity()], True, None, directed_nets),
        }
        for case_name, (make_metrics, is_directed, case_mask, (train_net, eval_net)) in cases.items():
            with self.subTest(case=case_name):
                fitted_model = ERGM(n_nodes, make_metrics(), is_directed=is_directed, mask=case_mask)
                fitted_model.fit(train_net)
                self._assert_log_likelihoods_match(
                    lambda: ERGM(n_nodes, make_metrics(), is_directed=is_directed, mask=case_mask,
                                 initial_thetas=fitted_model.get_model_parameters()),
                    fitted_model,
                    eval_net,
                )

    def test_log_likelihood_after_forced_mple_reciprocity_fit_of_independent_model(self):
        """
        The log-likelihood of an edge-independent model is the same whether or not its edge probabilities are cached.

        Fitting such a model with MPLE caches its edge probabilities, but forcing MPLE_RECIPROCITY on it doesn't, so
        calc_model_log_likelihood has to calculate them. The reference model has the same thetas, and caches the edge
        probabilities before the likelihood is calculated (by calling get_mple_prediction).
        """
        set_seed(4321)
        n_nodes = 30
        train_net, eval_net = (generate_erdos_renyi_matrix(n_nodes, 0.2, True) for _ in range(2))

        def fit_forced_model():
            forced_model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True)
            forced_model.fit(train_net, optimization_scheme=OptimizationScheme.MPLE_RECIPROCITY)
            return forced_model

        reference_model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True,
                               initial_thetas=fit_forced_model().get_model_parameters())
        reference_model.get_mple_prediction()
        self._assert_log_likelihoods_match(fit_forced_model, reference_model, eval_net)

    def test_refit_discards_stored_predictions(self):
        """A model refit on another network predicts like a model that was fit only on that network."""
        set_seed(4321)
        n_nodes = 10
        first_net, second_net = (generate_erdos_renyi_matrix(n_nodes, p, True) for p in (0.2, 0.7))
        # Each model is refit with a scheme that doesn't store the predictions its first fit stored.
        cases = [
            ([NumberOfEdgesDirected()], OptimizationScheme.MPLE_RECIPROCITY, ERGM.get_mple_prediction),
            ([NumberOfEdgesDirected(), TotalReciprocity()], OptimizationScheme.MPLE,
             ERGM.get_mple_reciprocity_prediction),
        ]
        for metrics, refit_scheme, predict in cases:
            with self.subTest(refit_scheme=refit_scheme):
                refit_model, reference_model = (ERGM(n_nodes, metrics, is_directed=True) for _ in range(2))
                refit_model.fit(first_net)
                refit_model.fit(second_net, optimization_scheme=refit_scheme)
                reference_model.fit(second_net, optimization_scheme=refit_scheme)

                np.testing.assert_array_equal(predict(refit_model), predict(reference_model))
                self.assertEqual(refit_model.calc_model_log_likelihood(second_net),
                                 reference_model.calc_model_log_likelihood(second_net))

    def test_predictions_after_forced_mcmle_fit_match_fitted_thetas(self):
        """The predictions of an edge-independent model fit with MCMLE are those of its final thetas."""
        set_seed(4321)
        n_nodes = 10
        network = generate_erdos_renyi_matrix(n_nodes, 0.3, True)
        fitted_model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True)
        fitted_model.fit(network, optimization_scheme=OptimizationScheme.MCMLE,
                         theta_init_method=ThetaInitMethod.USE_EXISTING, opt_steps=5)
        reference_model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True,
                               initial_thetas=fitted_model.get_model_parameters())
        np.testing.assert_array_equal(fitted_model.get_mple_prediction(), reference_model.get_mple_prediction())

    def test_mcmle_multiple_observed_networks(self):
        set_seed(7653467)
        metrics = [NumberOfEdgesDirected(), InDegree(), TotalReciprocity()]
        n_nodes = 10
        sample_size = 1000
        base_model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        sample = base_model.generate_networks_for_sample(sample_size=sample_size, burn_in=10000)
        tested_model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)
        tested_model.fit(
            sample,
            optimization_scheme=OptimizationScheme.MCMLE,
            theta_init_method=ThetaInitMethod.USE_EXISTING,
            lr=0.1,
            mcmc_sample_size=n_nodes ** 3,
            mcmc_steps_per_sample=n_nodes ** 2,
            bootstrap_convergence_confidence=0.99,
            bootstrap_convergence_num_stds_away_thr=0.75,
        )

        thetas_ccc = ccc(base_model._thetas, tested_model._thetas)
        self.assertTrue(thetas_ccc > 0.96)

    def test_directed_undirected_sample_from_probas(self):
        set_seed(123)
        probability_matrix = np.array([
            [0, 0.5, 0.5, 0.5],
            [0.5, 0, 0.5, 0.5],
            [0.5, 0.5, 0, 0.5],
            [0.5, 0.5, 0.5, 0]
        ])
        n_nodes = probability_matrix.shape[0]

        sample_size = 5
        is_directed = True
        sample = sample_from_independent_probabilities_matrix(probability_matrix, sample_size, is_directed)
        self.assertEqual(sample.shape, (n_nodes, n_nodes, sample_size))
        self.assertTrue(np.all(np.diagonal(sample, axis1=0, axis2=1) == 0))

        sample_size = 1
        is_directed = False
        sample = sample_from_independent_probabilities_matrix(probability_matrix, sample_size, is_directed)

        W = sample[:, :, 0]
        self.assertTrue(np.all(W == W.T))
        self.assertTrue(np.all(W[np.diag_indices(n_nodes)] == 0))

    def test_e_2_e_training_with_mask_directed(self):
        set_seed(348976)
        n = 20
        data = generate_binomial_tensor(net_size=n, num_samples=3, p=0.1)
        types = np.random.choice([1, 2, 3], size=n)
        positions = np.random.rand(n * 3).reshape(n, 3)
        metrics_to_mask = [
            NumberOfEdgesDirected(),
            NumberOfEdgesTypesDirected(types),
            SumDistancesConnectedNeurons(positions, is_directed=True),
        ]

        num_nodes_to_mask = 5
        mask = np.zeros((n, n))
        mask[:-num_nodes_to_mask, :-num_nodes_to_mask] = 1
        mask[np.diag_indices(n)] = 0
        mask = mask.astype(bool)

        masked_model = ERGM(n_nodes=n, metrics_collection=metrics_to_mask, is_directed=True, mask=mask)
        result = masked_model.fit(data)
        self.assertTrue(result.success)
        self.assertTrue(
            np.all(
                flatten_square_matrix_to_edge_list(np.isnan(masked_model._exact_average_mat), True) ==
                flatten_square_matrix_to_edge_list(~mask, True)
            )
        )

        metrics_no_mask = [
            NumberOfEdgesDirected(),
            NumberOfEdgesTypesDirected(types[:-num_nodes_to_mask]),
            SumDistancesConnectedNeurons(positions[:-num_nodes_to_mask], is_directed=True),
        ]
        normal_model = ERGM(n_nodes=n - num_nodes_to_mask, metrics_collection=metrics_no_mask, is_directed=True)
        result = normal_model.fit(data[:-num_nodes_to_mask, :-num_nodes_to_mask, ...])
        self.assertTrue(result.success)

        thetas_ccc = ccc(normal_model._thetas, masked_model._thetas)
        self.assertTrue(thetas_ccc > 0.99)

    def test_e_2_e_training_with_mask_undirected(self):
        set_seed(389476)
        n = 20
        data = generate_binomial_tensor(net_size=n, num_samples=3, p=0.1, is_directed=False)
        types = np.random.choice([1, 2, 3], size=n)
        positions = np.random.rand(n * 3).reshape(n, 3)
        metrics_to_mask = [
            NumberOfEdgesUndirected(),
            NumberOfEdgesTypesUndirected(types),
            SumDistancesConnectedNeurons(positions, is_directed=False),
        ]

        num_nodes_to_mask = 5
        mask = np.zeros((n, n))
        mask[:-num_nodes_to_mask, :-num_nodes_to_mask] = 1
        mask[np.diag_indices(n)] = 0
        mask = mask.astype(bool)

        masked_model = ERGM(n_nodes=n, metrics_collection=metrics_to_mask, is_directed=False, mask=mask)
        result = masked_model.fit(data)
        self.assertTrue(result.success)
        self.assertTrue(
            np.all(
                flatten_square_matrix_to_edge_list(np.isnan(masked_model._exact_average_mat), False) ==
                flatten_square_matrix_to_edge_list(~mask, False)
            )
        )

        metrics_no_mask = [
            NumberOfEdgesUndirected(),
            NumberOfEdgesTypesUndirected(types[:-num_nodes_to_mask]),
            SumDistancesConnectedNeurons(positions[:-num_nodes_to_mask], is_directed=False),
        ]
        normal_model = ERGM(n_nodes=n - num_nodes_to_mask, metrics_collection=metrics_no_mask, is_directed=False)
        result = normal_model.fit(data[:-num_nodes_to_mask, :-num_nodes_to_mask, ...])
        self.assertTrue(result.success)

        thetas_ccc = ccc(normal_model._thetas, masked_model._thetas)
        self.assertTrue(thetas_ccc > 0.99)

    def test_edge_weights_mask_equivalence_directed(self):
        """
        A masked model with independent metrics should produce the same thetas as an unmasked model
        with weights=0 for masked edges and weights=1 for unmasked edges.
        This works because independent metrics' change scores are purely determined by node attributes
        (not network state), so the Xs rows are identical whether computed over the masked or full network.

        Tests multiple independent metrics with random exogenous attributes and a random mask.
        """
        set_seed(123456)
        n = 20
        data = generate_binomial_tensor(net_size=n, num_samples=3, p=0.3)
        types = np.random.choice(['A', 'B', 'C'], size=n)
        positions = np.random.rand(n, 2)

        # Random mask
        mask = (np.random.rand(n, n) > 0.3).astype(bool)
        mask[np.diag_indices(n)] = False

        # Masked model with multiple independent metrics
        metrics_masked = [
            NumberOfEdgesDirected(),
            NumberOfEdgesTypesDirected(types),
            SumDistancesConnectedNeurons(positions, is_directed=True),
        ]
        masked_model = ERGM(n_nodes=n, metrics_collection=metrics_masked, is_directed=True, mask=mask)
        result_masked = masked_model.fit(data)
        self.assertTrue(result_masked.success)

        # Weighted model (no mask, but weights=0 where mask=False, weights=1 where mask=True)
        weights = mask.astype(float)
        metrics_weighted = [
            NumberOfEdgesDirected(),
            NumberOfEdgesTypesDirected(types),
            SumDistancesConnectedNeurons(positions, is_directed=True),
        ]
        weighted_model = ERGM(n_nodes=n, metrics_collection=metrics_weighted, is_directed=True)
        result_weighted = weighted_model.fit(data, edge_weights=weights)
        self.assertTrue(result_weighted.success)

        np.testing.assert_allclose(masked_model._thetas, weighted_model._thetas, rtol=2e-5)

    def test_edge_weights_mask_equivalence_undirected(self):
        """
        Same as directed test but for undirected networks.
        Tests multiple independent metrics with random exogenous attributes and a random symmetric mask.
        """
        set_seed(123456)
        n = 20
        data = generate_binomial_tensor(net_size=n, num_samples=3, p=0.3, is_directed=False)
        types = np.random.choice(['A', 'B', 'C'], size=n)
        positions = np.random.rand(n, 2)

        # Random symmetric mask
        mask_upper = np.triu(np.random.rand(n, n) > 0.3, k=1)
        mask = mask_upper | mask_upper.T
        mask = mask.astype(bool)

        # Masked model with multiple independent metrics
        metrics_masked = [
            NumberOfEdgesUndirected(),
            NumberOfEdgesTypesUndirected(types),
            SumDistancesConnectedNeurons(positions, is_directed=False),
        ]
        masked_model = ERGM(n_nodes=n, metrics_collection=metrics_masked, is_directed=False, mask=mask)
        result_masked = masked_model.fit(data)
        self.assertTrue(result_masked.success)

        # Weighted model
        weights = mask.astype(float)
        metrics_weighted = [
            NumberOfEdgesUndirected(),
            NumberOfEdgesTypesUndirected(types),
            SumDistancesConnectedNeurons(positions, is_directed=False),
        ]
        weighted_model = ERGM(n_nodes=n, metrics_collection=metrics_weighted, is_directed=False)
        result_weighted = weighted_model.fit(data, edge_weights=weights)
        self.assertTrue(result_weighted.success)

        np.testing.assert_allclose(masked_model._thetas, weighted_model._thetas, rtol=2e-5)

    def test_edge_weights_constant_weight_equivalence(self):
        """Model with all weights = c should produce the same thetas as unweighted model."""
        set_seed(67890)
        n = 15
        data = generate_binomial_tensor(net_size=n, num_samples=3, p=0.2)
        types = np.random.choice([1, 2], size=n)

        # Unweighted model
        metrics_unweighted = [NumberOfEdgesDirected(), NumberOfEdgesTypesDirected(types)]
        unweighted_model = ERGM(n_nodes=n, metrics_collection=metrics_unweighted, is_directed=True)
        result_unw = unweighted_model.fit(data)
        self.assertTrue(result_unw.success)

        # Weighted model with constant weight = 5
        weights = 5.0 * np.ones((n, n))
        np.fill_diagonal(weights, 0)
        metrics_weighted = [NumberOfEdgesDirected(), NumberOfEdgesTypesDirected(types)]
        weighted_model = ERGM(n_nodes=n, metrics_collection=metrics_weighted, is_directed=True)
        result_w = weighted_model.fit(data, edge_weights=weights)
        self.assertTrue(result_w.success)

        np.testing.assert_allclose(unweighted_model._thetas, weighted_model._thetas, rtol=1e-8)

    def test_edge_weights_ones_equals_no_weights(self):
        """Model with all weights = 1 should produce exactly the same thetas as unweighted model."""
        set_seed(112233)
        n = 15
        data = generate_binomial_tensor(net_size=n, num_samples=3, p=0.2)
        # Symmetrize for undirected network
        data = np.maximum(data, np.transpose(data, axes=(1, 0, 2)))
        types = np.random.choice([1, 2], size=n)

        # Unweighted model
        metrics_unweighted = [NumberOfEdgesTypesUndirected(types)]
        unweighted_model = ERGM(n_nodes=n, metrics_collection=metrics_unweighted, is_directed=False)
        result_unw = unweighted_model.fit(data)
        self.assertTrue(result_unw.success)

        # Weighted model with all weights = 1
        weights = np.ones((n, n))
        np.fill_diagonal(weights, 0)
        metrics_weighted = [NumberOfEdgesTypesUndirected(types)]
        weighted_model = ERGM(n_nodes=n, metrics_collection=metrics_weighted, is_directed=False)
        result_w = weighted_model.fit(data, edge_weights=weights)
        self.assertTrue(result_w.success)

        np.testing.assert_allclose(unweighted_model._thetas, weighted_model._thetas, rtol=1e-8)

    def test_edge_weights_half_weight_equals_half_edges(self):
        """
        Verify that edge weights correctly scale contributions to the likelihood.

        We construct two models that should yield identical θ_AB:

        Model 1 (weighted): k present edges with weight w, absent edges with adjusted weight
        Model 2 (unweighted): k*w present edges, all weights = 1

        The alternative_weight for absent edges is chosen so that:
            weighted_absent_1 = unweighted_absent_2
            alternative_weight * (N_AB - k) = N_AB - k*w
            alternative_weight = (N_AB - k*w) / (N_AB - k)

        This ensures both models have:
            weighted_present = k*w (Model 1) = k*w (Model 2)
            weighted_absent = (N_AB - k*w) in both models
            θ = log(k*w / (N_AB - k*w))
        """
        set_seed(123456)
        n = 20
        n_A, n_B = 10, 10
        n_AB = n_A * n_B  # 100 possible AB edges
        k = 32  # number of present edges
        weight = 0.5

        # Compute weight for absent edges so weighted_absent equals unweighted absent count in Model 2
        # Model 2 will have (N_AB - k*weight) absent edges, so we need:
        # alternative_weight * (N_AB - k) = (N_AB - k*weight)
        alternative_weight = (n_AB - weight * k) / (n_AB - k)

        types1 = np.array(["A"] * n_A + ["B"] * n_B)
        ab_mask1 = np.outer(types1 == "A", types1 == "B")

        # Select k random AB positions to turn on
        ab_positions1 = np.argwhere(ab_mask1)
        np.random.shuffle(ab_positions1)
        selected_edges = ab_positions1[:k]

        data1 = generate_binomial_tensor(n, 1, p=0.2)[..., 0]
        data1[ab_positions1] = 0

        data1[selected_edges[:, 0], selected_edges[:, 1]] = 1

        # Model 1: weighted - present edges get `weight`, absent edges get `alternative_weight`
        weights1 = np.ones((n, n))
        weights1[ab_mask1 & (data1 == 1)] = weight
        weights1[ab_mask1 & (data1 == 0)] = alternative_weight

        model1 = ERGM(n_nodes=n, metrics_collection=[NumberOfEdgesTypesDirected(types1)], is_directed=True)
        result1 = model1.fit(data1, edge_weights=weights1)
        self.assertTrue(result1.success)
        theta1 = model1._thetas[model1._metrics_collection.metrics[0]._sorted_type_pairs_indices[("A", "B")]]

        # Model 2: unweighted - remove (1-weight)*k edges, fit without weights
        n_edges_to_remove = int(k * weight)
        data1[selected_edges[:n_edges_to_remove, 0], selected_edges[:n_edges_to_remove, 1]] = 0

        result2 = model1.fit(data1)
        self.assertTrue(result2.success)
        theta2 = model1._thetas[model1._metrics_collection.metrics[0]._sorted_type_pairs_indices[("A", "B")]]

        np.testing.assert_allclose(theta1, theta2, rtol=1e-10)

    def test_edge_weights_validation(self):
        """Test that invalid edge weights raise appropriate errors."""
        n = 10
        data = np.random.randint(0, 2, (n, n))
        np.fill_diagonal(data, 0)

        metrics = [NumberOfEdgesDirected()]
        model = ERGM(n_nodes=n, metrics_collection=metrics, is_directed=True)

        # Wrong shape
        with self.assertRaises(ValueError):
            model.fit(data, edge_weights=np.ones((5, 5)))

        # Negative weights
        with self.assertRaises(ValueError):
            model.fit(data, edge_weights=-np.ones((n, n)))

    def test_mask_shape_validation_undirected(self):
        """Test mask shape validation for undirected graphs uses correct formula (n² - n) // 2."""
        metrics = [NumberOfEdgesUndirected()]

        # Test various graph sizes to verify formula (n² - n) // 2
        test_sizes = [3, 4, 5, 6]
        for n in test_sizes:
            # Correct shape for undirected: (n² - n) // 2
            expected_edges = (n ** 2 - n) // 2

            # Valid 2D mask - should work
            valid_mask_2d = np.ones((n, n), dtype=bool)
            np.fill_diagonal(valid_mask_2d, False)
            model_with_2d = ERGM(n_nodes=n, metrics_collection=metrics, is_directed=False, mask=valid_mask_2d)
            self.assertIsNotNone(model_with_2d._mask)

            # Valid 1D mask - should work
            valid_mask_1d = np.ones((expected_edges, 1), dtype=bool)
            model_with_1d = ERGM(n_nodes=n, metrics_collection=metrics, is_directed=False, mask=valid_mask_1d)
            self.assertIsNotNone(model_with_1d._mask)

            # Invalid shapes - should fail
            # Wrong formula: n² - n//2 (the old buggy formula)
            wrong_shape = (n ** 2 - n // 2, 1)
            wrong_mask = np.ones(wrong_shape, dtype=bool)
            with self.assertRaises(ValueError) as context:
                ERGM(n_nodes=n, metrics_collection=metrics, is_directed=False, mask=wrong_mask)
            self.assertIn("Invalid mask shape", str(context.exception))

    def test_mask_shape_validation_directed(self):
        """Test mask shape validation for directed graphs uses correct formula n² - n."""
        metrics = [NumberOfEdgesDirected()]

        # Test various graph sizes to verify formula n² - n
        test_sizes = [3, 4, 5, 6]
        for n in test_sizes:
            # Correct shape for directed: n² - n
            expected_edges = n ** 2 - n

            # Valid 2D mask - should work
            valid_mask_2d = np.ones((n, n), dtype=bool)
            np.fill_diagonal(valid_mask_2d, False)
            model_with_2d = ERGM(n_nodes=n, metrics_collection=metrics, is_directed=True, mask=valid_mask_2d)
            self.assertIsNotNone(model_with_2d._mask)

            # Valid 1D mask - should work
            valid_mask_1d = np.ones((expected_edges, 1), dtype=bool)
            model_with_1d = ERGM(n_nodes=n, metrics_collection=metrics, is_directed=True, mask=valid_mask_1d)
            self.assertIsNotNone(model_with_1d._mask)

            # Invalid shape - should fail
            invalid_mask = np.ones((expected_edges + 5, 1), dtype=bool)
            with self.assertRaises(ValueError) as context:
                ERGM(n_nodes=n, metrics_collection=metrics, is_directed=True, mask=invalid_mask)
            self.assertIn("Invalid mask shape", str(context.exception))


class TestMPLENoneHandling(unittest.TestCase):
    """Tests for handling observed_networks=None in get_mple_prediction()"""

    def setUp(self):
        """Set up test fixtures"""
        self.n_nodes = 10
        np.random.seed(42)
        # Create a simple directed network for testing
        self.observed_network = np.random.randint(0, 2, (self.n_nodes, self.n_nodes))
        np.fill_diagonal(self.observed_network, 0)  # No self-loops

    def test_edge_independent_multiple_metrics_with_none(self):
        """Test edge-independent model with multiple metrics and observed_networks=None"""
        model = ERGM(
            self.n_nodes,
            [NumberOfEdgesDirected(), InDegree(), OutDegree()],
            is_directed=True
        )
        model.fit(self.observed_network, optimization_scheme=OptimizationScheme.MPLE)

        # This should work without error
        probs = model.get_mple_prediction()

        # Verify output
        self.assertEqual(probs.shape, (self.n_nodes, self.n_nodes))
        self.assertTrue(np.all(probs >= 0))
        self.assertTrue(np.all(probs <= 1))

    def test_edge_dependent_with_none_raises(self):
        """Test that edge-dependent models raise error with observed_networks=None"""
        # Create model with edge-dependent metric
        model = ERGM(
            self.n_nodes,
            [NumberOfEdgesDirected(), Reciprocity()],
            is_directed=True
        )

        # Fit the model first
        model.fit(self.observed_network, optimization_scheme=OptimizationScheme.MPLE)

        # This should raise ValueError
        with self.assertRaises(ValueError) as context:
            model.get_mple_prediction(observed_networks=None)

        # Check error message content
        error_msg = str(context.exception)
        self.assertIn("edge-dependent", error_msg)
        self.assertIn("reciprocity", error_msg.lower())

    def test_3d_array_handling_with_none_check(self):
        """Test that 3D array dimension extraction works correctly"""
        # Create model with edge-independent metric
        model = ERGM(
            self.n_nodes,
            [NumberOfEdgesDirected()],
            is_directed=True
        )

        # Create 3D array (multiple networks)
        networks_3d = np.stack([self.observed_network] * 3, axis=-1)

        # Fit the model
        model.fit(self.observed_network, optimization_scheme=OptimizationScheme.MPLE)

        # This should work and extract first network
        probs = model.get_mple_prediction(observed_networks=networks_3d)

        # Verify output
        self.assertEqual(probs.shape, (self.n_nodes, self.n_nodes))


class CustomMetric(Metric):
    """A metric that sets only the independence flags it is given. Its statistic is a placeholder."""

    def __init__(self, is_directed=True, **independence_flags):
        super().__init__()
        self._is_directed = is_directed
        for flag, value in independence_flags.items():
            setattr(self, flag, value)

    def calculate_for_sample(self, networks_sample):
        return np.zeros(networks_sample.shape[-1])


class RenamedTotalReciprocity(TotalReciprocity):
    def __str__(self):
        return "mutual"


class TestOptimizationSchemeSelection(unittest.TestCase):
    n_nodes = 4

    def _scheme(self, metrics, is_directed=True):
        collection = MetricsCollection(metrics, is_directed=is_directed, n_nodes=self.n_nodes, fix_collinearity=False)
        return collection.choose_optimization_scheme()

    def test_built_in_metrics(self):
        node_types, node_attr = ["A", "B", "A", "B"], [1, 2, 3, 4]
        cases = [
            ([NumberOfEdgesDirected(), InDegree(), OutDegree(), NumberOfEdgesTypesDirected(node_types),
              NodeAttrSum(node_attr, is_directed=True), NodeAttrSumOut(node_attr), NodeAttrSumIn(node_attr),
              SumDistancesConnectedNeurons(node_attr, is_directed=True)], True, OptimizationScheme.MPLE),
            ([NumberOfEdgesUndirected(), UndirectedDegree(), NumberOfEdgesTypesUndirected(node_types),
              NodeAttrSum(node_attr, is_directed=False),
              SumDistancesConnectedNeurons(node_attr, is_directed=False)], False, OptimizationScheme.MPLE),
            ([NumberOfEdgesDirected(), Reciprocity()], True, OptimizationScheme.MPLE_RECIPROCITY),
            ([NumberOfEdgesDirected(), TotalReciprocity()], True, OptimizationScheme.MPLE_RECIPROCITY),
            ([NumberOfEdgesDirected(), TotalReciprocity(), NumberOfTrianglesDirected()], True,
             OptimizationScheme.MCMLE),
            ([NumberOfEdgesUndirected(), NumberOfTrianglesUndirected()], False, OptimizationScheme.MCMLE),
        ]
        for metrics, is_directed, expected in cases:
            with self.subTest(metrics=[str(m) for m in metrics]):
                self.assertEqual(self._scheme(metrics, is_directed), expected)

    def test_scheme_does_not_depend_on_metric_str(self):
        self.assertEqual(self._scheme([NumberOfEdgesDirected(), RenamedTotalReciprocity()]),
                         OptimizationScheme.MPLE_RECIPROCITY)

    def test_custom_metric_independence_flags(self):
        cases = [
            # MCMLE is valid for any metric, so it is the scheme of a metric that doesn't set the flags.
            ({}, OptimizationScheme.MCMLE),
            ({"_is_edge_independent": True}, OptimizationScheme.MPLE),
            ({"_is_edge_independent": False}, OptimizationScheme.MCMLE),
            ({"_is_dyadic_independent": True}, OptimizationScheme.MPLE_RECIPROCITY),
            ({"_is_dyadic_independent": False}, OptimizationScheme.MCMLE),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags):
                self.assertEqual(self._scheme([NumberOfEdgesDirected(), CustomMetric(**flags)]), expected)

    def test_undirected_dyad_independent_edge_dependent_raises(self):
        with self.assertRaisesRegex(ValueError, "CustomMetric.*undirected"):
            self._scheme([CustomMetric(is_directed=False, _is_dyadic_independent=True)], is_directed=False)

    def test_edge_independent_dyad_dependent_raises(self):
        with self.assertRaisesRegex(ValueError, "CustomMetric.*edge-independent but dyad-dependent"):
            self._scheme([CustomMetric(_is_edge_independent=True, _is_dyadic_independent=False)])


class TestSamplingMethodAutoDetection(unittest.TestCase):
    """Tests for automatic sampling method detection in generate_networks_for_sample"""

    def test_auto_detect_exact_for_mple_model(self):
        """MPLE models (edge-independent) should call _generate_exact_sample"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected(), InDegree()], is_directed=True)

        with patch.object(model, '_generate_exact_sample', wraps=model._generate_exact_sample) as mock_exact:
            model.generate_networks_for_sample(sample_size=10)
            mock_exact.assert_called_once_with(10, replace=True)

    def test_auto_detect_exact_for_mple_reciprocity_model(self):
        """MPLE_RECIPROCITY models should call _generate_exact_sample"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected(), TotalReciprocity()], is_directed=True)

        with patch.object(model, '_generate_exact_sample', wraps=model._generate_exact_sample) as mock_exact:
            model.generate_networks_for_sample(sample_size=10)
            mock_exact.assert_called_once_with(10, replace=True)

    def test_auto_detect_mcmc_for_mcmle_model(self):
        """MCMLE models should call mh_sampler.sample"""
        n_nodes = 5
        model = ERGM(n_nodes, [NumberOfEdgesUndirected(), NumberOfTrianglesUndirected()], is_directed=False)

        with patch.object(model.mh_sampler, 'sample', wraps=model.mh_sampler.sample) as mock_mh:
            model.generate_networks_for_sample(sample_size=5, burn_in=100, mcmc_steps_per_sample=10)
            mock_mh.assert_called_once()

    def test_explicit_mcmc_calls_mh_sampler(self):
        """Explicit METROPOLIS_HASTINGS should call mh_sampler.sample even for MPLE model"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True)

        with patch.object(model.mh_sampler, 'sample', wraps=model.mh_sampler.sample) as mock_mh:
            model.generate_networks_for_sample(
                sample_size=5,
                sampling_method=SamplingMethod.METROPOLIS_HASTINGS,
                burn_in=100,
                mcmc_steps_per_sample=10
            )
            mock_mh.assert_called_once()

    def test_explicit_exact_calls_exact_sample(self):
        """Explicit EXACT should call _generate_exact_sample"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True)

        with patch.object(model, '_generate_exact_sample', wraps=model._generate_exact_sample) as mock_exact:
            model.generate_networks_for_sample(sample_size=10, sampling_method=SamplingMethod.EXACT, replace=False)
            mock_exact.assert_called_once_with(10, replace=False)


class TestMPLEBasedSeedGeneration(unittest.TestCase):
    """Tests for MPLE-based MCMC seed generation"""

    def test_mcmc_calls_mple_based_seed_when_no_seed_provided(self):
        """MCMC with no seed should call _generate_mple_based_seed"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True)

        with patch.object(model, '_generate_mple_based_seed', wraps=model._generate_mple_based_seed) as mock_seed:
            model.generate_networks_for_sample(
                sample_size=5,
                sampling_method=SamplingMethod.METROPOLIS_HASTINGS,
                burn_in=100,
                mcmc_steps_per_sample=10
            )
            mock_seed.assert_called_once()

    def test_mcmc_does_not_call_mple_seed_when_seed_provided(self):
        """MCMC with explicit seed should NOT call _generate_mple_based_seed"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True)

        explicit_seed = np.zeros((n_nodes, n_nodes))

        with patch.object(model, '_generate_mple_based_seed') as mock_seed:
            model.generate_networks_for_sample(
                sample_size=5,
                seed_network=explicit_seed,
                sampling_method=SamplingMethod.METROPOLIS_HASTINGS,
                burn_in=100,
                mcmc_steps_per_sample=10
            )
            mock_seed.assert_not_called()

    def test_generate_mple_based_seed_produces_valid_network(self):
        """_generate_mple_based_seed should return a valid binary network"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected(), InDegree()], is_directed=True)

        seed = model._generate_mple_based_seed()

        self.assertEqual(seed.shape, (n_nodes, n_nodes))
        self.assertTrue(np.all((seed == 0) | (seed == 1)))
        self.assertTrue(np.all(np.diag(seed) == 0))


class TestCalculateStatisticsAPI(unittest.TestCase):
    """Tests for ERGM.calculate_statistics and calculate_sample_statistics"""

    def test_calculate_statistics_matches_internal(self):
        """calculate_statistics should match _metrics_collection.calculate_statistics"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected(), OutDegree()], is_directed=True)

        W = np.random.randint(0, 2, (n_nodes, n_nodes))
        np.fill_diagonal(W, 0)

        stats_api = model.calculate_statistics(W)
        stats_internal = model._metrics_collection.calculate_statistics(W)

        np.testing.assert_array_equal(stats_api, stats_internal)

    def test_calculate_sample_statistics_matches_internal(self):
        """calculate_sample_statistics should match _metrics_collection method"""
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected()], is_directed=True)

        sample = np.random.randint(0, 2, (n_nodes, n_nodes, 5))
        for i in range(5):
            np.fill_diagonal(sample[:, :, i], 0)

        stats_api = model.calculate_sample_statistics(sample)
        stats_internal = model._metrics_collection.calculate_sample_statistics(sample)

        np.testing.assert_array_equal(stats_api, stats_internal)


class TestInputValidation(unittest.TestCase):
    """Tests for the validation of user provided networks"""

    def setUp(self):
        self.n_nodes = 10
        self.model = ERGM(self.n_nodes, [NumberOfEdgesDirected()], is_directed=True)
        self.W = generate_erdos_renyi_matrix(self.n_nodes, 0.3, is_directed=True)

    def test_self_loops_raise(self):
        W_with_self_loop = self.W.copy()
        W_with_self_loop[2, 2] = 1
        with self.assertRaisesRegex(ValueError, "self-loops"):
            self.model.fit(W_with_self_loop)
        with self.assertRaisesRegex(ValueError, "self-loops"):
            self.model.calculate_statistics(W_with_self_loop)
        with self.assertRaisesRegex(ValueError, "self-loops"):
            self.model.calculate_sample_statistics(np.stack([self.W, W_with_self_loop], axis=-1))

    def test_shape_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model.fit(generate_erdos_renyi_matrix(self.n_nodes + 1, 0.3, is_directed=True))
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model.fit(self.W[:, :-1])

    def test_non_binary_raises(self):
        W_non_binary = self.W.copy()
        W_non_binary[0, 1] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            self.model.fit(W_non_binary)

    def test_asymmetric_undirected_raises(self):
        model = ERGM(self.n_nodes, [NumberOfEdgesUndirected()], is_directed=False)
        W_asymmetric = np.zeros((self.n_nodes, self.n_nodes))
        W_asymmetric[0, 1] = 1
        with self.assertRaisesRegex(ValueError, "asymmetric"):
            model.fit(W_asymmetric)

    def test_log_likelihood_of_empty_network(self):
        self.model.fit(self.W)
        probs = self.model.get_mple_prediction()
        expected_log_like = np.log(1 - probs[~np.eye(self.n_nodes, dtype=bool)]).sum()
        log_like = self.model.calc_model_log_likelihood(np.zeros((self.n_nodes, self.n_nodes)))
        np.testing.assert_allclose(log_like, expected_log_like)

    def test_too_few_nodes_raises(self):
        with self.assertRaisesRegex(ValueError, "at least 2 nodes"):
            ERGM(1, [NumberOfEdgesDirected()], is_directed=True)


class TestSeed(unittest.TestCase):
    """Tests for the seed parameter of fit and generate_networks_for_sample"""

    def test_fit_and_sample_reproducible_with_seed(self):
        n_nodes = 10
        model = ERGM(n_nodes, [NumberOfEdgesDirected(), TotalReciprocity()], is_directed=True)
        observed = generate_erdos_renyi_matrix(n_nodes, 0.3, is_directed=True)

        model.fit(observed, seed=42)
        params = model.get_model_parameters()
        model.fit(observed, seed=42)
        self.assertEqual(params, model.get_model_parameters())
        self.assertTrue(all(type(v) is float for v in params.values()))

        for sampling_method in [SamplingMethod.EXACT, SamplingMethod.METROPOLIS_HASTINGS]:
            sample_kwargs = dict(sample_size=5, sampling_method=sampling_method, burn_in=100, mcmc_steps_per_sample=10)
            np.testing.assert_array_equal(
                model.generate_networks_for_sample(**sample_kwargs, seed=42),
                model.generate_networks_for_sample(**sample_kwargs, seed=42),
            )


class TestSamplingWithoutReplacement(unittest.TestCase):
    """Tests for sampling without replacement in exact sampling."""

    def test_ergm_generate_networks_without_replacement(self):
        """Test through the ERGM interface with MPLE model."""
        set_seed(54321)
        n_nodes = 5
        sample_size = 15

        ergm = ERGM(
            n_nodes=n_nodes,
            metrics_collection=[NumberOfEdgesDirected()],
            is_directed=True
        )
        ergm._thetas = np.array([0.0])  # Set coefficient

        sample = ergm.generate_networks_for_sample(
            sample_size=sample_size,
            sampling_method=SamplingMethod.EXACT,
            replace=False
        )

        # Verify uniqueness using hash function
        hashes = set()
        for i in range(sample_size):
            net_hash = network_to_hashable(sample[:, :, i], is_directed=True)
            hashes.add(net_hash)

        self.assertEqual(len(hashes), sample_size, "Some networks are duplicates!")
        self.assertEqual(sample.shape, (n_nodes, n_nodes, sample_size))

    def test_ergm_generate_networks_reciprocity_without_replacement(self):
        """Test through the ERGM interface with MPLE_RECIPROCITY model."""
        set_seed(54322)
        n_nodes = 4
        sample_size = 10

        # Use a model with reciprocity metric
        ergm = ERGM(
            n_nodes=n_nodes,
            metrics_collection=[NumberOfEdgesDirected(), TotalReciprocity()],
            is_directed=True
        )
        ergm._thetas = np.array([0.0, 0.0])  # Set coefficients

        sample = ergm.generate_networks_for_sample(
            sample_size=sample_size,
            sampling_method=SamplingMethod.EXACT,
            replace=False
        )

        # Verify uniqueness using hash function
        hashes = set()
        for i in range(sample_size):
            net_hash = network_to_hashable(sample[:, :, i], is_directed=True)
            hashes.add(net_hash)

        self.assertEqual(len(hashes), sample_size, "Some networks are duplicates!")
        self.assertEqual(sample.shape, (n_nodes, n_nodes, sample_size))

    def test_ergm_with_replacement_backward_compatible(self):
        """Test that replace=True still works correctly with ERGM."""
        set_seed(54323)
        n_nodes = 5
        sample_size = 20

        ergm = ERGM(
            n_nodes=n_nodes,
            metrics_collection=[NumberOfEdgesDirected()],
            is_directed=True
        )
        ergm._thetas = np.array([0.0])

        sample = ergm.generate_networks_for_sample(
            sample_size=sample_size,
            sampling_method=SamplingMethod.EXACT,
            replace=True
        )

        self.assertEqual(sample.shape, (n_nodes, n_nodes, sample_size))


class TestERGMEntropy(unittest.TestCase):
    """
    Tests for ERGM entropy calculation methods.

    Validates ERGM.calc_model_entropy() for MPLE and MPLE_RECIPROCITY models
    by comparing against exact ground truth computed via BruteForceERGM exhaustive enumeration.
    """

    def test_mple_model_entropy_matches_brute_force(self):
        """
        Test MPLE model entropy against exact ground truth computed via BruteForceERGM.

        This test:
        1. Creates a simple MPLE model (NumberOfEdgesDirected only)
        2. Fits it on a 4-node directed network
        3. Computes exact entropy via BruteForceERGM exhaustive enumeration
        4. Verifies model's entropy matches BruteForce computed value
        """
        set_seed(42)
        n_nodes = 4

        # Create and fit MPLE model
        metrics = [NumberOfEdgesDirected()]
        model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)

        # Create a simple observed network for fitting
        observed_net = np.array([
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        model.fit(observed_net, optimization_scheme=OptimizationScheme.MPLE)

        # Compute ground truth via BruteForceERGM
        brute_force = BruteForceERGM(
            n_nodes=n_nodes,
            metrics_collection=metrics,
            is_directed=True,
            initial_thetas=model.get_model_parameters()
        )
        all_probs = brute_force._all_weights / brute_force._normalization_factor
        # Filter out zero probabilities to avoid log(0)
        nonzero_probs = all_probs[all_probs > 0]
        exact_entropy = -np.sum(nonzero_probs * np.log2(nonzero_probs))

        # Calculate model entropy
        model_entropy = model.calc_model_entropy(reduction=Reduction.SUM)

        # Assert match
        self.assertAlmostEqual(model_entropy, exact_entropy, places=4,
                              msg="MPLE entropy doesn't match BruteForce computed value")

    def test_mple_model_entropy_reduction_modes(self):
        """Test MPLE entropy with all reduction modes."""
        set_seed(43)
        n_nodes = 4
        metrics = [NumberOfEdgesDirected()]
        model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)

        observed_net = np.array([
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [1, 0, 0, 1],
            [0, 1, 1, 0]
        ])
        model.fit(observed_net, optimization_scheme=OptimizationScheme.MPLE)

        # Compute ground truth via BruteForceERGM
        brute_force = BruteForceERGM(
            n_nodes=n_nodes,
            metrics_collection=metrics,
            is_directed=True,
            initial_thetas=model.get_model_parameters()
        )
        all_probs = brute_force._all_weights / brute_force._normalization_factor
        # Filter out zero probabilities to avoid log(0)
        nonzero_probs = all_probs[all_probs > 0]
        exact_entropy = -np.sum(nonzero_probs * np.log2(nonzero_probs))

        # Test SUM
        entropy_sum = model.calc_model_entropy(reduction=Reduction.SUM)
        self.assertAlmostEqual(entropy_sum, exact_entropy, 4)

        # Test MEAN
        entropy_mean = model.calc_model_entropy(reduction=Reduction.MEAN)
        num_edges = 4 * 3  # n(n-1) for directed
        self.assertAlmostEqual(entropy_mean, entropy_sum / num_edges, places=5,
                              msg="MEAN should be SUM / num_edges")

        # Test NONE
        entropy_none = model.calc_model_entropy(reduction=Reduction.NONE)
        self.assertIsInstance(entropy_none, np.ndarray)
        self.assertEqual(entropy_none.shape, (num_edges,))
        self.assertAlmostEqual(entropy_none.sum(), entropy_sum, places=4,
                              msg="NONE values should sum to SUM")

    def test_mple_reciprocity_model_entropy_matches_brute_force(self):
        """
        Test MPLE_RECIPROCITY model entropy against BruteForceERGM validation.
        """
        set_seed(44)
        n_nodes = 4

        # Create MPLE_RECIPROCITY model
        metrics = [NumberOfEdgesDirected(), TotalReciprocity()]
        model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)

        # Create observed network
        observed_net = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        model.fit(observed_net, optimization_scheme=OptimizationScheme.MPLE_RECIPROCITY)

        # Compute ground truth via BruteForceERGM
        brute_force = BruteForceERGM(
            n_nodes=n_nodes,
            metrics_collection=metrics,
            is_directed=True,
            initial_thetas=model.get_model_parameters()
        )
        all_probs = brute_force._all_weights / brute_force._normalization_factor
        nonzero_probs = all_probs[all_probs > 0]
        exact_entropy = -np.sum(nonzero_probs * np.log2(nonzero_probs))

        # Calculate model entropy
        model_entropy = model.calc_model_entropy(reduction=Reduction.SUM)

        # Assert match
        self.assertAlmostEqual(model_entropy, exact_entropy, places=4,
                              msg="MPLE_RECIPROCITY entropy doesn't match BruteForce computed value")

    def test_mple_reciprocity_entropy_reduction_modes(self):
        """Test MPLE_RECIPROCITY entropy with all reduction modes."""
        set_seed(45)
        n_nodes = 4
        metrics = [NumberOfEdgesDirected(), TotalReciprocity()]
        model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)

        observed_net = np.array([
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [0, 1, 1, 0]
        ])
        model.fit(observed_net, optimization_scheme=OptimizationScheme.MPLE_RECIPROCITY)

        # Compute ground truth via BruteForceERGM
        brute_force = BruteForceERGM(
            n_nodes=n_nodes,
            metrics_collection=metrics,
            is_directed=True,
            initial_thetas=model.get_model_parameters()
        )
        all_probs = brute_force._all_weights / brute_force._normalization_factor
        nonzero_probs = all_probs[all_probs > 0]
        exact_entropy = -np.sum(nonzero_probs * np.log2(nonzero_probs))

        # Test SUM
        entropy_sum = model.calc_model_entropy(reduction=Reduction.SUM)
        self.assertAlmostEqual(entropy_sum, exact_entropy, places=4,
                               msg="MPLE_RECIPROCITY entropy doesn't match BruteForce computed value")

        # Test MEAN (should be sum / num_dyads)
        entropy_mean = model.calc_model_entropy(reduction=Reduction.MEAN)
        num_dyads = 4 * 3 // 2  # n(n-1)/2 dyads
        self.assertAlmostEqual(entropy_mean, entropy_sum / num_dyads, places=5,
                              msg="MEAN should be SUM / num_dyads")

        # Test NONE
        entropy_none = model.calc_model_entropy(reduction=Reduction.NONE)
        self.assertIsInstance(entropy_none, np.ndarray)
        self.assertEqual(entropy_none.shape, (num_dyads,),
                        msg="NONE should return per-dyad distributions")

    def test_mcmle_model_entropy_raises_not_implemented_error(self):
        """
        Test that MCMLE models correctly raise NotImplementedError for entropy calculation.

        MCMLE models have dyad-dependent terms (e.g., NumberOfTriangles)
        that make exact entropy calculation intractable without sampling.
        """
        set_seed(46)
        n_nodes = 5

        # Create model with dyad-dependent metric (triangles)
        metrics = [NumberOfEdgesDirected(), NumberOfTrianglesDirected()]
        model = ERGM(n_nodes=n_nodes, metrics_collection=metrics, is_directed=True)

        # Assert entropy calculation raises NotImplementedError
        with self.assertRaises(NotImplementedError) as context:
            model.calc_model_entropy()

        self.assertIn("dyad-independent", str(context.exception),
                      msg="Error message should mention the dyad-independence limitation")
