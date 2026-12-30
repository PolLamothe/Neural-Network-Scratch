import copy
import unittest
import numpy as np

import classe


def numerical_gradient(fn, arr, eps=1e-6):
    """Central finite-difference gradient of scalar function fn() w.r.t. array arr."""
    grad = np.zeros_like(arr, dtype=float)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(arr[idx])
        arr[idx] = orig + eps
        pos = fn()
        arr[idx] = orig - eps
        neg = fn()
        arr[idx] = orig
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


class TestActivations(unittest.TestCase):
    def test_elementwise_derivatives_against_finite_differences(self):
        rng = np.random.default_rng(0)
        z = rng.uniform(-2.0, 2.0, size=(3, 4))
        # Keep away from 0 for ReLU kink
        z[np.abs(z) < 0.1] = 0.5
        upstream = rng.normal(size=z.shape)

        for act in [classe.ActivationFunction, classe.Sigmoid, classe.Tanh, classe.Relu]:
            with self.subTest(activation=act.__name__):
                analytic = act.backward(z, upstream)
                numeric = numerical_gradient(lambda: float(np.sum(act.function(z) * upstream)), z)
                np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)

    def test_softmax_stability_batch_and_backward(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=(4, 5))
        upstream = rng.normal(size=(4, 5))

        # Batch rows sum to 1 independently
        probs = classe.Softmax.function(z)
        np.testing.assert_allclose(np.sum(probs, axis=-1), np.ones(4), atol=1e-12)

        # Numerical stability on large logits
        large = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]])
        probs_large = classe.Softmax.function(large)
        self.assertTrue(np.all(np.isfinite(probs_large)))
        np.testing.assert_allclose(np.sum(probs_large, axis=-1), np.ones(2), atol=1e-12)

        # Backward against finite differences
        analytic = classe.Softmax.backward(z, upstream)
        numeric = numerical_gradient(lambda: float(np.sum(classe.Softmax.function(z) * upstream)), z)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


class TestLayerGradientChecks(unittest.TestCase):
    def _check_layer(self, layer, x, upstream, param_names):
        """
        Verify dX and parameter gradients for scalar objective:
            R = (1 / N) * sum(layer.forward(x) * upstream)
        Note: layer.backward(upstream) returns N * dR/dX and updates each
        param P by += lr * (dR/dP).
        """
        batch_n = x.shape[0]
        lr = getattr(layer, "learningRate", getattr(layer, "learning_rate", 1.0))

        # Snapshot initial state (run forward once if lazy-initialized, e.g. BatchNorm)
        layer_ref = copy.deepcopy(layer)
        layer_ref.forward(x.copy())

        # Compute numerical gradients on clean snapshots (without mutating running stats)
        def eval_objective(target_layer, target_x):
            probe = copy.deepcopy(target_layer)
            out = probe.forward(target_x)
            return float(np.sum(out * upstream)) / batch_n

        x_probe = x.copy()
        num_dx = numerical_gradient(lambda: eval_objective(layer, x_probe), x_probe) * batch_n

        num_params = {}
        for name in param_names:
            base_layer = copy.deepcopy(layer)
            if getattr(base_layer, name) is None:
                # Initialize lazy parameters (BatchNorm) without affecting stats for training forward
                base_layer._init_params(x)
            arr = getattr(base_layer, name)
            num_params[name] = numerical_gradient(lambda: eval_objective(base_layer, x), arr)

        # Analytical forward + backward
        test_layer = copy.deepcopy(layer)
        if any(getattr(test_layer, name) is None for name in param_names):
            test_layer._init_params(x)
        before_params = {name: getattr(test_layer, name).copy() for name in param_names}

        upstream_copy = upstream.copy()
        test_layer.forward(x.copy())
        analytic_dx = test_layer.backward(upstream_copy)

        # Caller's upstream error must not be mutated in-place
        np.testing.assert_array_equal(upstream_copy, upstream)

        np.testing.assert_allclose(analytic_dx, num_dx, rtol=1e-4, atol=1e-5)

        for name in param_names:
            after = getattr(test_layer, name)
            analytic_dp = (after - before_params[name]) / lr
            np.testing.assert_allclose(analytic_dp, num_params[name], rtol=1e-4, atol=1e-5)

    def test_fully_connected_all_activations(self):
        rng = np.random.default_rng(42)
        for act in [classe.ActivationFunction, classe.Sigmoid, classe.Tanh, classe.Relu, classe.Softmax]:
            with self.subTest(activation=act.__name__):
                layer = classe.FullyConnectedLayer(4, 3, act, learningRate=0.05, grad_clip=None)
                layer.W = rng.normal(scale=0.5, size=(3, 4))
                layer.B = rng.normal(scale=0.3, size=(3,))
                x = rng.normal(size=(3, 4))
                # Avoid ReLU zero boundary in pre-activation
                z = x @ layer.W.T + layer.B
                if act is classe.Relu and np.any(np.abs(z) < 0.05):
                    layer.B += 0.2
                upstream = rng.normal(size=(3, 3))
                self._check_layer(layer, x, upstream, ["W", "B"])

    def test_fully_connected_grad_clip(self):
        layer = classe.FullyConnectedLayer(2, 2, classe.ActivationFunction, learningRate=0.1, grad_clip=0.5)
        layer.W = np.ones((2, 2))
        layer.B = np.zeros(2)
        w_before = layer.W.copy()
        b_before = layer.B.copy()
        layer.forward(np.array([[10.0, 10.0]]))
        layer.backward(np.array([[10.0, -10.0]]))
        np.testing.assert_allclose((layer.W - w_before) / 0.1, np.array([[0.5, 0.5], [-0.5, -0.5]]))
        np.testing.assert_allclose((layer.B - b_before) / 0.1, np.array([0.5, -0.5]))

    def test_convolutional_valid_and_padded(self):
        rng = np.random.default_rng(7)
        for output_size, act in [(4, classe.Tanh), (6, classe.Sigmoid), (4, classe.Relu)]:
            with self.subTest(output_size=output_size, activation=act.__name__):
                layer = classe.ConvolutionalLayer(
                    input_size=6,
                    output_size=output_size,
                    kernel_size=3,
                    kernel_number=2,
                    activation=act,
                    depth=2,
                    learning_rate=0.05,
                )
                layer.K = rng.normal(scale=0.3, size=layer.K.shape)
                layer.B = rng.normal(scale=0.2, size=layer.B.shape)
                x = rng.normal(size=(2, 2, 6, 6))
                if act is classe.Relu:
                    # Shift bias so pre-activations avoid 0 kink
                    layer.B += 0.5
                upstream = rng.normal(size=(2, 2, output_size, output_size))
                self._check_layer(layer, x, upstream, ["K", "B"])

    def test_pooling_max_and_avg(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(2, 2, 4, 4))
        upstream = rng.normal(size=(2, 2, 2, 2))
        for max_pool in [True, False]:
            with self.subTest(max_pooling=max_pool):
                layer = classe.PoolingLayer(4, 2, max_pooling=max_pool, depth=2)
                self._check_layer(layer, x, upstream, [])

    def test_flattening_layer(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(2, 3, 4, 4))
        upstream = rng.normal(size=(2, 3 * 4 * 4))
        layer = classe.FlateningLayer(4, 3)
        self._check_layer(layer, x, upstream, [])

    def test_batch_normalization_4d_and_2d(self):
        rng = np.random.default_rng(19)
        for shape in [(3, 2, 4, 4), (4, 5)]:
            with self.subTest(shape=shape):
                layer = classe.BatchNormalization(learning_rate=0.05)
                x = rng.normal(loc=1.5, scale=2.0, size=shape)
                upstream = rng.normal(size=shape)
                layer._init_params(x)
                layer.gamma = rng.uniform(0.5, 1.5, size=layer.gamma.shape)
                layer.beta = rng.uniform(-0.5, 0.5, size=layer.beta.shape)
                self._check_layer(layer, x, upstream, ["gamma", "beta"])

    def test_batch_normalization_batch_size_one_and_eval(self):
        rng = np.random.default_rng(23)
        layer = classe.BatchNormalization(learning_rate=0.05)
        x_train = rng.normal(loc=3.0, scale=2.0, size=(1, 2, 4, 4))
        out_train = layer.forward(x_train)
        self.assertTrue(np.all(np.isfinite(out_train)))

        # Switch to eval: running stats must remain frozen
        means_before = layer.means.copy()
        vars_before = layer.vars.copy()
        layer.turnOffTraining()
        out_eval = layer.forward(rng.normal(size=(1, 2, 4, 4)))
        self.assertTrue(np.all(np.isfinite(out_eval)))
        np.testing.assert_array_equal(layer.means, means_before)
        np.testing.assert_array_equal(layer.vars, vars_before)

    def test_dropout_inverted_scaling_and_eval(self):
        np.random.seed(123)
        layer = classe.Dropout(0.4)
        x = np.ones((200, 100))
        y = layer.forward(x)
        # Inverted dropout preserves expectation ~1.0
        self.assertAlmostEqual(float(np.mean(y)), 1.0, delta=0.05)

        layer.turnOffTraining()
        np.testing.assert_array_equal(layer.forward(x), x)
        np.testing.assert_array_equal(layer.backward(x), x)

    def test_split_layer_gradient(self):
        rng = np.random.default_rng(29)
        l1 = classe.FullyConnectedLayer(3, 2, classe.Tanh, learningRate=0.05, grad_clip=None)
        l2 = classe.FullyConnectedLayer(3, 2, classe.Sigmoid, learningRate=0.05, grad_clip=None)
        l1.W, l1.B = rng.normal(size=(2, 3)), rng.normal(size=(2,))
        l2.W, l2.B = rng.normal(size=(2, 3)), rng.normal(size=(2,))

        split = classe.SplitLayer(l1, 0.3, l2, 0.7)
        x = rng.normal(size=(2, 3))
        u1 = rng.normal(size=(2, 2))
        u2 = rng.normal(size=(2, 2))

        def eval_obj(sp, inp):
            p = copy.deepcopy(sp)
            o1, o2 = p.forward(inp)
            return float(0.3 * np.sum(o1 * u1) + 0.7 * np.sum(o2 * u2)) / x.shape[0]

        x_probe = x.copy()
        num_dx = numerical_gradient(lambda: eval_obj(split, x_probe), x_probe) * x.shape[0]

        sp_w1 = copy.deepcopy(split)
        num_dw1 = numerical_gradient(lambda: eval_obj(sp_w1, x), sp_w1.network1.W)
        sp_w2 = copy.deepcopy(split)
        num_dw2 = numerical_gradient(lambda: eval_obj(sp_w2, x), sp_w2.network2.W)

        w1_before = split.network1.W.copy()
        w2_before = split.network2.W.copy()
        split.forward(x)
        dx = split.backward([u1, u2])

        np.testing.assert_allclose(dx, num_dx, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose((split.network1.W - w1_before) / 0.05, num_dw1, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose((split.network2.W - w2_before) / 0.05, num_dw2, rtol=1e-4, atol=1e-5)


class TestNetworksEndToEnd(unittest.TestCase):
    def test_fnn_instantiation_and_xor_convergence(self):
        np.random.seed(0)
        net = classe.FNN([2, 8, 1], learningRate=0.5, neuroneActivation=[classe.Tanh, classe.Sigmoid], batch_size=4)
        X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        Y = np.array([[0.0], [1.0], [1.0], [0.0]])

        for _ in range(1500):
            pred = net.forward(X)
            net.backward(Y - pred)

        final_pred = net.forward(X)
        mse = float(np.mean((Y - final_pred) ** 2))
        self.assertLess(mse, 0.01)

    def test_cnn_end_to_end_gradient_and_eval_propagation(self):
        rng = np.random.default_rng(31)
        lr = 0.05
        net = classe.CNN([
            classe.ConvolutionalLayer(6, 4, 3, 2, classe.Tanh, depth=1, learning_rate=lr),
            classe.BatchNormalization(learning_rate=lr),
            classe.PoolingLayer(4, 2, max_pooling=False, depth=2),
            classe.FlateningLayer(2, 2),
            classe.FullyConnectedLayer(8, 3, classe.Sigmoid, learningRate=lr, grad_clip=None),
            classe.Dropout(0.5),
        ])
        # Disable dropout for deterministic gradient check
        net.layers[-1].turnOffTraining()

        x = rng.normal(size=(2, 1, 6, 6))
        upstream = rng.normal(size=(2, 3))

        # Initialize BatchNorm params
        net.layers[1]._init_params(np.zeros((2, 2, 4, 4)))

        def eval_obj(model, inp):
            p = copy.deepcopy(model)
            return float(np.sum(p.forward(inp) * upstream)) / x.shape[0]

        x_probe = x.copy()
        num_dx = numerical_gradient(lambda: eval_obj(net, x_probe), x_probe) * x.shape[0]

        m_k = copy.deepcopy(net)
        num_dk = numerical_gradient(lambda: eval_obj(m_k, x), m_k.layers[0].K)
        m_w = copy.deepcopy(net)
        num_dw = numerical_gradient(lambda: eval_obj(m_w, x), m_w.layers[4].W)

        k_before = net.layers[0].K.copy()
        w_before = net.layers[4].W.copy()
        net.forward(x)
        dx = net.backward(upstream)

        np.testing.assert_allclose(dx, num_dx, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose((net.layers[0].K - k_before) / lr, num_dk, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose((net.layers[4].W - w_before) / lr, num_dw, rtol=1e-4, atol=1e-5)

        # Verify turnOffTraining propagates to all layers including BatchNorm and Dropout
        net.turnOnTraining()
        self.assertTrue(all(layer.training for layer in net.layers))
        net.turnOffTraining()
        self.assertFalse(net.training)
        self.assertTrue(all(not layer.training for layer in net.layers))


if __name__ == "__main__":
    unittest.main()
