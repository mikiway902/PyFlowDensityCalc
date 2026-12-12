"""Проверка стандартной сетки и фильтра малых значений."""
import unittest

import torch

from src.flow_density import calculations_func, filter_func


class FlowDensityTest(unittest.TestCase):
    def test_standard_grid(self):
        q, speed, k = calculations_func(1.05, 1.75, 0.05, 100, 0.01, 4.00, 0.01, 100)
        self.assertEqual(q.shape, (15, 400))
        torch.testing.assert_close(speed[:, 99], torch.ones(15))
        torch.testing.assert_close(q[:, 99], torch.ones(15), atol=2e-6, rtol=0)
        torch.testing.assert_close(k[:, 0], torch.linspace(1.05, 1.75, 15))

    def test_filter_stops_at_first_small_value(self):
        q = torch.tensor([[1.0, 0.2, 1e-4, 0.3], [0.2, 0.3, 0.4, 0.5]])
        actual = filter_func(q.clone())
        self.assertTrue(torch.isnan(actual[0, 2:]).all())
        torch.testing.assert_close(actual[0, :2], q[0, :2])
        torch.testing.assert_close(actual[1], q[1])
