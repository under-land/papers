"""Metric parity with native lonkit, including tolerance and graph edge cases."""
from importlib.util import find_spec
import unittest

import numpy as np

from src.analyzers.lonkit_adapter import metrics_for_graph


@unittest.skipUnless(find_spec("lonkit"), "optional lonkit dependency is not installed")
class LinearMetricTests(unittest.TestCase):
    def test_native_parity_on_random_weighted_graphs_for_both_models(self):
        import igraph as ig
        from lonkit import LON, CMLON
        from src.analyzers.lon_metrics import MetricWorkspace
        rng = np.random.default_rng(42)
        for count in range(0, 31):
            for minimize in (True, False):
                pairs = np.argwhere(rng.random((count,count)) < .12).tolist()
                graph = ig.Graph(n=count, edges=pairs, directed=True)
                fitness = rng.choice([0., .9e-12, 1e-12, 1.1e-12, 1., 2.], count).tolist()
                graph.vs['Fitness'] = fitness
                graph.es['Count'] = (rng.random(len(pairs))*10).tolist()
                best = (min(fitness) if minimize else max(fitness)) if fitness else None
                lon = LON(graph=graph, best_fitness=best, minimize=minimize)
                source = LON(graph=ig.Graph(n=count+7))
                original = graph.get_edgelist(), graph.vs['Fitness'][:]
                workspace = MetricWorkspace(lon)
                self.assertEqual(workspace.compute(model='LON'), lon.compute_network_metrics())
                cmlon = CMLON(graph=graph, best_fitness=best, minimize=minimize, source_lon=source)
                self.assertEqual(workspace.compute(model='CMLON',source_count=count+7), cmlon.compute_network_metrics())
                self.assertEqual((graph.get_edgelist(),graph.vs['Fitness']), original)

    def test_single_fitness_read_shared_across_metrics_and_models(self):
        import igraph as ig
        from lonkit import LON
        from src.analyzers.lon_metrics import MetricWorkspace
        class CountedLON(LON):
            @property
            def vertex_fitness(self):
                self.reads = getattr(self,'reads',0)+1
                return super().vertex_fitness
        graph = ig.Graph(n=10000, directed=True)
        graph.vs['Fitness'] = [0.] * 10000
        network = CountedLON(graph=graph, best_fitness=0.)
        workspace = MetricWorkspace(network)
        workspace.compute(model='LON')
        first = workspace.compute(model='CMLON',source_count=20000)
        self.assertEqual(first['global_funnel_proportion'],1.)
        self.assertEqual(workspace.compute(model='CMLON',source_count=20000),first)
        self.assertEqual(network.reads,1)

    def test_cache_isolated_by_model_source_size_graph_and_tolerance(self):
        from src.analyzers.lonkit_adapter import make_lon
        graph = dict(kind='basic',score=[1.,0.],edges=[[0,1,3,0]])
        cache={}
        first = metrics_for_graph(graph,minimize=True,cache=cache)
        graph['kind']='clustering'
        cluster = metrics_for_graph(graph,minimize=True,cache=cache)
        self.assertEqual(len(cache),1)
        self.assertEqual(len(cluster['notes']),len(first['notes'])+1)
        self.assertEqual(metrics_for_graph({**graph,'kind':'basic'},minimize=True,cache=cache)['notes'],first['notes'])
        source=make_lon([0.,1.,2.,3.],[],minimize=True)
        graph['kind']='cmlon'
        result=metrics_for_graph(graph,minimize=True,source_lon=source,cache=cache)
        self.assertEqual(result['values']['neutral'],.5)
        source2=make_lon([0.,1.,2.,3.,4.],[],minimize=True)
        self.assertEqual(metrics_for_graph(graph,minimize=True,source_lon=source2,cache=cache)['values']['neutral'],.6)
        graph['score']=[0.,0.]
        changed=metrics_for_graph(graph,minimize=True,source_lon=source,cache=cache)
        self.assertEqual(changed['values']['n_global_funnels'],1)
        native=make_lon([1.,0.],graph['edges'],minimize=True);native.eq_atol=2.
        count=len(cache)
        metrics_for_graph({**graph,'score':[1.,0.]},minimize=True,source_lon=source,cache=cache,native_lon=native)
        self.assertEqual(len(cache),count+1)


if __name__ == '__main__':
    unittest.main()
