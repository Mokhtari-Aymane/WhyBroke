import numpy as np

from src.discovery import edge_precision_recall, learn_graph
from src.simulator import NODES, ServiceSCM


def test_learned_graph_does_not_depend_on_metric_units() -> None:
    scm = ServiceSCM()
    healthy = scm.sample(2000, np.random.default_rng(7))
    rescaled = healthy.copy()
    rescaled["traffic"] = rescaled["traffic"] * 1000 + 5000
    rescaled["db"] = rescaled["db"] * 0.01 + 0.2

    learned = learn_graph(healthy, NODES)

    assert set(learn_graph(rescaled, NODES).edges) == set(learned.edges)
    assert edge_precision_recall(learned, scm.graph)[1] == 1.0


def test_constant_metric_gets_no_edges() -> None:
    healthy = ServiceSCM().sample(400, np.random.default_rng(7))
    healthy["cache"] = 3.0

    graph = learn_graph(healthy, NODES)

    assert graph.degree("cache") == 0
