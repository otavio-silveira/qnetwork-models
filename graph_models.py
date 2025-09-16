"""Script that generates quantum internet network models."""

import math
from itertools import combinations

import networkx as nx
import numpy as np


def waxman_samurai(nr_nodes, radius, alpha_l, beta, gamma, n_p, seed=None):
    """Generate two random graphs using a variant of the Waxman model.

    The first graph represents a fiber network and the other a photonic
    network. The function generates a graph `g_fiber` based on a probabilistic
    model where nodes are positioned randomly within a disk of a specified
    radius, and edges are created between pairs of nodes with probability
    depending on their distance. A second graph `g_photonic` is then derived
    from `g_fiber`, where each edge in `g_fiber` has a probability of being
    added to `g_photonic` based on additional parameters related to photonic
    interactions.

    Parameters
    ----------
    nr_nodes : int
        Number of nodes in the graph.
    radius : float
        The radius of the disk within which nodes are randomly positioned.
    alpha_l : float
        A scaling factor for the distance between nodes, affecting the
        probability of edge formation in `g_fiber`.
    beta : float
        The base probability factor for edge formation in `g_fiber`.
    gamma : float
        A parameter controlling the probability of edge formation in
        `g_photonic` relative to `g_fiber`.
    n_p : int
        A parameter related to the photonic network, influencing the
        probability of edge formation in `g_photonic`.
    seed : int, optional
        Seed for the random number generator to ensure reproducibility of the
        graph construction. Defaults to None.

    Returns
    -------
    g_fiber : networkx.Graph
        A graph representing the fiber network.
    g_photonic : networkx.Graph
        A graph representing the photonic network, derived from `g_fiber`.
    """
    g_fiber = nx.empty_graph(nr_nodes)
    g_photonic = nx.empty_graph(nr_nodes)

    rng = np.random.default_rng(seed)
    radius_rand = np.sqrt(rng.uniform(0, radius**2, nr_nodes))
    theta_rand = rng.uniform(0, 2 * np.pi, nr_nodes)
    pos_x = radius_rand * np.cos(theta_rand)
    pos_y = radius_rand * np.sin(theta_rand)
    pos = {node: (pos_x[node], pos_y[node]) for node in g_fiber}

    nx.set_node_attributes(g_fiber, pos, "pos")
    nx.set_node_attributes(g_photonic, pos, "pos")

    metric = math.dist

    def distance(u, v):
        return metric(pos[u], pos[v])

    def should_join(pair):
        return rng.random() < beta * np.exp(-distance(*pair) / (alpha_l))

    g_fiber.add_edges_from(filter(should_join, combinations(g_fiber, 2)))

    for edge in g_fiber.edges:
        d_uv = distance(edge[0], edge[1])
        p_uv = _p_photon(d_uv, gamma, n_p)
        p = rng.random()
        if p_uv >= p:
            g_photonic.add_edge(*edge)

    return g_fiber, g_photonic


def soares_samurai(n, m, radius, alpha_a, gamma, n_p, seed=None):
    """Generate two random graphs using a variant of the Soares et al. model.

    The first graph represents a fiber network and the other a photonic
    network. The function creates a graph `g_f` where nodes are positioned
    randomly within a disk of a specified radius, and edges are formed between
    nodes according to a preferential attachment rule that considers both the
    degree of the nodes and their physical distance. A second graph `g_p` is
    derived from `g_f`, where edges are selected based on a photonic
    interaction probability.

    Parameters
    ----------
    n : int
        Number of nodes in the graph.
    m : int
        Number of edges to attach from a new node to existing nodes.
    radius : float
        The radius of the disk within which nodes are randomly positioned.
    alpha_a : float
        Exponent parameter for the distance in the preferential attachment
        rule. It influences how strongly distance affects the probability of
        edge formation.
    gamma : float
        A parameter controlling the probability of edge formation in the
        photonic network `g_p`.
    n_p : int
        A parameter influencing the photonic interaction probability for
        forming edges in `g_p`.
    seed : int, optional
        Seed for the random number generator to ensure reproducibility of the
        graph construction. Defaults to None.

    Returns
    -------
    g_f : networkx.Graph
        A graph representing the fiber optics network, constructed using
        preferential attachment with a distance-based modification.
    g_p : networkx.Graph
        A graph representing the photonic network, derived from `g_f` based
        on photonic interaction probabilities.
    """
    # Exceptions in the code
    if m < 1 or m >= n:
        raise Exception("network must have m >= 1 and m < n")

    if alpha_a < 0:
        raise Exception("alpha_a must satisfy alpha_a >= 0")

    # Positioning of nodes
    rng = np.random.default_rng(seed)
    radius_rand = np.sqrt(rng.uniform(0, radius**2, n))
    theta_rand = rng.uniform(0, 2 * np.pi, n)
    pos_x = radius_rand * np.cos(theta_rand)
    pos_y = radius_rand * np.sin(theta_rand)
    pos = np.vstack([pos_x, pos_y]).T

    g_f = nx.complete_graph(m + 1)  # fiber optics network

    # Positioning of incoming nodes
    for new_node in range(m + 1, n):
        """
        Attach the incoming nodes according to a preferential attachment rule.
        The 'chosen' list is comprised of selected nodes that have not been
        chosen more than once.
        """
        degrees = np.array(g_f.degree())[:, 1]
        dist = pos[:new_node] - pos[new_node]
        r_ij = np.sqrt(np.sum(dist**2, axis=1)) ** (-alpha_a)
        prob = degrees * r_ij
        prob_norm = prob / np.sum(prob)  # Normalized probability

        chosen = rng.choice(
            list(g_f.nodes), size=m, replace=False, p=prob_norm
        )
        for node in chosen:
            g_f.add_edge(node, new_node)

    # Creates the photonic network from fiber optics network
    g_p = nx.Graph()
    g_p.add_nodes_from(g_f.nodes())

    # Sets a graph attribute called "pos"
    pos = {node: (pos_x[node], pos_y[node]) for node in range(n)}
    nx.set_node_attributes(g_f, pos, name="pos")
    nx.set_node_attributes(g_p, pos, name="pos")

    metric = math.dist

    def dist(u, v):
        return metric(pos[u], pos[v])

    for edge in g_f.edges:
        d_uv = dist(edge[0], edge[1])
        p_uv = _p_photon(d_uv, gamma, n_p)
        p = rng.random()
        if p_uv >= p:
            g_p.add_edge(*edge)

    return g_f, g_p


def scale_free_on_disc(
    n, radius, scale, exponent, gamma, n_p, k_domain=(2, 1e4), seed=None
):
    """Generate two random graphs using a scale-free model in a disc.

    The first graph represents a fiber network and the other a photonic
    network. Each node is assigned a target degree sampled from a power-law
    distribution P(k) propto k^{-exponent}, bounded between `k_domain[0]` and
    `k_domain[1]`. A second graph `g_p` is derived from `g_f`, where edges are
    selected based on a photonic interaction probability.

    Parameters
    ----------
    n : int
        Number of nodes in the graph.
    radius : float
        Radius of the disc within which nodes are randomly placed.
    scale : float
        Scaling factor for the connection radius of each node, proportional to
        sqrt(k), where k is the target degree of the node.
    exponent : float
        Exponent of the power-law distribution governing node degrees.
    gamma : float
        A parameter controlling the probability of edge formation in the
        photonic network `g_p`.
    n_p : int
        A parameter influencing the photonic interaction probability for
        forming edges in `g_p`.
    k_domain : tuple of (int, int), optional
        Minimum and maximum allowed node degree when sampling from the
        power-law distribution. Defaults to (2, 1e4).
    seed : int, optional
        Seed for the random number generator to ensure reproducibility of the
        graph construction. Defaults to None.

    Returns
    -------
    g_f : networkx.Graph
        A graph representing the fiber optics network, constructed based in a
        scale-free model.
    g_p : networkx.Graph
        A graph representing the photonic network, derived from `g_f` based
        on photonic interaction probabilities.
    """
    rng = np.random.default_rng(seed)
    m, K = k_domain

    def _generate_connectivity(random_val):
        """Cumulative distribution function for P(k)=Ck^{-exponent}."""
        k = round(m * (1 - random_val) ** (1 / (1 - exponent)))
        return min(max(k, m), K)

    radius_rand = np.sqrt(rng.uniform(0, radius**2, n))
    theta_rand = rng.uniform(0, 2 * np.pi, n)
    pos_x = radius_rand * np.cos(theta_rand)
    pos_y = radius_rand * np.sin(theta_rand)
    pos = np.vstack([pos_x, pos_y]).T

    random_list = rng.random(pos.shape[0])
    connectivity = [_generate_connectivity(val) for val in random_list]

    g_f = nx.Graph()
    for i, pos_i in enumerate(pos):
        g_f.add_node(i, pos=pos_i, k=connectivity[i])

    for i, pos_i in enumerate(pos):
        k_i = connectivity[i]
        r_i = scale * np.sqrt(k_i)
        distances = np.linalg.norm(pos - pos_i, axis=1)

        neighbors = np.argsort(distances)
        neighbors = neighbors[
            (distances[neighbors] <= r_i) & (distances[neighbors] > 0)
        ]

        for j in neighbors:
            if g_f.degree[i] < k_i and g_f.degree[j] < connectivity[j]:
                g_f.add_edge(i, j)

    g_p = nx.Graph()
    g_p.add_nodes_from(g_f.nodes())

    pos = {i: (x, y) for i, (x, y) in enumerate(pos)}
    nx.set_node_attributes(g_f, pos, "pos")
    nx.set_node_attributes(g_p, pos, "pos")

    for u, v in g_f.edges:
        d_uv = math.dist(pos[u], pos[v])
        p_uv = _p_photon(d_uv, gamma, n_p)
        p = rng.random()
        if p_uv >= p:
            g_p.add_edge(u, v)

    return g_f, g_p


def _p_photon(d, gamma, n_p):
    """."""
    return 1 - (1 - _transmissivity(d, gamma)) ** n_p


def _transmissivity(d, gamma):  # noqa: F811
    """."""
    return 10 ** (-gamma * d / 10)
