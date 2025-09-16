"""Functions used for visualization and characterization of networks."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def k_distrib(hist_list):
    """Calculate the normalized degree distribution for a sample of networks.

    This function takes a list of degree histograms for multiple networks
    and returns the normalized degree distribution for these samples.

    Parameters
    ----------
    hist_list : list of lists
        A list where each element is a degree distribution for a single
        network.

    Returns
    -------
    hist_norm : list
        The normalized degree distribution for the sample of networks.
    """
    # Founding the maximum list lenght
    max_len = max([len(item) for item in hist_list])

    # Filling the lists with zeros
    hist_list_expand = [
        np.array(item + [0] * (max_len - len(item))) for item in hist_list
    ]
    hist_sum = np.array([0] * max_len)

    for i in range(len(hist_list_expand)):
        hist_sum = hist_sum + hist_list_expand[i]

    hist_norm = np.array(hist_sum) / np.sum(hist_sum)
    return hist_norm


def plot_nodes(graph, pos, node_colormap=None, fig=None, ax=None, **kwargs):
    """Plot the nodes a 2D plane with optional coloring by degree.

    This function plots the nodes of a given graph using their positions
    provided in `pos`. Nodes can be colored according to their degree using a
    colormap, or plotted with a single color if `node_colormap` is set to
    False. The function returns the figure and axis objects, which can be used
    for further customization or saving.

    Parameters
    ----------
    graph : networkx.Graph
        The graph whose nodes are to be plotted.
    pos : dict
        A dictionary where keys are node identifiers and values are (x, y)
        coordinates.
    node_colormap : str or None, optional
        If "degree", nodes are colored according to their degree using the
        Viridis colormap. If "closeness_centrality", nodes are colored
        according to their closeness centrality. If "betweenness_centrality",
        nodes are colored according to their betweenness centrality. If None,
        nodes are plotted without a colormap. Default is None.
    fig : matplotlib.figure.Figure, optional
        A Matplotlib figure object. If None, a new figure is created. Default
        is None.
    ax : matplotlib.axes.Axes, optional
        A Matplotlib axes object. If None, a new axes is created. Default is
        None.
    **kwargs : dict
        Additional keyword arguments to pass to `ax.scatter()` for customizing
        the appearance of the nodes.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The Matplotlib figure object containing the plot.
    ax : matplotlib.axes.Axes
        The Matplotlib axes object containing the plot.
    """
    if fig is None or ax is None:
        fig, ax = plt.subplots(1, 1)

    x = [pos[node][0] for node in pos.keys()]
    y = [pos[node][1] for node in pos.keys()]

    if node_colormap is None:
        ax.scatter(x, y, **kwargs)
    else:
        if node_colormap == "degree":
            atrib = np.array([graph.degree[node] for node in pos.keys()])
        elif node_colormap == "closeness_centrality":
            centrality = nx.closeness_centrality(graph)
            atrib = np.array([centrality[node] for node in pos.keys()])
        elif node_colormap == "betweenness_centrality":
            centrality = nx.betweenness_centrality(graph)
            atrib = np.array([centrality[node] for node in pos.keys()])
        else:
            raise ValueError(f"Unknown node_colormap: {node_colormap}")

        norm = plt.Normalize(vmin=min(atrib), vmax=max(atrib))
        cmap = plt.cm.viridis
        ax.scatter(x, y, c=atrib, cmap=cmap, norm=norm, **kwargs)

    return fig, ax


def plot_edges(graph, pos, fig=None, ax=None, **kwargs):
    """Plot the edges of a graph on a 2D plane.

    This function plots the edges of a given graph using their positions
    provided in `pos`. Each edge is represented as a line between two nodes.
    The function returns the figure and axis objects, which can be used for
    further customization or saving.

    Parameters
    ----------
    graph : networkx.Graph
        The graph whose edges are to be plotted.
    pos : dict
        A dictionary where keys are node identifiers and values are (x, y)
        coordinates.
    fig : matplotlib.figure.Figure, optional
        A Matplotlib figure object. If None, a new figure is created. Default
        is None.
    ax : matplotlib.axes.Axes, optional
        A Matplotlib axes object. If None, a new axes is created. Default is
        None.
    **kwargs : dict
        Additional keyword
    """
    if fig is None or ax is None:
        fig, ax = plt.subplots(1, 1)

    for edge in graph.edges():
        x1, y1 = pos[edge[0]]
        x2, y2 = pos[edge[1]]
        ax.plot([x1, x2], [y1, y2], **kwargs)

    return fig, ax


def find_largest_component(graph):
    """."""
    largest_cc = graph.subgraph(
        max(nx.connected_components(graph), key=len)
    ).copy()
    return largest_cc


def find_all_components(graph):
    """."""
    all_c = [graph.subgraph(c).copy() for c in nx.connected_components(graph)]
    return all_c


def av_shortest_path_not_connected(graph):
    """."""
    if nx.is_connected(graph):
        return nx.average_shortest_path_length(graph)
    else:
        largest_cc = find_largest_component(graph)
        return nx.average_shortest_path_length(largest_cc)
