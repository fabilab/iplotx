from typing import (
    Optional,
    Sequence,
)
from collections.abc import Hashable
import importlib
import numpy as np
import pandas as pd

from ....typing import (
    LayoutType,
)
from ...typing import (
    NetworkDataProvider,
    NetworkData,
)
from ....utils.internal import (
    _make_layout_columns,
)


class IGraphDataProvider(NetworkDataProvider):
    def __call__(
        self,
        layout: pd.DataFrame,
        vertex_labels: Optional[Sequence[str] | dict[Hashable, str] | pd.Series] = None,
        edge_labels: Optional[Sequence[str] | dict[str]] = None,
    ) -> NetworkData:
        """Create network data object for iplotx from an igraph object."""

        # Get layout (TODO: do we need a copy here?)
        vertex_df = layout.copy()
        ndim = vertex_df.shape[1]
        vertex_df.columns = _make_layout_columns(ndim)

        # Vertices are ordered integers, no gaps

        # Vertex labels
        # Recast vertex_labels=False as vertex_labels=None
        if np.isscalar(vertex_labels) and (not vertex_labels):
            vertex_labels = None
        if vertex_labels is not None:
            if np.isscalar(vertex_labels):
                vertex_df["label"] = vertex_df.index.astype(str)
            elif len(vertex_labels) != len(vertex_df):
                raise ValueError("Vertex labels must be the same length as the number of vertices.")
            else:
                vertex_df["label"] = vertex_labels

        # Edges are a list of tuples, because of multiedges
        tmp = []
        for edge in self.network.es:
            row = {"_ipx_source": edge.source, "_ipx_target": edge.target}
            row.update(edge.attributes())
            tmp.append(row)
        if len(tmp):
            edge_df = pd.DataFrame(tmp)
        else:
            edge_df = pd.DataFrame(columns=["_ipx_source", "_ipx_target"])
        del tmp

        # Edge labels
        if edge_labels is not None:
            if len(edge_labels) != len(edge_df):
                raise ValueError("Edge labels must be the same length as the number of edges.")
            edge_df["label"] = edge_labels

        network_data = {
            "vertex_df": vertex_df,
            "edge_df": edge_df,
            "directed": self.is_directed(),
            "ndim": ndim,
        }
        return network_data

    @staticmethod
    def check_dependencies() -> bool:
        return importlib.util.find_spec("igraph") is not None

    @staticmethod
    def graph_type():
        import igraph as ig

        return ig.Graph

    def is_directed(self):
        """Whether the network is directed."""
        return self.network.is_directed()

    def number_of_vertices(self):
        """The number of vertices/nodes in the network."""
        return self.network.vcount()

    def ensure_layout(self, layout: Optional[LayoutType]):
        """Ensure the layout for the network is viable.

        NOTE: Sugiyama generates additional vertices for edge routing. Those are discarded for now.
        """
        import igraph as ig

        network = self.network
        nvertices = self.number_of_vertices()

        if nvertices == 0:
            return []

        if layout is None:
            layout = network.layout("auto")
            layout = np.asarray(layout.coords)[:nvertices]

        elif isinstance(layout, str):
            if hasattr(network, layout):
                layout = network[layout]
            else:
                layout = network.layout(layout)
                layout = np.asarray(layout.coords)[:nvertices]

        if isinstance(layout, ig.layout.Layout):
            return layout.coords

        return layout
