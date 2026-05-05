import networkx as nx
import pickle
from typing import List, Tuple

class GraphStore:
    def __init__(self):
        self.G = nx.DiGraph()

    def add_edge(self, src: str, dst: str, relation: str):
        self.G.add_node(src)
        self.G.add_node(dst)
        self.G.add_edge(src, dst, relation=relation)

    def neighbors(self, node: str):
        return list(self.G.successors(node))

    def edge_label(self, u: str, v: str):
        return self.G[u][v].get("relation", "")

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.G, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            self.G = pickle.load(f)