import networkx as nx
import matplotlib.pyplot as plt
import pickle

with open("data/graph/graph.pkl", "rb") as f:
    G = pickle.load(f)

# lấy subgraph nhỏ để vẽ (to quá sẽ lag)
nodes = list(G.nodes)[:50]
subG = G.subgraph(nodes)

pos = nx.spring_layout(subG)

plt.figure(figsize=(10, 8))
nx.draw(subG, pos, with_labels=True, node_size=500, font_size=8)

edge_labels = nx.get_edge_attributes(subG, 'relation')
nx.draw_networkx_edge_labels(subG, pos, edge_labels=edge_labels)

plt.show()