import numpy as np
import networkx as nx
import pandas as pd

def simulate_network():
    # Create a random graph using networkx
    G = nx.erdos_renyi_graph(n=10, p=0.3, seed=42)
    
    # Calculate centrality metrics
    degree = dict(G.degree())
    betweenness = nx.betweenness_centrality(G)
    closeness = nx.closeness_centrality(G)
    
    # Store in a structured format
    data = []
    for node in G.nodes():
        data.append({
            "Node": node,
            "Degree": degree[node],
            "Betweenness": round(betweenness[node], 4),
            "Closeness": round(closeness[node], 4),
            "Status": "Active" if degree[node] > 2 else "Idle"
        })
    
    # Create and print table
    df = pd.DataFrame(data)
    print(df.to_string(index=False))

if __name__ == "__main__":
    simulate_network()