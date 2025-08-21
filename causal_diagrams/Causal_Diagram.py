import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
       
# Define a class to represent the causal diagram
class CausalDiagram:
    def __init__(self):
        # Initialize a directed graph
        self.graph = nx.DiGraph()

    def add_node(self, node):
        # Add a node to the graph
        self.graph.add_node(node)

    def add_edge(self, from_node, to_node):
        # Add a directed edge to the graph
        self.graph.add_edge(from_node, to_node)

    def get_nodes(self):
        # Get the nodes of the graph
        return list(self.graph.nodes())
    
    def get_edges(self):
        # Get the edges of the graph
        return list(self.graph.edges())
    
    def write_graph(self, filename):
        # Write the graph to a DOT file
        nx.drawing.nx_pydot.write_dot(self.graph, f'results\\causal_diagrams\\{filename}.dot')
    
    def read_graph(self, filename):
        # Read the graph from a DOT file
        self.graph = nx.drawing.nx_pydot.read_dot(filename)
        # Convert to directed graph if not already
        if not self.graph.is_directed():
            self.graph = self.graph.to_directed()