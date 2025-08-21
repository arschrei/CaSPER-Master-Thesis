from causal_diagrams.Causal_Diagram import CausalDiagram

# ----------------- (1) Causal diagram for observed attributes -----------------

def create_causal_diagram(attr_observed = ['Y', 'A1', 'A2', 'X1', 'X2', 'X3', 'X4', 'M'],
                          rel_observed=[('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'),
                                        ('X2', 'Y'), ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'),
                                        ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')]):
    """
    Create a causal diagram for observed and unobserved attributes.
    The diagram includes relationships between sensitive attributes, observed variables, and a target variable.
    The diagram is saved as a graph file and a plot.
    """
    # Initialize the causal diagram
    causal_diagram = CausalDiagram()

    # Add nodes and edges to the diagram
    for node in attr_observed:
        causal_diagram.add_node(node)

    for edge in rel_observed:
        causal_diagram.add_edge(edge[0], edge[1])

    # Write the graph to a file
    causal_diagram.write_graph('causal_diagram')

    return causal_diagram

# ----------------- (2) Causal diagram for observed and unobserved attributes -----------------

def create_causal_diagram_unobserved(attr_observed = ['Y', 'A1', 'A2', 'X1', 'X2', 'X3', 'X4', 'M'],
                                     rel_observed=[('A1', 'Y'), ('A1', 'X1'), ('A1', 'X2'), ('X1', 'Y'),
                                                   ('X2', 'Y'), ('A2', 'Y'), ('A2', 'X3'), ('A2', 'M'),
                                                   ('X3', 'Y'), ('M', 'X4'), ('X4', 'Y')],
                                    attr_unobserved = ['U', 'U_Y', 'U_A1', 'U_A2', 'U_X1',
                                                       'U_X2', 'U_X3', 'U_X4', 'U_M'],
                                    rel_unobserved = [('U_Y', 'Y'), ('U_A1', 'A1'), ('U_A2', 'A2'),
                                                      ('U_X1', 'X1'), ('U_X2', 'X2'), ('U_X3', 'X3'),
                                                      ('U_X4', 'X4'), ('U_M', 'M'), ('U', 'M'), ('U','X4')]):
    """
    Create a causal diagram for observed and unobserved attributes.
    The diagram includes relationships between sensitive attributes, observed variables, unobserved variables, and a target variable.
    The diagram is saved as a graph file and a plot.
    """
    # Initialize the causal diagram
    causal_diagram = CausalDiagram()

    # Add nodes and edges to the diagram
    for node in attr_observed + attr_unobserved:
        causal_diagram.add_node(node)

    for edge in rel_observed + rel_unobserved:
        causal_diagram.add_edge(edge[0], edge[1])

    # Write the graph to a file
    causal_diagram.write_graph('causal_diagram_unobserved')

    return causal_diagram

if __name__ == "__main__":
    # Create causal diagrams
    causal_diagram = create_causal_diagram()
    causal_diagram_unobserved = create_causal_diagram_unobserved()
    print("[INFO] Causal diagrams created and saved successfully.")