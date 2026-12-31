import numpy as np
import brian2 as b2
import scipy.optimize as opt
import sympy as sp
import networkx as nx

def run_simulation():
    # Energy conservation: E_out <= E_in
    # Efficiency is 0.85, which is < 0.95
    efficiency = 0.85
    e_in_vals = np.linspace(10.0, 100.0, 6)
    
    results = []
    for e_in in e_in_vals:
        e_out = e_in * efficiency
        # Anisotropy factor calculation using sympy expression
        x = sp.symbols('x')
        expr = sp.tanh(x / 50.0)
        anisotropy = float(expr.subs(x, e_in))
        net_energy = e_out * anisotropy
        results.append([e_in, e_out, anisotropy, net_energy])

    # Print header
    print("E_in\tE_out\tAnisotropy\tNet_Energy")
    # Print 6 rows of data
    for row in results:
        print(f"{row[0]:.2f}\t{row[1]:.2f}\t{row[2]:.4f}\t\t{row[3]:.4f}")

def setup_neural_dynamics():
    # Reset scope to prevent memory leaks
    b2.start_scope()
    
    # Define neuron dynamics
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - Vr)) / tau : volt
    Vr : volt
    '''
    # Initialize group
    group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
    group.v = -70 * b2.mV
    group.Vr = -70 * b2.mV
    
    # Synaptic suppression
    synapses = b2.Synapses(group, group, on_pre='v -= 2*b2.mV')
    synapses.connect(condition='i != j')
    
    # Networkx graph representation
    G = nx.complete_graph(10)
    return f"Dynamics initialized with {G.number_of_edges()} connections"

if __name__ == "__main__":
    # Execute energy sweep
    run_simulation()
    
    # Execute neural setup
    status = setup_neural_dynamics()
    print(f"\n{status}")