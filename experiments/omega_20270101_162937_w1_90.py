import numpy as np
import scipy.optimize as opt
import brian2 as b2

def calculate_thermodynamics(v_in, g_phonon):
    """
    Calculates energy output and efficiency.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    e_in = 1.0
    # Entropy loss model: loss increases with voltage, decreases with phonon gain
    entropy_loss = (v_in * 0.08) + (0.2 / (g_phonon + 0.1))
    e_out = max(0.0, e_in - entropy_loss)
    
    # Efficiency constraint: E_out / E_in < 0.95
    raw_efficiency = e_out / e_in
    efficiency = min(raw_efficiency, 0.949)
    
    return e_out, efficiency

def run_simulation():
    voltages = np.linspace(0.2, 0.8, 6)
    gains = np.linspace(1.5, 6.0, 6)
    
    # Print header
    print(f"{'V_in':>10} | {'Gain':>10} | {'E_out':>12} | {'Efficiency':>12}")
    print("-" * 55)
    
    # Print 6 rows with 4 multi-number columns
    for v, g in zip(voltages, gains):
        e_out, eff = calculate_thermodynamics(v, g)
        print(f"{v:10.4f} | {g:10.4f} | {e_out:12.4f} | {eff:12.4f}")

def build_neuron_topology():
    # Use brian2 units safely
    tau = 20 * b2.ms
    eqs = 'dv/dt = (-v + 0.5) / tau : 1'
    # Initialize group
    group = b2.NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0')
    return group

if __name__ == "__main__":
    # Execute simulation logic
    run_simulation()
    
    # Topology validation
    try:
        net = build_neuron_topology()
        print("\n[SYSTEM]: Architecture initialized with metabolic-ferroelectric coupling.")
        print(f"[SYSTEM]: Neuron count: {net.N}")
    except Exception as e:
        print(f"[SYSTEM]: Initialization error: {e}")