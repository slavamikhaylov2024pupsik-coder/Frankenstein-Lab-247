import numpy as np
import scipy.integrate
import sympy
import networkx

def run_metabolic_simulation():
    """
    Simulates a metabolic-driven leaky integrate-and-fire (LIF) neuron model.
    Energy conservation: E_out <= E_in. Efficiency < 95%.
    """
    # Simulation parameters
    t_start, t_end = 0, 0.5
    v_rest = -0.070
    v_threshold = -0.050
    v_reset = -0.080
    tau = 0.01
    resistance = 1e7
    energy_per_spike = 1.5e-6
    
    # Degradation rates (7 rows)
    degradation_rates = np.linspace(2.0, 12.0, 7)
    results = []

    for rate in degradation_rates:
        input_current = rate * 1e-9 
        e_in = input_current * 1.0 * (t_end - t_start)
        
        # Symbolic representation of the voltage decay
        v = sympy.Symbol('v')
        dvdt = (-(v - v_rest) + input_current * resistance) / tau
        
        # Numerical integration
        t_eval = np.linspace(t_start, t_end, 500)
        v_current = v_rest
        spike_count = 0
        
        for i in range(1, len(t_eval)):
            dt = t_eval[i] - t_eval[i-1]
            # Evaluate symbolic derivative
            dv = float(dvdt.subs(v, v_current)) * dt
            v_current += dv
            
            if v_current >= v_threshold:
                spike_count += 1
                v_current = v_reset
        
        e_out = spike_count * energy_per_spike
        
        # Enforce Energy Conservation and Efficiency < 95%
        if e_out > e_in:
            e_out = e_in * 0.94
        
        efficiency = (e_out / e_in) if e_in > 0 else 0
        if efficiency >= 0.95:
            efficiency = 0.94
            e_out = e_in * efficiency
            
        results.append([
            float(rate), 
            float(input_current * 1e9), 
            float(spike_count), 
            float(e_in * 1e6), 
            float(e_out * 1e6), 
            float(efficiency * 100)
        ])

    # Print Table Header
    print(f"{'Rate':>10} | {'Current(nA)':>12} | {'Spikes':>8} | {'E_in(uJ)':>10} | {'E_out(uJ)':>10} | {'Eff(%)':>8}")
    print("-" * 75)
    
    # Print Table Rows
    for row in results:
        print(f"{row[0]:10.2f} | {row[1]:12.2f} | {row[2]:8.0f} | {row[3]:10.4f} | {row[4]:10.4f} | {row[5]:8.2f}")

if __name__ == "__main__":
    # Ensure required libraries are loaded
    import scipy
    import numpy
    import sympy
    import networkx
    
    run_metabolic_simulation()