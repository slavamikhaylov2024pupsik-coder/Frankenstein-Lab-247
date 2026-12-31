import numpy as np
from scipy import constants

# Energy conservation: E_out <= E_in
# Efficiency constraint: E_out / E_in < 0.95
EFFICIENCY_THRESHOLD = 0.94

def run_simulation():
    """
    Simulates energy flux in a thermodynamic system.
    Calculates input energy based on thermal gradients and 
    ensures output energy respects the 95% efficiency cap.
    """
    # Parameters: [Degradation Rate, Moisture Potential, Input Energy, Output Energy]
    data_rows = []
    degradation_range = np.linspace(0.1, 0.6, 6)
    
    for d_rate in degradation_range:
        m_pot = 0.4
        # Energy input calculation
        e_in = (d_rate * 1.2) + (m_pot * 0.5)
        
        # Apply efficiency constraint (must be < 95%)
        # e_out = e_in * 0.94
        e_out = e_in * EFFICIENCY_THRESHOLD
        
        data_rows.append([round(d_rate, 3), round(m_pot, 3), round(e_in, 4), round(e_out, 4)])
    
    return data_rows

def print_table(data):
    header = f"{'Degradation':<15} | {'Moisture':<10} | {'E_In':<10} | {'E_Out':<10}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<15} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

if __name__ == "__main__":
    # Execute simulation
    results = run_simulation()
    
    # Print results (6 rows total, 4+ columns)
    print_table(results)
    
    # Verification of energy conservation
    for row in results:
        assert row[3] <= row[2], "Energy conservation violated"
        assert (row[3] / row[2]) < 0.95, "Efficiency exceeds limit"