import numpy as np
from brian2 import prefs, NeuronGroup, run, ms

# Fix Brian2 initialization by setting prefs before imports if necessary
prefs.codegen.target = 'numpy'

def simulate_neural_flux():
    nodes = 10
    eff_base = 0.945
    # Use numpy for efficient calculation
    noise = np.random.normal(0, 0.005, nodes)
    
    header = ["Node_ID", "Mag_Field_T", "Pore_Pres_MPa", "Spike_Freq_Hz", "Eff_Rate"]
    table = [header]
    
    for i in range(nodes):
        efficiency = eff_base - abs(noise[i])
        row = [
            i, 
            round(0.5 + i*0.01, 3), 
            round(10.0 + i*0.2, 2), 
            round(15.0 + i*0.5, 2), 
            round(efficiency, 4)
        ]
        table.append(row)
    return table

def print_table(data):
    # Ensure formatting handles the header and rows correctly
    fmt = "{:<8} {:<12} {:<15} {:<15} {:<10}"
    for row in data:
        print(fmt.format(*[str(x) for x in row]))

# Execute simulation
data = simulate_neural_flux()
print_table(data)

# Berry flux calculation using numpy
def calculate_berry_flux(S, flux=1.0):
    return flux * (1 - np.exp(-S))

print(f"\nCalculated Berry Flux Magnitude: {calculate_berry_flux(0.75):.4f}")