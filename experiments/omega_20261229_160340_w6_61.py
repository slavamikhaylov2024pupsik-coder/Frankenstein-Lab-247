import numpy as np

# Physical parameters for the regenerative cycle
steps = 10
degradation = np.linspace(0.1, 0.9, steps)
e_harvest = 0.95 * (1 - degradation) * 0.92 
s_res = 0.94 * (1 - np.exp(-degradation * 2))
stable_state = np.round(1 - (degradation * 0.1), 3)

# Data structure using numpy arrays instead of pandas
data = np.array([
    range(1, steps + 1),
    np.round(degradation, 2),
    np.round(e_harvest, 3),
    np.round(s_res, 3),
    stable_state
]).T

# Print table using formatted strings
header = f"{'Step':<6} | {'Degrad':<8} | {'Harvest':<8} | {'Restore':<8} | {'Stable':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{int(row[0]):<6} | {row[1]:<8.2f} | {row[2]:<8.3f} | {row[3]:<8.3f} | {row[4]:<8.3f}")

# SMILES representation
smiles_unit = "C[Si](C)(O[Si](C)(C)O)O[Si](C)(C)C"
print(f"\nCore Molecular Motif: {smiles_unit}")

def validate_stability(efficiency_array):
    # Verify no value exceeds the 95% efficiency ceiling
    return np.all(efficiency_array < 0.95)

print(f"\nStability Check Passed: {validate_stability(e_harvest)}")