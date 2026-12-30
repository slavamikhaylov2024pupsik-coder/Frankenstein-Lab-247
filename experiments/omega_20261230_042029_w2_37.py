import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Parameters for the physical battery model with non-linear degradation
class ExtremeBatterySystem:
    def __init__(self, capacity_Ah=10.0, internal_resistance=0.05):
        self.capacity = capacity_Ah
        self.R0 = internal_resistance
        self.E_in = 0.0
        self.E