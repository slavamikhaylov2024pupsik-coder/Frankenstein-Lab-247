import numpy as np
from scipy.integrate import odeint
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, default