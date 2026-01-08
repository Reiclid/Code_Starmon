# core/brain.py

import torch
from configs.neuron_types import NEURON_TYPES, DT

class BrainCore:
    def __init__(self, total_neurons, device="cuda"):

        self.N = total_neurons
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Dynamic Values
        # Initial Volt in neurons
        self.v = torch.ones(self.N, device=self.device, dtype=torch.float32) * -65.0

        self.u = self.v * 0.2

        # (Bufer) What neurons is active is now - bool
        self.fired = torch.zeros(self.N, device=self.device, dtype=torch.bool)

        # Neirons Configs (a, b, c, d) - vectors
        # First it's default values - RS type neirons
        self.a = torch.ones(self.N, device=self.device) * NEURON_TYPES["RS"]["a"]
        self.b = torch.ones(self.N, device=self.device) * NEURON_TYPES["RS"]["b"]
        self.c = torch.ones(self.N, device=self.device) * NEURON_TYPES["RS"]["c"]
        self.d = torch.ones(self.N, device=self.device) * NEURON_TYPES["RS"]["d"]
        
        # Matrix Weights (Sinaps)
        # It's SPARSE metod, default is null
        self.weights = torch.sparse_coo_tensor(
            size=(self.N, self.N), 
            device=self.device, 
            dtype=torch.float32
        )

    def set_neurons_type(self, indices, type_name) -> None: 
        # Metod what change characteristic group neurons 
        # indices: list or range indexes
        # type_name: key from configs/neuron_types.py
        
        params = NEURON_TYPES[type_name]

        idx = torch.tensor(indices, device=self.device)

        self.a[idx] = params["a"]
        self.b[idx] = params["b"]
        self.c[idx] = params["c"]
        self.d[idx] = params["d"]

    def step(self, external_current: torch.Tensor | None = None) -> torch.BoolTensor:
        # General cycle phisics (1 tick time)
        # external_current: tensor [N], input flow from sensors

        if external_current is None:
            I = torch.zeros(self.N, device=self.device)
        else:
            I = external_current

        # INPUT SYNAPTIC FLOW
        # Multiply matriz weight on vector
        # fired -> float (1.0, 0.0)
        # Result [N] - how many flow came to each neurons from neighbors
        synaptic_current = torch.sparse.mm(self.weights, self.fired.float().unsqueeze(1)).squeeze()

        # Sum flow = outside (sensors) + synaptic (neighbors) + noise
        total_I = I + synaptic_current

        # Jizhakevich equation
        # v' = 0.04v^2 + 5v + 140 - u + I
        # u' = a(bv - u)

        v = self.v
        u = self.u

        # Do two step 0.5 dt each from stability
        # first step
        v = v + 0.5 * DT * (0.04 * v**2 + 5 * v + 140 - u + total_I)
        v = v + 0.5 * DT * (0.04 * v**2 + 5 * v + 140 - u + total_I)
        
        # Update U
        u = u + DT * (self.a * (self.b * v - u))

        # Spaics detection
        # Who crossed the threshold of 30 mv
        fired_now = (v >= 30.0)

        # Reser
        # If crossed -> v = c | u = u + d
        # Use mask fired_now for invironment update
        v[fired_now] = self.c[fired_now]
        u[fired_now] = u[fired_now] + self.d[fired_now]

        # Saving states back to self
        self.v = v
        self.u = u
        self.fired = fired_now

        return fired_now

    def get_state():
        pass