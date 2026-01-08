# core/brain.py

import torch
import math
from configs.neuron_types import NEURON_TYPES, DT, CONN_RULES, BRAIN_SPACE_DIM
from core.plasticity import apply_stdp_rule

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

        # trace activity
        self.trace = torch.zeros(self.N, device=self.device, dtype=torch.float32)

        # level dopamine
        self.dopamine = 0.5

        # Neirons Configs (a, b, c, d) - vectors
        # First it's default values - RS type neirons
        self.a = torch.ones(self.N, device=self.device) * NEURON_TYPES["RS"]["a"]
        self.b = torch.ones(self.N, device=self.device) * NEURON_TYPES["RS"]["b"]
        self.c = torch.ones(self.N, device=self.device) * NEURON_TYPES["RS"]["c"]
        self.d = torch.ones(self.N, device=self.device) * NEURON_TYPES["RS"]["d"]
        
        # coordinate neurons (x, y, z) in cube [0, 1]
        self.pos = torch.rand((self.N, 3), device=self.device) * BRAIN_SPACE_DIM

        # Save type neurons (0 - Global, 1 - Local) for logic
        # Default all 0
        self.neuron_types_indices = torch.zeros(self.N, device=self.device, dtype=torch.long)

        # hormones
        self.hormones = {'dopamine': 0.1, 'adrenaline': 0.0, 'serotonin': 0.0}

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

    def update_hormones(self, hormones_dict):
        self.hormones = hormones_dict

        self.dopamine = hormones_dict['dopamine']

    def step(self, external_current: torch.Tensor | None = None) -> torch.BoolTensor:
        # General cycle phisics (1 tick time)
        # external_current: tensor [N], input flow from sensors

        if external_current is None:
            I = torch.zeros(self.N, device=self.device)
        else:
            I = external_current
    
        adr_factor = 1.0 + (self.hormones['adrenaline'] * 1.0)
        I = I * adr_factor

        inhibition = self.hormones['serotonin'] * 5.0

        # INPUT SYNAPTIC FLOW
        # Multiply matriz weight on vector
        # fired -> float (1.0, 0.0)
        # Result [N] - how many flow came to each neurons from neighbors
        if self.weights is not None:
            synaptic_current = torch.sparse.mm(self.weights, self.fired.float().unsqueeze(1)).squeeze()

            # Sum flow = outside (sensors) + synaptic (neighbors) + noise
            total_I = I + synaptic_current - inhibition
        else:
            total_I = I
        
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

        # trace fades over time
        self.trace *= 0.95
        # if neuron spike trace is 1.0
        self.trace[fired_now] = 1.0

        apply_stdp_rule(self, learning_rate=0.05, dopamine=self.dopamine)

        return fired_now

    def init_spatial_connectivity(self):
        # Generate conectors base on types neurons and his distance

        print(f"📐 Розрахунок просторових зв'язків для {self.N} нейронів...")

        # List for build sparse matrix
        all_sources = []
        all_targets = []
        all_values = []

        # get mask for types neurons
        split_idx = int(self.N * CONN_RULES["GLOBAL_PYRAMIDAL"]["ratio"])

        # Indexes neurons
        global_indices = torch.arange(0, split_idx, device=self.device)
        local_indices = torch.arange(split_idx, self.N, device=self.device)

        # Generation Global conectors
        rule_g = CONN_RULES["GLOBAL_PYRAMIDAL"]

        n_global_conns = int(len(global_indices) * self.N * rule_g["probability"])
        print(f"   -> Створення {n_global_conns} глобальних зв'язків...")

        src_g = global_indices[torch.randint(0, len(global_indices), (n_global_conns,), device=self.device)]
        tgt_g = torch.randint(0, self.N, (n_global_conns,), device=self.device)

        all_sources.append(src_g)
        all_targets.append(tgt_g)

        # weight (positive)
        all_values.append(torch.full((n_global_conns,), rule_g["weight"], device=self.device))

        # Generation local connectors
        rule_l = CONN_RULES["LOCAL_INTERNEURON"]

        print(f"   -> Розрахунок дистанцій для локальних зв'язків (це може зайняти час)...")


        # Batch locals conctors 

        local_batch_size = 1000

        for i in range(0, len(local_indices), local_batch_size):
            # get batch locals neurons
            batch_src_indices = local_indices[i : i + local_batch_size]
            batch_pos = self.pos[batch_src_indices] # [batch, 3]

            # Calculate distance to ALL neurons in brain
            # dist = sqrt((x1-x2)^2 + ...)
            # cdist return matrix [batch_size, N]

            dists = torch.cdist(batch_pos, self.pos)

            # create mask who in radius
            within_radius = (dists < rule_l["radius"])

            # add randomed (probability)
            # connector create if in radius and get chance
            chance_mask = torch.rand_like(dists) < rule_l["probability"]
            final_mask = within_radius & chance_mask

            # get indexes (row - it's index inside batch, col - it's global index target) 
            rows, cols = torch.nonzero(final_mask, as_tuple=True)

            # translate rows back in global indexes 
            global_src = batch_src_indices[rows]

            all_sources.append(global_src)
            all_targets.append(cols)

            # weight 
            w_val = rule_l["weight"]
            if not rule_l["excitatory"]:
                w_val *= -1.0

            all_values.append(torch.full((len(rows),), w_val, device=self.device))
                     
        # put everything together
        total_src = torch.cat(all_sources)
        total_tgt = torch.cat(all_targets)
        total_val = torch.cat(all_values)

        indices = torch.stack([total_src, total_tgt])

        self.weights = torch.sparse_coo_tensor(
            indices, total_val, (self.N, self.N), device=self.device
        ).coalesce()
        print(f"✅ Просторова структура готова. Всього синапсів: {len(total_val)}")

        values = self.weights.values()

        max_allowed = rule_g["weight"]
        min_allowed = -1.0 * rule_l["weight"]

        values.clamp_(min=min_allowed, max=max_allowed)

        print("Unique weights:", torch.unique(values))
        print("Max weight:", values.max())

    def get_max_weight(self):
        if self.weights is None: return 0.0
        # .values() повертає всі ваги, .max() бере найбільшу
        return self.weights.values().max().item()