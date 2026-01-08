# core/plasticity.py
import torch

def apply_stdp_rule(brain, learning_rate=0.01, dopamine=1.0):
    # brain: object BrainCore
    # learning_rate: based speed learning
    # dopamine: level dopamine

    # if dopamine null or don't spike
    if dopamine <= 0.001 or not brain.fired.any():
        return
    
    indices = brain.weights.indices()
    values = brain.weights.values()

    # Unpackege indexes
    pre_synaptic_idx = indices[0] # Indexes neurons Source
    post_synaptic_idx = indices[1] # Indexes neurons Target

    # logic LTP (Long-Term Potentiation
    # search sinaptic where target spike in this step
    # brain.fired[post_synaptic_idx] return True for these conectors who target to active neurons
    active_connections_mask = brain.fired[post_synaptic_idx]

    if active_connections_mask.any():
        # see on memory (trace) source for this conectors
        # pre_synaptic_idx[active_connections_mask] - it's ID source for active conectors

        relevant_traces = brain.trace[pre_synaptic_idx[active_connections_mask]]

        # calculate power (Delta)
        delta = learning_rate * dopamine * relevant_traces

        # update weight (only for activity conectors)
        values[active_connections_mask] += delta

        # Weight restrictions
        values.clamp_(0.0, 100.0)

