from manager import CortexManager
from modules.sensory.noise import NoiseGenerator
import torch

def main():
    # create manager 
    manager = CortexManager()

    # create module
    # create noise for 100 neurons
    noise_sense = NoiseGenerator(name="RandomThoughts", neurons_count=100, intensity=400.0)

    # Add module in system
    manager.add_module(noise_sense)

    # build brain
    # He automatic select 100 neurons for noise + 400 hiden = 500 all
    manager.build_brain()

    # Start
    try:
        manager.run(steps=100000)
    except KeyboardInterrupt:
        print("Зупинено користувачем.")

if __name__ == "__main__":
    torch.cuda.empty_cache()
    main()



