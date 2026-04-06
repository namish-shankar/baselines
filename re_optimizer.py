import random
import copy
import numpy as np
from utils import train_and_evaluate # Assuming this exists in your utils
from model import EvolvedNN
import torch.nn as nn

def create_model_from_config(config, input_dim, output_dim):
    layers = []
    in_dim = input_dim
    for size, act in zip(config["hidden_sizes"], config["activations"]):
        layers.append(nn.Linear(in_dim, size))
        layers.append(nn.ReLU() if act == "relu" else nn.Tanh())
        layers.append(nn.Dropout(config["dropout_rate"]))
        in_dim = size
    layers.append(nn.Linear(in_dim, output_dim))
    return EvolvedNN(layers)

def get_random_config(hyperparam_space):
    num_layers = random.randint(*hyperparam_space["num_hidden_layers"])
    return {
        "learning_rate": round(random.uniform(*hyperparam_space["learning_rate"]), 5),
        "batch_size": random.choice(hyperparam_space["batch_size"]),
        "dropout_rate": round(random.uniform(*hyperparam_space["dropout_rate"]), 2),
        "num_hidden_layers": num_layers,
        "hidden_sizes": [random.randint(*hyperparam_space["hidden_layer_size"]) for _ in range(num_layers)],
        "activations": [random.choice(hyperparam_space["activation"]) for _ in range(num_layers)],
        "optimizer": random.choice(hyperparam_space["optimizer"]),
    }

def mutate(parent_config, hyperparam_space):
    child_config = copy.deepcopy(parent_config)
    key_to_mutate = random.choice(list(hyperparam_space.keys()))

    if key_to_mutate == "num_hidden_layers":
        num_layers = random.randint(*hyperparam_space["num_hidden_layers"])
        child_config["num_hidden_layers"] = num_layers
        child_config["hidden_sizes"] = [random.randint(*hyperparam_space["hidden_layer_size"]) for _ in range(num_layers)]
        child_config["activations"] = [random.choice(hyperparam_space["activation"]) for _ in range(num_layers)]
    elif key_to_mutate == "hidden_layer_size":
        child_config["hidden_sizes"] = [random.randint(*hyperparam_space["hidden_layer_size"]) for _ in range(child_config["num_hidden_layers"])]
    elif key_to_mutate in ["learning_rate", "dropout_rate"]:
        lo, hi = hyperparam_space[key_to_mutate]
        child_config[key_to_mutate] = round(random.uniform(lo, hi), 2 if key_to_mutate == "dropout_rate" else 6)
    elif isinstance(hyperparam_space[key_to_mutate], list):
        child_config[key_to_mutate] = random.choice(hyperparam_space[key_to_mutate])
    return child_config

def run_regularized_evolution(hyperparam_space, train_loader, val_loader, input_dim, output_dim, cycles=30, pop_size=40, sample_size=10):
    """
    Implements Regularized Evolution (Aging Evolution).
    
    Args:
        cycles: Number of mutation/death cycles to run.
        pop_size: Size of the active population.
        sample_size: Size of the tournament selection pool.
    """
    population = [] # This will act as our queue (oldest at index 0)
    history = []    # To store progress per 'generation' (chunk of cycles)
    
    print(f"Initializing RE population of size {pop_size}...")
    
    # 1. Initialize Population
    for _ in range(pop_size):
        config = get_random_config(hyperparam_space)
        model = create_model_from_config(config, input_dim, output_dim)
        acc, prec, rec, f1, params, flops, lat, mem = train_and_evaluate(
            model, train_loader, val_loader,
            config['learning_rate'], config['optimizer'], input_dim
        )
        individual = {
            'chromosome': config, 'accuracy': acc, 'precision': prec,
            'recall': rec, 'f1': f1, 'size': params, 'flops': flops,
            'latency': lat, 'memory_mb': mem
        }
        population.append(individual)

    best_individual = max(population, key=lambda x: x['accuracy'])

    # 2. Main Evolution Loop
    for c in range(cycles):
        # Tournament Selection: Pick 'sample_size' random individuals
        sample = random.sample(population, min(sample_size, len(population)))
        parent = max(sample, key=lambda x: x['accuracy'])
        
        # Mutate to create a child
        child_config = mutate(parent['chromosome'], hyperparam_space)
        child_model = create_model_from_config(child_config, input_dim, output_dim)
        acc, prec, rec, f1, params, flops, lat, mem = train_and_evaluate(
            child_model, train_loader, val_loader,
            child_config['learning_rate'], child_config['optimizer'], input_dim
        )
        child = {
            'chromosome': child_config,
            'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
            'size': params, 'flops': flops, 'latency': lat, 'memory_mb': mem
        }
        
        # Add child to the end of the population (youngest)
        population.append(child)
        
        # Remove the oldest individual (index 0) - This is the "Regularized" part
        population.pop(0)
        
        # Update global best
        if child['accuracy'] > best_individual['accuracy']:
            best_individual = child

        # Track history (we treat each 'cycle' or group of cycles as a generation for plotting)
        # Here we save a snapshot of the current population metrics
        history.append(copy.deepcopy(population))
        
        if c % 5 == 0:
            print(f"RE Cycle {c}/{cycles} | Best Accuracy: {best_individual['accuracy']:.4f}")

    return best_individual['chromosome'], best_individual['accuracy'], history