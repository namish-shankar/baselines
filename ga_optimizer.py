# ga_optimizer.py

import numpy as np
import random

def _init_population(pop_size, space):
    pop = []
    for _ in range(pop_size):
        individual = {}
        for k, (lo, hi) in space.items():
            if isinstance(lo, float) or isinstance(hi, float):
                individual[k] = np.random.uniform(lo, hi)
            else:
                individual[k] = np.random.randint(lo, hi + 1)
        pop.append(individual)
    return pop


def _mutate(ind, space, mutation_rate):
    new_ind = ind.copy()
    for k, (lo, hi) in space.items():
        if random.random() < mutation_rate:
            if isinstance(lo, float) or isinstance(hi, float):
                new_ind[k] = np.random.uniform(lo, hi)
            else:
                new_ind[k] = np.random.randint(lo, hi + 1)
    return new_ind


def _crossover(p1, p2):
    child = {}
    for k in p1:
        child[k] = p1[k] if random.random() < 0.5 else p2[k]
    return child


def _select(pop, scores, k=3):
    selected = random.sample(list(zip(pop, scores)), k)
    selected.sort(key=lambda x: x[1])
    return selected[0][0]


def evolve(
    fitness_fn,
    space,
    generations=20,
    pop_size=20,
    mutation_rate=0.1,
    crossover_rate=0.8,
    elitism=2,
):
    pop = _init_population(pop_size, space)
    best_ind = None
    best_score = float("inf")

    for gen in range(generations):
        scores = [fitness_fn(ind) for ind in pop]

        # track best
        for ind, sc in zip(pop, scores):
            if sc < best_score:
                best_score = sc
                best_ind = ind

        # sort population
        sorted_pairs = sorted(zip(pop, scores), key=lambda x: x[1])
        pop = [p for p, _ in sorted_pairs]

        new_pop = pop[:elitism]

        while len(new_pop) < pop_size:
            p1 = _select(pop, scores)
            p2 = _select(pop, scores)

            if random.random() < crossover_rate:
                child = _crossover(p1, p2)
            else:
                child = p1.copy()

            child = _mutate(child, space, mutation_rate)
            new_pop.append(child)

        pop = new_pop

    return best_ind, best_score