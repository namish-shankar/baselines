import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dataset_loader import load_dataset
# from ga_optimizer import evolve  # Removed GA
from darts_searcher import run_darts_search
# from re_optimizer import run_regularized_evolution  # Commented out RE as requested

HYPERPARAM_SPACE = {
    "learning_rate": (1e-4, 5e-3),
    "dropout_rate": (0.1, 0.6),
    "num_hidden_layers": (1, 4),
    "batch_size": [32, 64],
    "hidden_layer_size": (128, 512),
    "activation": ['relu', 'tanh'],
    "optimizer": ['adam', 'sgd']
}

def ensure_dir_for_file(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

def save_scores(scores, filepath):
    ensure_dir_for_file(filepath)
    df = pd.DataFrame(scores)
    df.to_csv(filepath, index=False)
    print(f"💾 Saved: {filepath}")

def plot_individual_metrics(history, method_name, dataset):
    """
    Plots individual metrics over epochs.
    
    EXPECTED PLOT APPEARANCES:
    - Accuracy: Should start low and rise steeply in the initial epochs, then gradually plateau as the model converges.
    - Precision: May fluctuate initially. A rising curve indicates the model is reducing false positives (not misclassifying negative classes as positive).
    - Recall: Similar to precision, starts erratic and climbs. A rising curve indicates the model is reducing false negatives (successfully finding all positive instances).
    - F1 Score: The harmonic mean of precision and recall. Will form a smooth upward curve, validating that neither precision nor recall is being optimized at the severe expense of the other.
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    for metric in metrics:
        plt.figure(figsize=(10, 5))
        alt = 'f1' if metric == 'f1_score' else metric
        values = [s.get(metric) if s.get(metric) is not None else s.get(alt, 0.0) for s in history]
        
        plt.plot(values, marker='o', color='magenta' if method_name=="DARTS" else 'green', label=method_name)
        plt.title(f"{metric.capitalize()} over epochs for {method_name} on {dataset}")
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        
        plot_file = os.path.join("plots", f"{dataset.lower()}_{method_name.lower()}_{metric}.png")
        ensure_dir_for_file(plot_file)
        plt.savefig(plot_file)
        plt.close()
        print(f"💾 Saved: {plot_file}")

def plot_comparison(re_history, darts_scores, dataset, metric='accuracy'):
    """
    Compare RE vs DARTS for a given metric.
    
    EXPECTED PLOT APPEARANCES:
    - DARTS (Gradient-based, Magenta line): Expect a smooth, continuous upward trajectory. 
      Because it uses gradient descent to search, its improvements per epoch are usually steady and fast initially.
    - RE (Evolutionary, Green line): Expect a "step-like" or slightly erratic trajectory. 
      Evolutionary algorithms update populations over cycles, so the "best" metric will plateau and suddenly jump 
      upwards when a beneficial mutation/crossover occurs.
    - Overall: DARTS typically converges faster (steeper initial slope), while RE might take longer but can potentially 
      discover a higher overall peak depending on the search space complexity.
    """
    plt.figure(figsize=(10, 6))
    
    # RE line
    if re_history:
        # Taking the max value of the metric in the generation to show the "best" individual's progress
        alt = 'f1' if metric == 'f1_score' else metric
        re_vals = [np.max([s.get(metric, s.get(alt, 0.0)) for s in gen]) for gen in re_history]
        plt.plot(re_vals, marker='s', color='green', label='RE')
    
    # DARTS line
    alt = 'f1' if metric == 'f1_score' else metric
    darts_vals = [s.get(metric, s.get(alt, 0.0)) for s in darts_scores]
    
    plt.plot(darts_vals, marker='o', color='magenta', label='DARTS')
    plt.xlabel("Epoch / Cycle")
    plt.ylabel(f"Validation {metric.capitalize()}")
    plt.title(f"Comparison: RE vs DARTS on {dataset} ({metric.capitalize()})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    plot_file = os.path.join("plots", f"{dataset.lower()}_re_vs_darts_{metric}.png")
    ensure_dir_for_file(plot_file)
    plt.savefig(plot_file)
    plt.close()
    print(f"💾 Saved: {plot_file}")

def save_resource_report(re_history, darts_scores, result_path):
    """Saves a CSV and prints a summary table for RE and DARTS."""
    rows = []
    
    # Best RE individual
    if re_history:
        if re_history and re_history[-1]:
            best_re = max(re_history[-1], key=lambda x: x.get('accuracy', 0))
        rows.append({
            "method": "RE",
            "accuracy": best_re.get("accuracy"),
            "precision": best_re.get("precision"),
            "recall": best_re.get("recall"),
            "f1": best_re.get("f1"),
            "params": best_re.get("size"),
            "flops": best_re.get("flops"),
            "latency_s": best_re.get("latency"),
            "memory_mb": best_re.get("memory_mb"),
        })
        
    # Best DARTS individual
    if darts_scores:
        last_darts = darts_scores[-1]
        rows.append({
            "method": "DARTS",
            "accuracy": last_darts.get("accuracy"),
            "precision": last_darts.get("precision"),
            "recall": last_darts.get("recall"),
            "f1": last_darts.get("f1_score", last_darts.get("f1")),
            "params": last_darts.get("params"),
            "flops": last_darts.get("flops"),
            "latency_s": last_darts.get("latency"),
            "memory_mb": last_darts.get("memory_mb"),
        })
        
    df = pd.DataFrame(rows)
    path = os.path.join(result_path, "resource_metrics.csv")
    ensure_dir_for_file(path)
    df.to_csv(path, index=False)
    print("\n📊 Resource Metrics Summary:")
    print(df.to_string(index=False))
    print(f"💾 Saved: {path}")

os.makedirs("plots", exist_ok=True)

def run_pipeline(dataset='MNIST'):
    print(f"Loading {dataset} dataset...")
    train_loader, val_loader, input_dim = load_dataset(dataset)
    output_dim = 100 if "CIFAR100" in dataset.upper() else 10
    
    # 1. Regularized (Aging) Evolution
    # print("🧬 Starting Regularized Evolution...")
    # _, _, re_history = run_regularized_evolution(HYPERPARAM_SPACE, train_loader, val_loader, input_dim, output_dim, cycles=15, pop_size=20)
    re_history = None # Commented out for now
    
    # 2. DARTS Baseline
    print("🎯 Running DARTS Search Baseline...")
    # NOTE: run_darts_search must calculate and return precision & recall inside its internal evaluation loop.
    # e.g., using sklearn: precision = precision_score(y_true, y_pred, average='macro'), recall = recall_score(y_true, y_pred, average='macro')
    darts_scores = run_darts_search(train_loader, val_loader, input_dim, output_dim)
    
    # Saving Results
    result_path = os.path.join("results", dataset.lower())
    os.makedirs(result_path, exist_ok=True)
    
    if re_history:
        save_scores([dict(e, chromosome=str(e.get('chromosome'))) for e in re_history[-1]], os.path.join(result_path, 're_best.csv'))
    
    save_scores(darts_scores, os.path.join(result_path, 'darts_search.csv'))
    
    # Resource metrics CSV
    save_resource_report(re_history, darts_scores, result_path)
    
    # Individual plots
    plot_individual_metrics(darts_scores, "DARTS", dataset)
    
    if re_history:
        plot_individual_metrics([np.mean([s.get('accuracy',0.0) for s in gen]) for gen in re_history], "RE", dataset)
    
    # Plot comparisons for all relevant metrics
    metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score']
    for m in metrics_to_compare:
        plot_comparison(re_history, darts_scores, dataset, metric=m)
        
    print(f"✅ Pipeline completed for {dataset}.")

if __name__ == "__main__":
    for dataset in ['CIFAR10']:
        run_pipeline(dataset)