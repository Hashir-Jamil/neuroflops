from ml.experiments.config import load_default_experiment_config
from ml.federated.server import run_federated_simulation


if __name__ == "__main__":
    run_federated_simulation(config=load_default_experiment_config())

