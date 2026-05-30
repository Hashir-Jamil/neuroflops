from ml.experiments.config import load_default_experiment_config
from ml.training.train_centralized import run_training


if __name__ == "__main__":
    run_training(config=load_default_experiment_config())
