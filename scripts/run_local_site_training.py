from ml.experiments.config import load_default_experiment_config
from ml.training.train_local_sites import run_local_site_training


if __name__ == "__main__":
    run_local_site_training(config=load_default_experiment_config())