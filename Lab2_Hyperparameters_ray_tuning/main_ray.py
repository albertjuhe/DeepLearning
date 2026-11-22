from common.torchDevice import DeviceHelper
from TrainEpochRay import train_epoch_ray
from ray import tune
import ray
from LoadData import load_data
from ray.tune.schedulers import ASHAScheduler
from functools import partial
import Net
from pathlib import Path
import torch
from Lab2_Hyperparameters_ray_tuning.Evaluate import test_accuracy
from ImageDirectory import find_image_directory


def main():

    hparams = {
        'num_epochs': 10,
        'learning_rate': 1e-3,
        'batch_size': 32,
        'input_channels': 1,  # Assuming grayscale images
        'input_height': 64,   # Assuming 64x64 images
        'image_width': 64,   # Assuming 64x64 images
        'convolution_out_channels': 64,   # Assuming 64x64 images 16 -> 64, 32 -> 128
        'output_classes': 15,  # Assuming 10 classes for classification
        'hidden_size': 128,
        'num_trials': 20,  # Number of hyperparameter tuning trials
        'cpus_per_trial': 1,  # Number of CPUs per trial
        'gpus_per_trial': 0,  # Number of GPUs per trial
    }

    print("Starting hyperparameter tuning.")
    ray.init(include_dashboard=False)
    data_dir = find_image_directory()
    load_data()  # Pre-download the dataset
    device = DeviceHelper._set_device_()

    config = {
        "out_features": tune.choice([64,128,256]),
        "convolution_out_channels": tune.choice([64,128,256]),
        "learning_rate": tune.choice([1e-4, 5e-4, 1e-3, 5e-3]),
        "batch_size": tune.choice([32, 64, 128]),
        "device": device,
        "activations": tune.choice(['relu', 'sigmoid']),
        "kernel_size": tune.choice([3]),
        "dropout_rate": tune.choice([0.3, 0.5]),
    }

    scheduler = ASHAScheduler(
        max_t=hparams['num_epochs'],
        grace_period=5,
        reduction_factor=2,
    )

    tuner = tune.Tuner(
        tune.with_resources(
            partial(train_epoch_ray),
            resources={"cpu": hparams["cpus_per_trial"], "gpu": hparams["gpus_per_trial"]}
        ),
        tune_config=tune.TuneConfig(
            metric="accuracy",
            mode="max",
            scheduler=scheduler,
            num_samples=hparams["num_trials"],
        ),
        param_space=config,
    )
    results = tuner.fit()

    best_result = results.get_best_result("loss", "min")
    print(f"Best trial config: {best_result.config}")
    print(f"Best trial final validation loss: {best_result.metrics['loss']}")
    print(f"Best trial final validation accuracy: {best_result.metrics['accuracy']}")

    best_trained_model = Net.MyModel(1, 15, best_result.config["out_features"], best_result.config["convolution_out_channels"])
    best_trained_model = best_trained_model.to(device)

    best_checkpoint = best_result.checkpoint
    with best_checkpoint.as_directory() as checkpoint_dir:
        checkpoint_path = Path(checkpoint_dir) / "checkpoint.pt"
        best_checkpoint_data = torch.load(checkpoint_path)

        best_trained_model.load_state_dict(best_checkpoint_data["net_state_dict"])
        test_acc = test_accuracy(best_trained_model, device, data_dir)
        print(f"Best trial test set accuracy: {test_acc}")

if __name__ == "__main__":
        main()