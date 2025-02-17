import os
import numpy as np
from collections import defaultdict
from dataloaders.general_dataset import GeneralDataset 
# Define dataset parameters
root_dir = "./ProcessedDatasets"
dataset_name = "CREMI"
num_runs = 5  # Number of times to create the dataset
num_folds = 3  # Number of folds for cross-validation

# Store indices for comparison
train_indices_list = []
val_indices_list = []
test_indices_list = []

for i in range(num_runs):
    dataset = GeneralDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        fold=0,  # Keep fold constant
        num_folds=num_folds,
        split="train",  # Only initializing; split handling is in class
        prob_augment=0.9999,
        crop_size=[512, 512],
        angle_range=(-180, 180),
        save_inds_path=f"./code_test/split_indices_run_{i}"  # Save indices to check later
    )
    
    train_indices_list.append(set(dataset.indices))
    
    val_dataset = GeneralDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        fold=0,
        num_folds=num_folds,
        split="val",
        save_inds_path=f"./code_test/split_indices_run_{i}"  # Ensure consistency in saving
    )
    val_indices_list.append(set(val_dataset.indices))
    
    test_dataset = GeneralDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        fold=0,
        num_folds=num_folds,
        split="test",
        save_inds_path=f"./code_test/split_indices_run_{i}"
    )
    test_indices_list.append(set(test_dataset.indices))

# Check consistency across all runs
def check_consistency(indices_list, dataset_type):
    first_run_indices = indices_list[0]
    consistent = all(indices == first_run_indices for indices in indices_list)
    if consistent:
        print(f"{dataset_type} indices are consistent across all {num_runs} runs.")
    else:
        print(f"{dataset_type} indices are NOT consistent across runs!")
        for i, indices in enumerate(indices_list):
            print(f"Run {i+1}: {sorted(indices)}")

# Validate consistency
check_consistency(train_indices_list, "Train")
check_consistency(val_indices_list, "Validation")
check_consistency(test_indices_list, "Test")
