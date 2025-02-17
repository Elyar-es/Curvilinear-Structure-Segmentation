import os
import torch
from typing import Union, Tuple, Dict, Any, Optional
import logging

def get_checkpoint_name(model_type: str, prefix: Union[str, Tuple[str, int]]) -> str:
    """
    Generate a checkpoint filename based on the specified model type.

    Parameters:
    - model_type (str): Type of the checkpoint. Supported types:
        - 'best_val'  : Best validation model.
        - 'best_train': Best training model.
        - 'last'      : Last saved model.
        - 'epoch'     : Checkpoint for a specific epoch (requires tuple prefix).
    - prefix (Union[str, Tuple[str, int]]): 
        - If model_type is 'epoch', this should be a tuple (base_prefix, epoch_number).
        - Otherwise, it should be a string.

    Returns:
    - str: Formatted checkpoint filename.

    Raises:
    - ValueError: If an unknown model type is provided.
    - TypeError: If `prefix` is incorrectly formatted.
    """
    if model_type in {"best_val", "best_train", "last"}:
        if not isinstance(prefix, str):
            raise TypeError(f"Expected `prefix` to be a string for model_type '{model_type}', got {type(prefix).__name__}")
        return f"{prefix}_{model_type}"

    if model_type == "epoch":
        if not (isinstance(prefix, tuple) and len(prefix) == 2 and isinstance(prefix[0], str) and isinstance(prefix[1], int)):
            raise TypeError("Expected `prefix` to be a tuple (str, int) for model_type 'epoch'.")
        base_prefix, epoch_number = prefix
        return f"{base_prefix}_epoch_{epoch_number}"

    raise ValueError(f"Unknown model type: '{model_type}'. Expected one of: 'best_val', 'best_train', 'last', 'epoch'.")


def save_checkpoint(
    output_path: str,
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler,
    checkpoint_dict_update: Dict[str, Any],
    logger: logging.Logger,
    checkpoint_name: str = "checkpoint"
) -> None:
    """
    Save model, optimizer, and scheduler states, along with additional checkpoint information.

    Parameters:
    - output_path (str): Directory where the checkpoint will be saved.
    - network (torch.nn.Module): The neural network model.
    - optimizer (torch.optim.Optimizer): The optimizer used for training.
    - lr_scheduler (torch.optim.lr_scheduler._LRScheduler): The learning rate scheduler.
    - checkpoint_dict_update (Dict[str, Any]): Additional information to include in the checkpoint (e.g., epoch, metrics).
    - logger (logging.Logger): Logger instance for logging messages.
    - checkpoint_name (str): Name of the checkpoint file (default: 'checkpoint').

    Returns:
    - None
    """
    try:
        os.makedirs(output_path, exist_ok=True)
        checkpoint = {
            "model_state": network.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": lr_scheduler.state_dict(),
        }
        if not isinstance(checkpoint_dict_update, dict):
            raise TypeError(f"Expected `checkpoint_dict_update` to be a dict, got {type(checkpoint_dict_update).__name__}")
        checkpoint.update(checkpoint_dict_update)
        ckpt_path = os.path.join(output_path, f"{checkpoint_name}.pth")
        torch.save(checkpoint, ckpt_path)
        logger.info(f"[Checkpoint] Saved successfully at '{ckpt_path}'.")

    except Exception as e:
        logger.error(f"[Checkpoint] Failed to save checkpoint: {e}", exc_info=True)
        raise


def load_checkpoint(
    output_path: str,
    network: torch.nn.Module,
    logger: logging.Logger,
    optimizer: Optional[torch.optim.Optimizer] = None,
    lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    checkpoint_name: str = "checkpoint",
    device: str = "cpu"
) -> Tuple[int, Dict[str, Any]]:
    """
    Load a checkpoint if it exists.

    Parameters:
    - output_path (str): Directory where the checkpoint is stored.
    - network (torch.nn.Module): The neural network model.
    - logger (logging.Logger): Logger instance for logging messages.
    - optimizer (Optional[torch.optim.Optimizer]): The optimizer (optional).
    - lr_scheduler (Optional[torch.optim.lr_scheduler._LRScheduler]): The learning rate scheduler (optional).
    - checkpoint_name (str): Name of the checkpoint file (default: 'checkpoint').
    - device (str): Device to map the checkpoint to ('cpu' or 'cuda').

    Returns:
    - Tuple[int, Dict[str, Any]]: 
        - The next epoch number to resume training from (0 if no checkpoint found).
        - A dictionary containing additional checkpoint metadata.
    """
    ckpt_path = os.path.join(output_path, f"{checkpoint_name}.pth")

    if not os.path.exists(ckpt_path):
        logger.info(f"[Checkpoint] No checkpoint found at '{ckpt_path}'. Starting fresh.")
        return 0, {}

    try:
        checkpoint = torch.load(ckpt_path, map_location=device)

        # Load model state
        network.load_state_dict(checkpoint["model_state"])
        network.to(device)

        # Load optimizer state if provided
        if optimizer and "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])

        # Load scheduler state if provided
        if lr_scheduler and "scheduler_state" in checkpoint:
            lr_scheduler.load_state_dict(checkpoint["scheduler_state"])

        # Extract epoch and additional info
        start_epoch = checkpoint.get("epoch", -1) + 1
        checkpoint_info = {k: v for k, v in checkpoint.items() if k not in ["model_state", "optimizer_state", "scheduler_state"]}

        logger.info(f"[Checkpoint] Loaded from '{ckpt_path}'. Resuming from Epoch {start_epoch}.")

        return start_epoch, checkpoint_info

    except Exception as e:
        logger.error(f"[Checkpoint] Failed to load checkpoint: {e}", exc_info=True)
        return 0, {}
