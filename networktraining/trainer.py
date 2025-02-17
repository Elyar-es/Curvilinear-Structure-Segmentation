import time
import torch
import numpy as np
import os
import logging
from . import utils

__all__ = ["Trainer"]

logger = logging.getLogger(__name__)

class Trainer(object):
    def __init__(self, training_step, validation=None, valid_every=None,
                 print_every=None, save_every=None, save_path=None, save_objects={},
                 save_callback=None, num_epochs=50, fold=0, resume="no"):
        self.training_step = training_step
        self.validation = validation
        self.valid_every = valid_every
        self.print_every = print_every
        self.save_every = save_every
        self.save_path = save_path
        self.save_objects = save_objects
        self.save_callback = save_callback
        self.num_epochs = num_epochs
        self.fold = fold
        self.resume = resume
        
        self.starting_epoch = 0
        self.best_val_loss = float("inf")
        
        if self.save_path is None or self.save_path in ["", ".", "./"]:
            self.save_path = os.getcwd()
        
        self.results = {"training": {"epochs": [], "results": []},
                        "validation": {"epochs": [], "results": []}}

        # Load checkpoint if resuming
        if self.resume != "no":
            self.load_checkpoint()
    
    def load_checkpoint(self):
        """Loads the last or best checkpoint depending on resume option."""
        checkpoint_path = None
        if self.resume == "best":
            checkpoint_path = os.path.join(self.save_path, f"network_best_fold{self.fold}.pickle")
        elif self.resume == "last":
            checkpoint_path = os.path.join(self.save_path, f"network_last_fold{self.fold}.pickle")
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path)
            self.save_objects["network"].load_state_dict(state_dict)
            logger.info(f"Loaded checkpoint from {checkpoint_path}")
        
    def save_checkpoint(self, epoch, is_best=False):
        """Saves the model state for the current fold."""
        for name, obj in self.save_objects.items():
            model_path = os.path.join(self.save_path, f"{name}_last_fold{self.fold}.pickle")
            torch.save(obj.state_dict(), model_path)
            
            if is_best:
                best_model_path = os.path.join(self.save_path, f"{name}_best_fold{self.fold}.pickle")
                torch.save(obj.state_dict(), best_model_path)
                logger.info(f"Saved best model at {best_model_path}")

        utils.pickle_write(os.path.join(self.save_path, f"results_fold{self.fold}.pickle"), self.results)
        if self.save_callback is not None:
            self.save_callback(epoch)
    
    def run_for(self, epochs):
        """Runs training for the specified number of epochs."""
        start_time = time.time()
        
        for epoch in range(self.starting_epoch, self.starting_epoch + epochs):
            logger.info(f"Epoch {epoch}/{self.starting_epoch + epochs - 1}")
            
            # Training Step
            train_step_results = self.training_step(epoch)
            self.results['training']["results"].append(train_step_results)
            self.results['training']["epochs"].append(epoch)
            
            if self.print_every and epoch % self.print_every == 0:
                elapsed_time = (time.time() - start_time) // 60
                logger.info(f"[{elapsed_time}min] - Epoch: {epoch} (Loss: {train_step_results['loss_total']:.6f})")
            
            # Validation Step
            if self.validation and self.valid_every and epoch % self.valid_every == 0:
                logger.info("Running validation...")
                validation_results = self.validation(epoch)
                self.results['validation']["results"].append(validation_results)
                self.results['validation']["epochs"].append(epoch)
                
                val_loss = validation_results['loss']
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(epoch, is_best=True)
            
            # Save model
            if self.save_every and epoch % self.save_every == 0:
                self.save_checkpoint(epoch)
        
        # Save the last model after the final epoch
        self.save_checkpoint(epoch)
        logger.info("Training completed. Last model saved.")
