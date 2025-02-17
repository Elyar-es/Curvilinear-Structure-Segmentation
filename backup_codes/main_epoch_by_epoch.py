#!/usr/bin/env python
import os
import time
import argparse
import logging
from shutil import copyfile
import wandb
import torch
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader
from dataloaders.general_dataset import GeneralDataset
import networktraining as nt
import topoloss4neurons
from topoloss4neurons.networks import UNet
from utils.dataloader_helper import get_sliding_crops, combine_sliding_preds
save_types = ['best_loss', 'best_quality', 'last', 'checkpoint_fold']

# ---------------------------
# Merge configuration dictionaries
# ---------------------------
def merge_config(config):
    merged = {}
    for key, value in config.items():
        if isinstance(value, dict):
            merged.update(value)
        else:
            merged[key] = value
    return merged

# ---------------------------
# Setup logging
# ---------------------------
def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "main.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

# ---------------------------
# Trainer Class
# ---------------------------
class Trainer:
    def __init__(self, model, optimizer, loss_function1, loss_function2,
                 train_loader, val_loader, test_loader, device, num_epochs, fold, use_amp,
                 checkpoint_dir, print_every, malis_lr, scheduler,
                 training_initial_epoch_custom_loss, validation_initial_epoch_apls,
                 save_every, valid_every, output_path, config):
        """
        loss_function1: primary loss (e.g. MSELoss or CrossEntropyLoss)
        loss_function2: secondary loss (e.g. DijkstraLoss_v3)
        malis_lr: scaling factor for the secondary loss
        """
        self.model = model
        self.output_path = output_path
        self.optimizer = optimizer
        self.loss_function1 = loss_function1
        self.loss_function2 = loss_function2
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.num_epochs = num_epochs
        self.use_amp = use_amp
        self.checkpoint_dir = checkpoint_dir
        self.print_every = print_every
        self.malis_lr = malis_lr
        self.scheduler = scheduler
        self.training_initial_epoch_custom_loss = training_initial_epoch_custom_loss
        self.validation_initial_epoch_apls = validation_initial_epoch_apls
        self.save_every = save_every
        self.valid_every = valid_every
        self.fold = fold
        self.bestqual = 0.0
        self.bestqual_epoch = 0
        self.save_types = save_types
        self.config = config

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)

    def save_checkpoint(self, epoch, save_type=''):
        Ok = False
        for s_t in self.save_types:
            if save_type in s_t:
                Ok = True
                break
        if not Ok:
            raise ValueError(f"save_type must contain one of {self.save_types} words; not {save_type}")
        state = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "bestqual": self.bestqual,
            "scaler_state": self.scaler.state_dict() if self.use_amp else None,
        }
        save_path = os.path.join(self.checkpoint_dir, save_type if '.pth' in save_type else f"{save_type}.pth")
        torch.save(state, save_path)
        logger.info(f"Saved Model: {save_path}")

    def load_checkpoint(self, resume_option):
        Ok = False
        for s_t in self.save_types:
            if resume_option in s_t:
                Ok = True
                break
        if not Ok:
            raise ValueError(f"save_type must contain one of {self.save_types} words")
        
        ckpt_path = os.path.join(self.checkpoint_dir, resume_option if '.pth' in resume_option else f"{resume_option}.pth")
        if os.path.exists(ckpt_path):
            logger.info(f"Resuming fold {self.fold} from checkpoint: {ckpt_path}")
            state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state["model_state"])
            self.optimizer.load_state_dict(state["optimizer_state"])
            start_epoch = state["epoch"] + 1
            self.scheduler.load_state_dict(state["scheduler_state"])
            self.bestqual = state["bestqual"]
            if self.use_amp:
                self.scaler.load_state_dict(state["scaler_state"])
                logger.info("Loaded AMP scaler state from checkpoint.")
            logger.info(f"Resumed fold {self.fold} from epoch {start_epoch} with bestqual {self.bestqual:.4f}")
            return start_epoch
        else:
            logger.info(f"Checkpoint fold {self.fold} not found at {ckpt_path}. Starting from scratch.")
            return 0

    def train_epoch(self, epoch):
        losses = []
        losses1 = []
        losses2 = []
        self.model.train()
        # running_loss = 0.0
        start_time = time.time()
        data_point_count = 0
        original_image_shape = self.train_loader.dataset.original_image_shape
        for batch_idx, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device)
            labels = batch["distance"].to(self.device)
            self.optimizer.zero_grad()
            with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu", enabled=self.use_amp):
                pred = self.model(images)
                if pred.shape[1] == 1:
                    labels = labels.unsqueeze(1)
                data_point_count += labels.shape[0]
                loss1 = self.loss_function1(pred, labels)
                # logger.warning(f"loss1: {loss1}") # loss1: 184.79641723632812
                if epoch > self.training_initial_epoch_custom_loss:
                    loss2 = self.malis_lr * self.loss_function2(pred, (labels == 0).float())
                    loss = loss1 + loss2
                    losses2.append(loss2.item())
                else:
                    loss = loss1
            losses1.append(loss1.item())
            losses.append(loss.item())
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if (epoch + 1) % self.print_every == 0:
                loss1_val = loss1.item()
                loss2_val = loss2.item() if epoch > self.training_initial_epoch_custom_loss else 0
                logger.info(f"Fold {self.fold} Epoch [{epoch+1}/{self.num_epochs}] Batch [{batch_idx+1}/{len(self.train_loader)}] "
                            f"Loss: {loss.item():.4f} (loss_mse: {loss1_val:.4f}, loss_malis: {loss2_val:.4f})")

        logger.warning(f"Training data_point_count: {data_point_count}") # data_point_count: 4
        epoch_loss = np.mean(losses)
        elapsed = time.time() - start_time
        logger.info(f"Fold {self.fold} Epoch {epoch+1} Training Loss: {epoch_loss:.4f}, Loss1: {np.mean(losses1):.4f}, Loss2: {np.mean(losses2):.4f}, Time: {elapsed:.2f}s")
        wandb.log({"train_loss": epoch_loss, "lr": self.optimizer.param_groups[0]['lr'], "epoch": epoch, "fold": self.fold})
        return epoch_loss

    def validate_test(self, epoch, vt_type):
        if vt_type == "valid":
            data_loader = self.val_loader
        elif vt_type == "test":
            data_loader = self.test_loader
        else:
            raise ValueError(f"Invalid vt_type: {vt_type}")
        self.model.eval()
        output_valid = os.path.join(self.output_path, "output_valid")
        nt.mkdir(output_valid)
        losses = []
        preds = []
        scores = {"dice": [], "f1": [], "precision": [], "recall": []}
        logger.info(f"Fold {self.fold} Epoch {epoch+1} Validation")
        with torch.no_grad():
            with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu", enabled=self.use_amp):
                for ib, batch in enumerate(data_loader):
                    images = batch["image"]
                    labels = batch["distance"]
                    for image_ind, (image, label) in enumerate(zip(images, labels)):
                        img_crops = get_sliding_crops(image, self.config.crop_size, self.config.stride)
                        image_preds = []
                        for ic, img_crop in enumerate(img_crops):
                            pred = self.model(img_crop.unsqueeze(0).to(self.device))
                            #TODO APLS 
                            image_preds.append(pred.squeeze(0))
                        pred = combine_sliding_preds(image_preds, image.shape[-2:], self.config.crop_size, self.config.stride)
                        loss = self.loss_function1(pred.to(self.device), label.to(self.device))
                        losses.append(loss.item())
                        pred_np = nt.from_torch(pred)
                        preds.append(pred_np)
                        label_np = nt.from_torch(label)
                        label_mask = label_np == 0
                        pred_mask = pred_np < 2
                        corr, comp, qual = topoloss4neurons.correctness_completeness_quality(pred_mask, label_mask, label_np, slack=3)
                        scores["precision"].append(corr)
                        scores["recall"].append(comp)
                        scores["f1"].append(qual)

                        # ----- New: Compute APLS metric -----
                        # For APLS, convert the masks into graphs.
                        # Here we assume that the road pixels are indicated as 1 (or True) in a binary mask.
                        # You may need to adjust the thresholding based on your data.
                        pred_binary = (pred_np < 2).astype(np.uint8)
                        gt_binary = (label_np == 0).astype(np.uint8)

                        pred_graph = mask_to_graph(pred_binary)
                        gt_graph = mask_to_graph(gt_binary)
                        try:
                            # Compute the APLS score; you can pass additional parameters as needed.
                            apls_score = compute_apls(gt_graph, pred_graph)
                        except Exception as e:
                            logger.error(f"Error computing APLS: {e}")
                            apls_score = np.nan
                        scores["apls"].append(apls_score)
                        logger.info(f"\tAPLS score for current patch: {apls_score}")

                        # Optionally save predictions for visualization
                        if epoch % self.save_every == 0:
                            np.save(os.path.join(output_valid, f"pred_batch_{ib}_image_{image_ind}_epoch_{epoch}.npy"), pred_np)
        scores["f1"] = np.nan_to_num(scores["f1"])
        pre_total = np.mean(scores["precision"])
        rec_total = np.mean(scores["recall"])
        qual_total = np.mean(scores["f1"])
        logger.info(f"\tPrecision: {pre_total}")
        logger.info(f"\tRecall: {rec_total}")
        logger.info(f"\tQuality: {qual_total}")
        if self.bestqual < qual_total:
            self.bestqual = qual_total
            for ip, pred in enumerate(preds):
                np.save(os.path.join(output_valid, f"pred_patch_{ip}_bestqual.npy"), pred)
            self.bestqual_epoch = epoch
            self.save_checkpoint(epoch, save_type='best_quality')
        mean_loss = np.mean(losses)
        logger.info(f"\tMean loss: {mean_loss:.4f}")
        logger.info(f"\tMean prec/rec: {pre_total:0.3f}/{rec_total:0.3f}")
        logger.info(f"\tMean f1: {qual_total:0.3f}")
        logger.info(f"\tPercentile losses: {np.percentile(losses, [0, 25, 50, 75, 100])}")
        logger.info(f"Best qual is {self.bestqual} in iter {self.bestqual_epoch}")
        wandb.log({
            "val_loss": mean_loss,
            "val_precision": pre_total,
            "val_recall": rec_total,
            "val_f1": qual_total,
            "epoch": epoch
        })
        return {"loss": mean_loss,
                "mean_precision": pre_total,
                "mean_recall": rec_total,
                "mean_f1": qual_total,
                "losses": np.array(losses),
                "scores": scores}

        

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default="config.yaml")
    parser.add_argument("--resume", type=str, choices=save_types, default="last")
    args, _ = parser.parse_known_args()

    config_full = nt.yaml_read(args.config_file)
    config_params = merge_config(config_full)
    for key, value in config_params.items():
        setattr(args, key, value)

    os.makedirs(args.output_path, exist_ok=True)
    copyfile(args.config_file, os.path.join(args.output_path, "main.config"))

    trainers = {}
    for fold_idx in range(args.num_folds):
        args.fold = fold_idx
        fold_output_dir = os.path.join(args.output_path, f"fold_{fold_idx}")
        os.makedirs(fold_output_dir, exist_ok=True)
        # Set the fold-specific output path.
        # args.output_path = fold_output_dir

        logger = setup_logging(fold_output_dir)
        nt.config_logger(os.path.join(fold_output_dir, "main.log"))
        copyfile(__file__, os.path.join(fold_output_dir, "main.py"))
        copyfile('./dataloaders/general_dataset.py', os.path.join(fold_output_dir, "general_dataset.py"))
        logger.info(f"Starting fold {fold_idx}")
        print(f"Starting fold {fold_output_dir}")
        # if args.wandb_enable:
        wandb.login(key=args.wandb_api)
        wandb.init(project=args.wandb_project, config=vars(args), group="cross_validation", name=f"fold_{fold_idx}")
        # Create the training and validation datasets and dataloaders.
        test_crop_size = getattr(args, "crop_size_test", args.crop_size)
        train_dataset = GeneralDataset(
            root_dir=args.root_dir,
            dataset_name=args.dataset_name,
            fold=args.fold,
            num_folds=args.num_folds,
            split="train",
            dist_thresh=args.dist_thresh,
            crop_size=args.crop_size,
            angle_range=args.angle_range,
            prob_augment=args.prob_augment,
            fixed_test_size=args.fixed_test_size,
            stride=args.stride,
            fold_random_state=getattr(args, "fold_random_state", 42),
            save_inds_path=getattr(args, "save_inds_path", 'logs/')
        )
        val_dataset = GeneralDataset(
            root_dir=args.root_dir,
            dataset_name=args.dataset_name,
            fold=args.fold,
            num_folds=args.num_folds,
            split="val",
            dist_thresh=args.dist_thresh,
            crop_size=args.crop_size,
            angle_range=args.angle_range,
            prob_augment=0.0,
            fixed_test_size=args.fixed_test_size,
            stride=args.stride,
            fold_random_state=getattr(args, "fold_random_state", 42),
            save_inds_path=getattr(args, "save_inds_path", 'logs/')
        )
        test_dataset = GeneralDataset(
            root_dir=args.root_dir,
            dataset_name=args.dataset_name,
            fold=fold_idx,
            num_folds=args.num_folds,
            split="test",
            dist_thresh=args.dist_thresh,
            crop_size=test_crop_size,
            angle_range=args.angle_range,
            prob_augment=0.0,
            fixed_test_size=args.fixed_test_size,
            stride=args.stride,
            fold_random_state=getattr(args, "fold_random_state", 42),
            save_inds_path=getattr(args, "save_inds_path", 'logs/')
        )
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

        # Device configuration.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")

        # Initialize the UNet model.
        out_channels = args.num_classes
        model = UNet(
            in_channels=args.in_channels,
            m_channels=args.m_channels,
            out_channels=out_channels,
            n_convs=args.n_convs,
            n_levels=args.n_levels,
            dropout=args.dropout,
            batch_norm=args.batch_norm,
            upsampling=args.upsampling,
            pooling=args.pooling,
            three_dimensional=args.three_dimensional
        ).to(device)

        # Optionally, watch the model for gradients and parameter histograms.
        wandb.watch(model, log="all", log_freq=args.wandb_freq)

        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = None
        if args.lr_decay:
            lr_lambda = lambda it: 1/(1+it*args.lr_decay)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        loss_function1 = nt.losses.MSELoss().to(device)
        loss_function2 = nt.losses.DijkstraLoss_v3().to(device)

        # Create a checkpoint directory inside the fold folder.
        checkpoint_dir = os.path.join(fold_output_dir, "checkpoints")
        print(f"Checkpoint directory: {checkpoint_dir}")

        # Create a Trainer instance.
        trainer = Trainer(
            model=model,
            output_path=fold_output_dir,
            optimizer=optimizer,
            loss_function1=loss_function1,
            loss_function2=loss_function2,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            num_epochs=args.num_epochs,
            use_amp=args.use_amp,
            checkpoint_dir=checkpoint_dir,
            print_every=args.print_every,
            malis_lr=args.malis_lr,
            scheduler=scheduler,
            training_initial_epoch_custom_loss=args.training_initial_epoch_custom_loss,
            validation_initial_epoch_apls=args.validation_initial_epoch_apls,
            save_every=args.save_every,
            valid_every=args.valid_every,
            fold=fold_idx,
            config = args
        )
        if args.resume != "no":
            start_epoch = trainer.load_checkpoint(args.resume)
        else:
            start_epoch = 0

        trainers[fold_idx] = {"trainer": trainer, "current_epoch": start_epoch, "logger": logger}

    total_epochs = args.num_epochs
    for epoch in range(total_epochs):
        print(f"\n==== Global Epoch {epoch+1}/{total_epochs} ====")
        for fold_idx, info in trainers.items():
            trainer = info["trainer"]
            current_epoch = info["current_epoch"]
            logger = info["logger"]
            if epoch >= current_epoch:
                logger.info(f"\n--- Training fold {fold_idx}, epoch {epoch+1} ---")
                trainer.train_epoch(epoch)
                if (epoch % args.valid_every) == 0:
                    trainer.validate_test(epoch, "valid")
                if trainer.scheduler is not None:
                    trainer.scheduler.step()
                trainer.save_checkpoint(epoch, save_type="last")
                trainers[fold_idx]["current_epoch"] = epoch + 1

    final_test_losses = []
    for fold_idx, info in trainers.items():
        trainer = info["trainer"]
        logger = info["logger"]
        logger.info(f"Starting testing for fold {fold_idx}...")
        test_metrics = trainer.validate_test(epoch, "test")
        logger.info(f"Fold {fold_idx} Test Metrics: {test_metrics}")
        final_test_losses.append(test_metrics["loss"])
        wandb.log({"fold_test_loss": test_metrics["loss"]})

    mean_test_loss = sum(final_test_losses) / len(final_test_losses)
    print("\n====== Cross-validation Results ======")
    print(f"Per-fold test losses: {final_test_losses}")
    print(f"Average test loss: {mean_test_loss:.4f}")
    wandb.finish()  



    # def run(self, start_epoch=0):
    #     best_val_loss = float('inf')
    #     for epoch in range(start_epoch, self.num_epochs):
    #         logger.info(f"\n--- Fold {self.fold} Epoch {epoch+1}/{self.num_epochs} ---")
    #         self.train_epoch(epoch)
    #         if epoch % self.valid_every == 0:
    #             val_metrics = self.validate(epoch)
    #             if val_metrics['loss'] < best_val_loss:
    #                 best_val_loss = val_metrics['loss']
    #                 self.save_checkpoint(epoch, save_type="best_loss")
    #                 logger.info(f"Best model based on validation saved at epoch {epoch+1} with validation loss {best_val_loss:.4f}")
    #         if self.scheduler is not None:
    #             self.scheduler.step()
    #         self.save_checkpoint(epoch, save_type="last")
