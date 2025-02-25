#!/usr/bin/env python
import os
import time
import argparse
import logging
from shutil import copyfile
import torch
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
import networktraining as nt
import topoloss4neurons
from topoloss4neurons.networks import UNet, UNetBin
from graph_from_skeleton.utils import txt_to_graph, save_graph_txt
from graph_from_skeleton.graph_from_skeleton import graph_from_skeleton
from topoloss4neurons.scores.toolong_tooshort_score import toolong_tooshort_score, create_graph
from topoloss4neurons.scores.apls.apls import make_graphs_yuge, compute_apls_metric
from skimage.morphology import skeletonize
import networkx as nx
from utils.dataloader_helper import convert_graph_for_apls, load_gt_paths
import torch
import torchvision.models as models
import torch.nn as nn


save_types = ['best_loss', 'best_quality', 'best_apls', 'best_tls', 'last']
IGNORE = 1

class VGG19FeatureExtractor(torch.nn.Module):
    def __init__(self, selected_layers=[3, 8, 17, 26, 35]):
        super(VGG19FeatureExtractor, self).__init__()
        vgg19 = models.vgg19(pretrained=True).features
        
        for param in vgg19.parameters():
            param.requires_grad = False

        self.selected_layers = selected_layers  # conv1_2, conv2_2, conv3_4, conv4_4, conv5_4 in default setting
        self.vgg_layers = torch.nn.Sequential(*list(vgg19.children()))

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.vgg_layers):
            x = layer(x)
            if i in self.selected_layers:
                features.append(x)
        return features

def compute_class_weights(labels, num_classes):
    bc = nt.BinCounter(num_classes)
    for labels_i in labels:
        labels_i = labels_i.astype(np.int64)
        bc.update(labels_i)
        
    freq = bc.frequencies() + 1.02
    freq = np.log(freq)
    w = 1/freq
    w = w/w.sum()
    return w 


def compute_class_counts(labels, num_classes=2):
    """
    Compute pixel counts for each class in the dataset.
    Args:
        labels (iterable): Iterable of numpy arrays with integer labels (0 or 1).
        num_classes (int): Number of classes (default 2 for binary segmentation).
    Returns:
        np.array: Array of counts for each class.
    """
    counts = np.zeros(num_classes, dtype=np.float32)
    for label in labels:
        label = label.flatten().astype(np.int64)
        for c in range(num_classes):
            counts[c] += np.sum(label == c)
    return counts

def compute_class_weights_from_counts(counts):
    """
    Compute class weights as the inverse frequency of each class.
    These weights are normalized to sum to 1.
    Args:
        counts (np.array): Array of class counts.
    Returns:
        np.array: Normalized class weights.
    """
    epsilon = 1e-6  # To avoid division by zero
    weights = 1.0 / (counts + epsilon)
    weights = weights / weights.sum()
    return weights

def compute_pos_weight(counts):
    """
    Compute the pos_weight required by BCEWithLogitsLoss.
    For binary segmentation, pos_weight should be set to:
        pos_weight = (number of negatives) / (number of positives)
    Args:
        counts (np.array): Array of class counts.
    Returns:
        float: Computed pos_weight.
    """
    epsilon = 1e-6
    pos_weight = counts[0] / (counts[1] + epsilon)
    return pos_weight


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
                 train_loader, val_loader, test_loader, device, out_channels, crop_size, margin_size, num_epochs, fold, use_amp,
                 checkpoint_dir, print_every, malis_lr, scheduler,
                 training_initial_epoch_custom_loss, validation_initial_epoch_apls, validation_initial_epoch_tls,
                 save_every, valid_every, output_path, config, feat_ex, alpha):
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
        self.crop_size = crop_size
        self.margin_size = margin_size
        self.checkpoint_dir = checkpoint_dir
        self.print_every = print_every
        self.malis_lr = malis_lr
        self.scheduler = scheduler
        self.training_initial_epoch_custom_loss = training_initial_epoch_custom_loss
        self.validation_initial_epoch_apls = validation_initial_epoch_apls
        self.validation_initial_epoch_tls = validation_initial_epoch_tls
        self.save_every = save_every
        self.valid_every = valid_every
        self.fold = fold
        self.bestqual = 0.0
        self.bestqual_epoch = 0
        self.best_apls = 0.0
        self.best_apls_epoch = 0
        self.best_tls = 0.0
        self.best_tls_epoch = 0
        self.save_types = save_types
        self.config = config
        self.out_channels = out_channels
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)
        self.feat_ex = feat_ex
        self.alpha = alpha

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
            "scheduler_state": self.scheduler.state_dict() if self.scheduler is not None else None,
            "bestqual": self.bestqual,
            "bestqual_epoch": self.bestqual_epoch,
            "best_apls": self.best_apls,
            "best_apls_epoch": self.best_apls_epoch,
            "best_tls": self.best_tls,
            "best_tls_epoch": self.best_tls_epoch,
            "scaler_state": self.scaler.state_dict() if self.use_amp else None,
        }
        save_path = os.path.join(self.checkpoint_dir, save_type if '.pth' in save_type else f"{save_type}.pth")
        torch.save(state, save_path)
        logger.info(f"Saved Model: {save_path}")

    def load_checkpoint(self, resume_option):
        Ok = False
        for s_t in self.save_types + ['no']:
            if resume_option in s_t:
                Ok = True
                break
        if not Ok:
            raise ValueError(f"save_type must contain one of {self.save_types} words")
        
        ckpt_path = os.path.join(self.checkpoint_dir, resume_option if '.pth' in resume_option else f"{resume_option}.pth")
        if os.path.exists(ckpt_path):
            logger.info(f"Resuming fold {self.fold} from checkpoint: {ckpt_path}")
            state = torch.load(ckpt_path, map_location=self.device)
            self.model.load_state_dict(state["model_state"])
            self.optimizer.load_state_dict(state["optimizer_state"])
            start_epoch = state.get("epoch", 0) + 1
            if self.scheduler is not None and state.get("scheduler_state") is not None:
                self.scheduler.load_state_dict(state["scheduler_state"])
            self.bestqual = state.get("bestqual", 0.0)
            self.bestqual_epoch = state.get("bestqual_epoch", 0)
            self.best_apls = state.get("best_apls", 0.0)
            self.best_apls_epoch = state.get("best_apls_epoch", 0)
            self.best_tls = state.get("best_tls", 0.0)
            self.best_tls_epoch = state.get("best_tls_epoch", 0)
            if self.use_amp and state.get("scaler_state") is not None:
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
        start_time = time.time()
        for batch_idx, batch in enumerate(self.train_loader):
            self.optimizer.zero_grad()
            with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu", enabled=self.use_amp):
                images = batch["image"].to(self.device)
                labels = batch[self.config.label].to(self.device)
                # labels = 1 - labels #asad
                graphs = [txt_to_graph(g) for g in batch["graph"]]
                preds = self.model(images)

                if preds.shape[1] == 1:
                    labels = labels.unsqueeze(1)    

                loss1 = loss_function1(preds, labels)
                
                # print('preds.shape:', preds.shape) # torch.Size([1, 1, 584, 568])
                # print('vgg input:', preds.repeat(1, 3, 1, 1).shape) # torch.Size([1, 3, 584, 568])
                # logger.warning(f'preds.shape: {preds.repeat(1, 3, 1, 1).shape}')

                lbl_feat = self.feat_ex(labels.float().repeat(1, 3, 1, 1))
                pred_feat = self.feat_ex(preds.float().repeat(1, 3, 1, 1))

                # logger.warning(f'lbl_feat[0].shape: {lbl_feat[0].shape}')
                # logger.warning(f'pred_feat[0].shape: {pred_feat[0].shape}')
                # logger.warning(f'lbl_feat[1].shape: {lbl_feat[1].shape}')
                # logger.warning(f'pred_feat[1].shape: {pred_feat[1].shape}')
                # logger.warning(f'lbl_feat[2].shape: {lbl_feat[2].shape}')
                # logger.warning(f'pred_feat[2].shape: {pred_feat[2].shape}')
                
                # logger.warning(f'loss_function2(pred_feat[0], lbl_feat[0]): {loss_function2(pred_feat[0], lbl_feat[0])}')
                # logger.warning(f'loss_function2(pred_feat[1], lbl_feat[1]): {loss_function2(pred_feat[1], lbl_feat[1])}')
                # logger.warning(f'loss_function2(pred_feat[2], lbl_feat[2]): {loss_function2(pred_feat[2], lbl_feat[2])}')

                loss2 = loss_function2(pred_feat[0], lbl_feat[0])

                loss2 += loss_function2(pred_feat[1], lbl_feat[1])
                loss2 += loss_function2(pred_feat[2], lbl_feat[2])
                # logger.warning(f'loss2 sum: {loss2}')

                loss2 *= (self.alpha/3)
                # logger.warning(f'loss2 div: {loss2}')

                loss = loss1 + loss2
                loss_v1 = float(nt.from_torch(loss1))
                loss_v2 = float(nt.from_torch(loss2))

                if np.isnan(loss_v1) or np.isinf(loss_v1):
                    return {"loss": loss_v1,
                            "loss_malis": loss_v2,
                            "loss_total": loss_v1+loss_v2,
                            "pred": nt.from_torch(preds),
                            "labels": nt.from_torch(labels)}

                
            losses1.append(loss1.item())
            losses2.append(loss2.item())
            losses.append(loss.item())
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None:
                self.scheduler.step()
            if (epoch + 1) % self.print_every == 0:
                loss1_val = loss1.item()
                loss2_val = loss2.item() if epoch > self.training_initial_epoch_custom_loss else 0
                logger.info(f"Fold {self.fold} Epoch [{epoch+1}/{self.num_epochs}] Batch [{batch_idx+1}/{len(self.train_loader)}] "
                            f"Loss: {loss.item():.4f} (loss_mse: {loss1_val:.4f}, loss_malis: {loss2_val:.4f})")

        epoch_loss = np.mean(losses)
        elapsed = time.time() - start_time
        logger.info(f"Fold {self.fold} Epoch {epoch+1} Training Loss: {epoch_loss:.4f}, Loss1: {np.mean(losses1):.4f}, Loss2: {np.mean(losses2):.4f}, Time: {elapsed:.2f}s")
        wandb.log({
            "train_loss": epoch_loss, 
            "lr": self.optimizer.param_groups[0]['lr'], 
            "epoch": epoch, 
            "fold": self.fold,
            "train_time": elapsed
        })
        return epoch_loss

    def validate_test(self, epoch, vt_type):
        def process_chunk(chunk):
            pred = self.model(chunk)
            return pred

        if vt_type == "valid":
            data_loader = self.val_loader
        elif vt_type == "test":
            data_loader = self.test_loader
        else:
            raise ValueError(f"Invalid vt_type: {vt_type}")
        
        gt_paths_dict = load_gt_paths(self.config.root_dir, self.config.dataset_name)
        if gt_paths_dict is None:
            raise ValueError(f"Invalid gt_paths_dict: {gt_paths_dict} for {self.config.dataset_name}")

        self.model.eval()
        output_valid = os.path.join(self.output_path, "output_valid")
        nt.mkdir(output_valid)
        losses = []
        preds = []
        scores = {
            "dice": [],
            "f1": [],
            "precision": [],
            "recall": [],
            "apls": [],
            "tcor": [],
            "tshr": [],
            "tlng": [],
            "tinf": []
        }
        
        logger.info(f"Fold {self.fold} Epoch {epoch+1} Validation")
        with torch.no_grad():
            with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu", enabled=self.use_amp):
                for ib, batch in enumerate(data_loader):
                    images = batch["image"]
                    labels = batch[self.config.label]
                    gt_graphs_txt = [txt_to_graph(g) for g in batch["graph"]]
                    gt_graphs = [convert_graph_for_apls(g, is_gt=True) for g in gt_graphs_txt]
                    file_ids = batch["file_id"]

                    for image_ind, (image, label) in enumerate(zip(images, labels)):
                        if len(image.shape) == 3:
                            image = image.unsqueeze(0)
                            label = label.unsqueeze(0)
                        image_i = image.to(self.device)
                        out_shape = (image_i.shape[0], self.out_channels, image_i.shape[2], image_i.shape[3])
                        pred = torch.empty(out_shape, dtype=torch.float32, device=self.device)
                        pred = nt.process_in_chuncks(
                            image_i, pred, process_chunk, self.crop_size, self.margin_size
                        )
                        
                        loss = self.loss_function1(pred.to(self.device), label.to(self.device))
                        losses.append(loss.item())
                        
                        pred_np = nt.from_torch(pred)
                        preds.append(pred_np)
                        label_np = nt.from_torch(label)
                        
                        label_mask = label_np
                        if self.config.label == 'distance':
                            label_mask = label_np == 0
                        
                        pred_mask = pred_np

                        if 'prediction_mask_threshold_upper' in self.config:
                            print('prediction_mask_threshold_upper is set')
                            pred_mask = pred_np < self.config.prediction_mask_threshold_upper
                        if 'prediction_mask_threshold_lower' in self.config:
                            print('prediction_mask_threshold_lower is set')
                            pred_mask = pred_np > self.config.prediction_mask_threshold_lower
                        

                        corr, comp, qual = topoloss4neurons.correctness_completeness_quality(
                            pred_mask, label_mask, label_np, slack=self.config.correctness_slack
                        )

                        apls_score = 0
                        correct = tooshort = toolong = infeasible = 0
                        if epoch > self.validation_initial_epoch_apls:
                            # ===== APLS Calculation =====
                            try:
                                pred_skeleton = skeletonize(pred_mask[0,0, ...].astype(bool))
                                pred_graph = graph_from_skeleton(pred_skeleton, angle_range=self.config.graph_angle_range)
                                pred_graph = convert_graph_for_apls(pred_graph)

                                max_snap_dist = self.config.apls_max_snap_dist
                                max_nodes = self.config.apls_max_nodes
                                min_path_length = self.config.apls_min_path_length  
                                length_deviation = self.config.tls_length_deviation  
                                radius_match = self.config.tls_radius_match
                                allow_renaming = self.config.apls_allow_renaming
                                super_verbose = self.config.apls_super_verbose
                                verbose = self.config.apls_verbose

                                G_gt_cp2, G_p_cp2, G_gt_cp_prime2, G_p_cp_prime2, \
                                control_points_gt2, control_points_prop2, \
                                all_pairs_lengths_gt_native2, all_pairs_lengths_prop_native2, \
                                all_pairs_lengths_gt_prime2, all_pairs_lengths_prop_prime2  \
                                = make_graphs_yuge(
                                    gt_graphs[image_ind],  
                                    pred_graph,
                                    weight='length', max_snap_dist=max_snap_dist,
                                    max_nodes=max_nodes, allow_renaming=allow_renaming,
                                    super_verbose=super_verbose, verbose=verbose
                                )

                                C2, C_gt_onto_prop2, C_prop_onto_gt2 = compute_apls_metric(
                                    all_pairs_lengths_gt_native2, 
                                    all_pairs_lengths_prop_native2, 
                                    all_pairs_lengths_gt_prime2, 
                                    all_pairs_lengths_prop_prime2, 
                                    control_points_gt2, 
                                    control_points_prop2, 
                                    min_path_length=min_path_length, verbose=verbose, super_verbose=super_verbose, res_dir="")
                                
                                apls_score = C2
                                logger.info(f"APLS Score: {apls_score}")

                            except Exception as e:
                                logger.warning(f"APLS computation failed: {e}")
                                apls_score = 0
                            
                        if epoch > self.validation_initial_epoch_tls:
                            # ===== TLS Calculation =====
                            try:
                                gt_paths = gt_paths_dict[f"{file_ids[image_ind]}_graph.txt"]
                                graph_pred_t = create_graph(pred_skeleton)
                                tot, correct, tooshort, toolong, infeasible, res = toolong_tooshort_score(
                                    gt_paths, graph_pred_t, radius_match=radius_match, length_deviation=length_deviation
                                )
                                logger.info(f"TLS Scores: correct:{correct}, tooshort:{tooshort}, toolong:{toolong}, infeasible:{infeasible}")

                            except Exception as e:
                                logger.warning(f"TLS computation failed: {e}")
                                correct = tooshort = toolong = infeasible = 0

                        scores["precision"].append(corr)
                        scores["recall"].append(comp)
                        scores["f1"].append(qual)
                        scores["apls"].append(apls_score)
                        scores["tcor"].append(correct)
                        scores["tshr"].append(tooshort)
                        scores["tlng"].append(toolong)
                        scores["tinf"].append(infeasible)

                        if epoch % self.save_every == 0:
                            np.save(os.path.join(output_valid, f"pred_batch_{ib}_image_{image_ind}_epoch_{epoch}.npy"), pred_np)
                            if epoch in self.config.save_except_epochs:
                                np.save(os.path.join(output_valid, f"pred_batch_{ib}_image_{image_ind}_epoch_{epoch}.npy"), pred_np)
                                np.save(os.path.join(output_valid, f"label_batch_{ib}_image_{image_ind}_epoch_{epoch}.npy"), label_np)
                                np.save(os.path.join(output_valid, f"image_batch_{ib}_image_{image_ind}_epoch_{epoch}.npy"), nt.from_torch(image_i))
                                save_graph_txt(gt_graphs_txt[image_ind], os.path.join(output_valid, f"graph_batch_{ib}_image_{image_ind}_epoch_{epoch}.txt"))

        scores["f1"] = np.nan_to_num(scores["f1"])
        pre_total = np.mean(scores["precision"])
        rec_total = np.mean(scores["recall"])
        qual_total = np.mean(scores["f1"])
        
        logger.info(f"\tPrecision: {pre_total}")
        logger.info(f"\tRecall: {rec_total}")
        logger.info(f"\tQuality: {qual_total}")
        
        # Save best quality predictions
        if self.bestqual < qual_total:
            self.bestqual = qual_total
            for ip, pred in enumerate(preds):
                np.save(os.path.join(output_valid, f"pred_patch_{ip}_bestqual.npy"), pred)
            self.bestqual_epoch = epoch
            self.save_checkpoint(epoch, save_type='best_quality')
            wandb.run.summary["best_quality"] = self.bestqual
            wandb.run.summary["best_quality_epoch"] = epoch + 1

        # Save best APLS predictions
        mean_apls = np.mean(scores["apls"])
        if mean_apls > self.best_apls:
            self.best_apls = mean_apls
            self.best_apls_epoch = epoch
            for ip, pred in enumerate(preds):
                np.save(os.path.join(output_valid, f"pred_patch_{ip}_bestapls.npy"), pred)
            self.save_checkpoint(epoch, save_type='best_apls')
            wandb.run.summary["best_apls"] = self.best_apls
            wandb.run.summary["best_apls_epoch"] = epoch + 1

        # Save best TLS predictions (using correct score as metric)
        mean_tcor = np.mean(scores["tcor"])
        if mean_tcor > self.best_tls:
            self.best_tls = mean_tcor
            self.best_tls_epoch = epoch
            for ip, pred in enumerate(preds):
                np.save(os.path.join(output_valid, f"pred_patch_{ip}_besttls.npy"), pred)
            self.save_checkpoint(epoch, save_type='best_tls')
            wandb.run.summary["best_tls"] = self.best_tls
            wandb.run.summary["best_tls_epoch"] = epoch + 1

        mean_loss = np.mean(losses)
        logger.info(f"\tMean loss: {mean_loss:.4f}")
        logger.info(f"\tMean prec/rec: {pre_total:0.3f}/{rec_total:0.3f}")
        logger.info(f"\tMean f1: {qual_total:0.3f}")
        logger.info(f"\tPercentile losses: {np.percentile(losses, [0, 25, 50, 75, 100])}")

        mean_tshr = np.mean(scores["tshr"])
        mean_tlng = np.mean(scores["tlng"])
        mean_tinf = np.mean(scores["tinf"])
        
        logger.info(f"\tMean APLS: {mean_apls:.4f}")
        logger.info(f"\tTLS Metrics - Correct: {mean_tcor:.4f}, Too Short: {mean_tshr:.4f}, Too Long: {mean_tlng:.4f}, Infeasible: {mean_tinf:.4f}")

        wandb.log({
            "val_loss": mean_loss,
            "val_precision": pre_total,
            "val_recall": rec_total,
            "val_f1": qual_total,
            "val_apls": mean_apls,
            "val_tls_correct": mean_tcor,
            "val_tls_tooshort": mean_tshr,
            "val_tls_toolong": mean_tlng,
            "val_tls_infeasible": mean_tinf,
            "epoch": epoch,
            "fold": self.fold
        })

        if epoch % self.save_every == 0 and len(preds) > 0:
            sample_pred = preds[0]
            if sample_pred.ndim == 2:
                sample_pred = np.stack([sample_pred] * 3, axis=-1)
            wandb.log({"example_prediction": wandb.Image(sample_pred, caption=f"Fold {self.fold} Epoch {epoch+1}")})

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
    parser.add_argument("--resume", type=str, choices=["no"] + save_types, default="no",
                    help="Resume from checkpoint if not 'no'")
    parser.add_argument("--training_order", type=str, choices=["epoch_by_epoch", "fold_by_fold"],
                        default="fold_by_fold", help="Choose training order: 'epoch_by_epoch' (all folds per epoch) or 'fold_by_fold' (complete training for one fold before next)")
    # Added argument to enable wandb logging
    parser.add_argument("--wandb_enable", action="store_true", help="Enable wandb logging")
    args, _ = parser.parse_known_args()

    config_full = nt.yaml_read(args.config_file)
    config_params = merge_config(config_full)
    for key, value in config_params.items():
        setattr(args, key, value)

    os.makedirs(args.output_path, exist_ok=True)
    copyfile(args.config_file, os.path.join(args.output_path, "main.config"))
    copyfile(__file__, os.path.join(args.output_path, "main.py"))
    copyfile('./dataloaders/general_dataset.py', os.path.join(args.output_path, "general_dataset.py"))
        
    logger = logging.getLogger(__name__)
    nt.config_logger(os.path.join(args.output_path, "main.log"))
    
    # Enable wandb only if args.wandb_enable is True.
    if args.wandb_enable:
        wandb.login(key=args.wandb_api)
    else:
        # Create a dummy wandb class so that calls to wandb.log, wandb.init, etc. do nothing.
        class DummyRun:
            def __init__(self):
                self.summary = {}
        dummy_run = DummyRun()
        class DummyWandb:
            def log(self, *args, **kwargs):
                pass
            def init(self, *args, **kwargs):
                return self
            def finish(self):
                pass
            def define_metric(self, *args, **kwargs):
                pass
            def watch(self, *args, **kwargs):
                pass
            @property
            def run(self):
                return dummy_run
            def Image(self, image, caption=""):
                return image
        wandb = DummyWandb()

    trainers = {}
    for fold_idx in range(args.num_folds):
        args.fold = fold_idx
        fold_output_dir = os.path.join(args.output_path, f"fold_{fold_idx}")
        os.makedirs(fold_output_dir, exist_ok=True)
        logger.info(f"Starting fold {fold_idx} at {fold_output_dir}")

        run = wandb.init(project=args.wandb_project, config=vars(args), group="cross_validation", name=f"fold_{fold_idx}")
        wandb.define_metric("train_loss", summary="min")
        wandb.define_metric("val_loss", summary="min")
        wandb.define_metric("val_precision", summary="max")
        wandb.define_metric("val_recall", summary="max")
        wandb.define_metric("val_f1", summary="max")
        wandb.define_metric("val_apls", summary="max")
        wandb.define_metric("val_tls_correct", summary="max")
        wandb.define_metric("val_tls_tooshort", summary="max")
        wandb.define_metric("val_tls_toolong", summary="max")
        wandb.define_metric("val_tls_infeasible", summary="min")

        test_crop_size = getattr(args, "crop_size_test", args.crop_size)

        from dataloaders.general_dataset import GeneralDataset 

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
            margin_size=args.margin_size,
            fold_random_state=getattr(args, "fold_random_state", 42),
            save_inds_path=getattr(args, "save_inds_path", 'logs/'),
            multiplier_size=args.multiplier_size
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
            margin_size=args.margin_size,
            fold_random_state=getattr(args, "fold_random_state", 42),
            save_inds_path=getattr(args, "save_inds_path", 'logs/'),
            multiplier_size=args.multiplier_size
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
            margin_size=args.margin_size,
            fold_random_state=getattr(args, "fold_random_state", 42),
            save_inds_path=getattr(args, "save_inds_path", 'logs/'),
            multiplier_size=args.multiplier_size
        )
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")

        out_channels = args.num_classes
        if args.network_name.lower() == 'unet':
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
        elif args.network_name.lower() == 'unetbin':
            model = UNetBin(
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
        wandb.watch(model, log="all", log_freq=args.wandb_freq)

        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = None
        if args.lr_decay:
            lr_lambda = lambda it: 1/(1+it*args.lr_decay_factor)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        feat_ex = VGG19FeatureExtractor().to(device)

        feat_ex.eval()

        # class_weights = compute_class_weights((nt.from_torch(dp)[nt.from_torch(dp)!=IGNORE] for batch in train_loader for dp in batch[args.label]), args.num_classes)
        counts = compute_class_counts((nt.from_torch(dp) for batch in train_loader for dp in batch[args.label]), num_classes=2)
        print("Class counts:", counts)
        class_weights = compute_class_weights_from_counts(counts)
        print("Computed class weights:", class_weights)
        pos_weight_value = compute_pos_weight(counts)
        print("Computed pos_weight:", pos_weight_value)
        pos_weight_tensor = torch.tensor([pos_weight_value], dtype=torch.float32)
        logger.warning("Class weights {}.".format(class_weights))


        # loss_function1 = torch.nn.BCEWithLogitsLoss(pos_weight=torch.Tensor([class_weights[1]])).to(device)
        loss_function1 = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor).to(device)
        loss_function2 = torch.nn.MSELoss().to(device)
        print("Loss function with pos_weight:", loss_function1)
        
        
        checkpoint_dir = os.path.join(fold_output_dir, "checkpoints")
        print(f"Checkpoint directory: {checkpoint_dir}")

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
            out_channels=args.num_classes,
            margin_size=args.margin_size,
            crop_size=args.crop_size,
            num_epochs=args.num_epochs,
            use_amp=args.use_amp,
            checkpoint_dir=checkpoint_dir,
            print_every=args.print_every,
            malis_lr=args.malis_lr,
            scheduler=scheduler,
            training_initial_epoch_custom_loss=args.training_initial_epoch_custom_loss,
            validation_initial_epoch_apls=args.validation_initial_epoch_apls,
            validation_initial_epoch_tls=args.validation_initial_epoch_tls,
            save_every=args.save_every,
            valid_every=args.valid_every,
            fold=fold_idx,
            config=args,
            feat_ex=feat_ex,
            alpha=args.alpha
        )

        start_epoch = trainer.load_checkpoint(args.resume)

        trainers[fold_idx] = {"trainer": trainer, "current_epoch": start_epoch, "logger": logger}
    

    total_epochs = args.num_epochs
    if args.training_order == "epoch_by_epoch":
        for epoch in range(total_epochs):
            print(f"\n==== Global Epoch {epoch+1}/{total_epochs} ====")
            for fold_idx, info in trainers.items():
                trainer = info["trainer"]
                current_epoch = info["current_epoch"]
                logger = info["logger"]
                if epoch >= current_epoch:
                    logger.info(f"\n--- Training fold {fold_idx}, epoch {epoch+1} ---")
                    trainer.train_epoch(epoch)
                    if (epoch % args.valid_every) == 0 or epoch == 50:
                        trainer.validate_test(epoch, "valid")
                    trainer.save_checkpoint(epoch, save_type="last")
                    trainers[fold_idx]["current_epoch"] = epoch + 1
    elif args.training_order == "fold_by_fold":
        for fold_idx, info in trainers.items():
            trainer = info["trainer"]
            logger = info["logger"]
            current_epoch = info["current_epoch"]
            print(f"\n==== Training Fold {fold_idx} for all epochs ====")
            for epoch in range(current_epoch, total_epochs):
                logger.info(f"\n--- Training fold {fold_idx}, epoch {epoch+1} ---")
                trainer.train_epoch(epoch)
                if (epoch % args.valid_every) == 0 or epoch == 50:
                    trainer.validate_test(epoch, "valid")
                trainer.save_checkpoint(epoch, save_type="last")
                trainers[fold_idx]["current_epoch"] = epoch + 1

    # Uncomment the following block to run testing after training.
    # final_test_losses = []
    # for fold_idx, info in trainers.items():
    #     trainer = info["trainer"]
    #     logger = info["logger"]
    #     logger.info(f"Starting testing for fold {fold_idx}...")
    #     test_metrics = trainer.validate_test(epoch, "test")
    #     logger.info(f"Fold {fold_idx} Test Metrics: {test_metrics}")
    #     final_test_losses.append(test_metrics["loss"])
    #     wandb.log({"fold_test_loss": test_metrics["loss"]})
    #
    # mean_test_loss = sum(final_test_losses) / len(final_test_losses)
    # print("\n====== Cross-validation Results ======")
    # print(f"Per-fold test losses: {final_test_losses}")
    # print(f"Average test loss: {mean_test_loss:.4f}")
    # wandb.run.summary["final_test_loss"] = mean_test_loss

    wandb.finish()
