import cv2
import numpy as np
import torch
import torch.nn as nn
import skimage.graph
import random
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from utils import *
from graph_from_skeleton import graph_from_skeleton
import matplotlib.pyplot as plt
from skimage.morphology import disk

device = 'cuda' if torch.cuda.is_available() else 'cpu'
__all__ = ["MSELoss", 'DijkstraLoss']

class MSELoss(nn.Module):

    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, predictions, targets, sample_weights=None):
        # Compute the MSE loss
        loss = (predictions - targets).pow(2)
        if sample_weights is not None:
            loss *= sample_weights

        if self.ignore_index is not None:
            loss = loss[targets != self.ignore_index]

        return loss.mean()

class DijkstraLoss(nn.Module):
    def __init__(self, window_size=128):
        super().__init__()
        self.window_size = window_size

    def find_min_in_radius(self, array: np.ndarray, center: tuple, radius: float):
        """
        Finds the coordinates of the minimum value inside a given radius from a center point.
        Uses skimage.morphology.disk for efficiency and adds visualization.
        """
        x0, y0 = center
        height, width = array.shape

        y_min, y_max = max(0, y0 - int(radius)), min(height, y0 + int(radius) + 1)
        x_min, x_max = max(0, x0 - int(radius)), min(width, x0 + int(radius) + 1)

        sub_image = array[y_min:y_max, x_min:x_max]

        disk_mask = disk(radius)
        mask_size = disk_mask.shape[0]

        mask_y, mask_x = min(mask_size, sub_image.shape[0]), min(mask_size, sub_image.shape[1])
        disk_mask = disk_mask[:mask_y, :mask_x]

        masked_values = np.where(disk_mask, sub_image, np.inf)

        min_idx = np.unravel_index(np.argmin(masked_values), masked_values.shape)

        min_coords = (y_min + min_idx[0], x_min + min_idx[1])
        return min_coords


    def short_loss(self, cost_tensor, pred_cost_map, ground_truth, start_point, end_point, dilation_radius=20, visualize=False):
        """
        Compute the short loss and visualize the shortest paths for both gt and pred.
        """

        dilated_image = np.zeros_like(ground_truth, dtype=np.uint8)
        cv2.line(dilated_image, start_point, end_point, color=1, thickness=dilation_radius)

        pred_cost_map = 20 - pred_cost_map
        dilated_image = dilated_image * pred_cost_map
        dilated_image = 20 - dilated_image
        dilated_image = np.where(dilated_image == 20, float('inf'), dilated_image)
        
        
        
        
        
        path_cost = torch.tensor(0.0, requires_grad=True).to(device)
        
        start_refined = self.find_min_in_radius(dilated_image, start_point, radius=5)
        end_refined = self.find_min_in_radius(dilated_image, end_point, radius=5)


        dilated_image = np.maximum(dilated_image, 0) + 0.00001
    
        
        try:

            path_coords, _ = skimage.graph.route_through_array(
                dilated_image, start=start_refined, end=end_refined, fully_connected=True, geometric=True)

            path_viz = path_coords
            path_coords = np.transpose(np.array(path_coords), (1, 0))
            path_cost = torch.sum(cost_tensor[path_coords[0], path_coords[1]] ** 2).to(device)

            if visualize:
                self.visualize_paths(ground_truth, dilated_image, [(0,0)], path_viz, start_refined, end_refined, 0, path_cost)

            return path_cost
        except Exception as e:
            self.visualize_paths(ground_truth, dilated_image, [(0,0)], [(0,0)], start_refined, end_refined, 0, path_cost)

            return path_cost

    def forward(self, predictions, ground_truths):
        
        batch_size = predictions.size(0)

        total_loss = 0.0


        for b in range(batch_size):

            full_prediction_map = predictions[b, 0]
            full_ground_truth_mask = ground_truths[b, 0].detach().cpu().numpy()

            assert ground_truths.shape[-1] % self.window_size == 0, "shape must be divisible by window size"
            num_windows_height = ground_truths.shape[-2] // self.window_size
            num_windows_width = ground_truths.shape[-1] // self.window_size

            crop_loss_sum = 0.0

            for i in range(num_windows_height):
                for j in range(num_windows_width):
                    window_pred = full_prediction_map[i * full_prediction_map.shape[0] // num_windows_height:(i + 1) * full_prediction_map.shape[0] // num_windows_height, :]
                    window_pred = window_pred[:, j * full_prediction_map.shape[1] // num_windows_width:(j + 1) * full_prediction_map.shape[1] // num_windows_width]
                    window_gt = full_ground_truth_mask[i * full_prediction_map.shape[0] // num_windows_height:(i + 1) * full_prediction_map.shape[0] // num_windows_height, :]
                    window_gt = 1 - window_gt[:, j * full_prediction_map.shape[1] // num_windows_width:(j + 1) * full_prediction_map.shape[1] // num_windows_width]

                    skeleton = skeletonize(1 - window_gt)

                    graph = graph_from_skeleton(skeleton, angle_range=(180,190), dist_line=3,
                        dist_node=10, verbose=False)

                    edges = list(graph.edges())

                    window_loss = 0.0
                    while list(graph.edges()):
                        edges = list(graph.edges())
                        edge = random.choice(edges)
                        node_idx1 = edge[0]
                        node_idx2 = edge[1]

                        node1 = list(graph.nodes)[node_idx1]
                        node2 = list(graph.nodes)[node_idx2]

                        node1_pos = graph.nodes()[node1]['pos']
                        node2_pos = graph.nodes()[node2]['pos']

                        # target_point1 = (node1_pos[1], node1_pos[0])
                        # target_point2 = (node2_pos[1], node2_pos[0])

                        single_loss = self.short_loss(
                            window_pred,
                            window_pred.detach().cpu().numpy(),
                            window_gt,
                            node1_pos,
                            node2_pos,
                            dilation_radius=10,
                        )

                        graph.remove_edge(*edge)
                        window_loss += single_loss
                    crop_loss_sum += window_loss
            total_loss += crop_loss_sum
        return total_loss / batch_size if batch_size > 0 else 0

