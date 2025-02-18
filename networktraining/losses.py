import torch
from torch import nn
from .utils import torch_version_major, torch_version_minor
import networkx as nx
# import malis as m
from scipy.ndimage.morphology import binary_dilation as bind
from skimage import measure
import numpy as np
import multiprocessing
import numpy as np
from scipy.ndimage import gaussian_filter
import skimage.graph
import random
from scipy.ndimage import distance_transform_edt
from graph_from_skeleton.utils import *
from graph_from_skeleton.graph_from_skeleton import graph_from_skeleton
import cv2
from skimage.morphology import disk, skeletonize
from utils.dataloader_helper import loss_crop_graph
from utils.dataloader_helper import crop_graph

__all__ = ["CrossEntropyLoss"]
device = "cuda"
class CrossEntropyLoss(nn.Module):

    def __init__(self, class_weights, ignore_index=255):
        super().__init__()

        if torch_version_major==0 and torch_version_minor<=3:
            self.loss = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights),
                                            ignore_index=ignore_index,
                                            reduce=False)
        else:
            self.loss = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights),
                                            ignore_index=ignore_index,
                                            reduction='none')

    def forward(self, pred, target, weights=None):

        loss = self.loss(pred, target)
        if weights is not None:
            loss *= weights

        return loss.mean()



class DijkstraLoss_v4(nn.Module):
    def __init__(self, window_size=128):
        super().__init__()
        self.window_size = window_size

    def visualize_paths(self, ground_truth_image, prediction_image, ground_truth_path, predicted_path, start_point, end_point, ground_truth_cost, predicted_cost, save_path="shortest_paths_visualization.png"):
        """
        Visualize the shortest paths on ground truth and prediction, and display the costs.
        """
        plt.figure(figsize=(12, 6))

        # Plot shortest path on ground truth
        plt.subplot(1, 2, 1)
        plt.imshow(ground_truth_image, cmap='viridis')
        for point in ground_truth_path:
            plt.plot(point[1], point[0], 'r.', markersize=2)  # Ground truth path
        plt.scatter([start_point[1], end_point[1]], [start_point[0], end_point[0]], c='blue', label='Endpoints')
        plt.title("Shortest Path on Ground Truth")
        plt.colorbar()
        plt.legend()

        # Add cost under the plot
        plt.figtext(0.3, 0.06, f"Cost: {ground_truth_cost:.2f} len: {len(ground_truth_path):.2f}", ha="center", fontsize=12)

        # Plot shortest path on prediction
        plt.subplot(1, 2, 2)
        plt.imshow(prediction_image, cmap='viridis')
        for point in predicted_path:
            plt.plot(point[1], point[0], 'r.', markersize=2)  # Predicted path
        plt.scatter([start_point[1], end_point[1]], [start_point[0], end_point[0]], c='red', label='Endpoints')
        plt.title("Shortest Path on Prediction")
        plt.colorbar()
        plt.legend()

        # Add cost under the plot
        plt.figtext(0.7, 0.06, f"Cost: {predicted_cost:.2f} len: {len(predicted_path):.2f}", ha="center", fontsize=12)

        plt.tight_layout()
        # plt.savefig(save_path)
        # plt.close()
        plt.show()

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

        if len(masked_values) != 0:
            min_idx = np.unravel_index(np.argmin(masked_values), masked_values.shape)
        else: 
            min_idx = (0,0)

        min_coords = (y_min + min_idx[0], x_min + min_idx[1])
        return min_coords


    def short_loss(self, cost_tensor, pred_cost_map, ground_truth, start_point, end_point, dilation_radius=20, visualize=False):
        """
        Compute the short loss and visualize the shortest paths for both gt and pred.
        """

        dilated_image = np.zeros_like(ground_truth, dtype=np.uint8)
        # print(start_point)
        # import matplotlib.pyplot as plt 
        # plt.imshow(dilated_image)
        # plt.show()

        start_point = (int(start_point[0]), int(start_point[1]))
        end_point   = (int(end_point[0]), int(end_point[1]))
        dilation_radius = int(dilation_radius)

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

    def forward(self, predictions, ground_truths, complete_graphs):
        
        batch_size = predictions.size(0)

        total_loss = 0.0

        # print('complete_graphs '*5, len(complete_graphs))
        # print('batch_size '*5, batch_size)
        # print('predictions ', predictions.shape)
        # print('ground_truths ', ground_truths.shape)
        for b in range(batch_size):

            full_prediction_map = predictions[b, 0]
            full_ground_truth_mask = ground_truths[b, 0].detach().cpu().numpy()
            complete_graph = complete_graphs[b]

            # from utils.dataloader_helper import plot_image_graph
            # plot_image_graph(full_ground_truth_mask, complete_graph)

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

                    graph = crop_graph(complete_graph,
                                        ymin=i * full_prediction_map.shape[0] // num_windows_height,
                                        xmin=j * full_prediction_map.shape[1] // num_windows_width,
                                        ymax=(i + 1) * full_prediction_map.shape[0] // num_windows_height,
                                        xmax=(j + 1) * full_prediction_map.shape[1] // num_windows_width)
                    
                    # from utils.dataloader_helper import plot_image_graph
                    # plot_image_graph(window_gt, graph)

                    edges = list(graph.edges())

                    window_loss = 0.0
                    while list(graph.edges()):
                        edges = list(graph.edges())

                        # print("All Edges in the Graph:")
                        # for edge in edges:
                            # print(edge)
                        # print(len(edges), "=" * 30)

                        edge = random.choice(edges)
                        # print("Selected Edge:", edge)
                        # print('ground_truths:', ground_truths.shape)
                        node_1 = edge[0]
                        node_2 = edge[1]
                        
                        node_idx1 = list(graph.nodes).index(node_1)
                        node_idx2 = list(graph.nodes).index(node_2)

                        node1 = list(graph.nodes)[node_idx1]
                        node2 = list(graph.nodes)[node_idx2]

                        node1_pos = graph.nodes()[node1]['pos']
                        node2_pos = graph.nodes()[node2]['pos']

                        # print(node1_pos[0], node1_pos[1])
                        # print(node2_pos[0], node2_pos[1])
                        # print(node_1==node_2)
                        # print('*'*20)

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





class DijkstraLoss_v3(nn.Module):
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

class DijkstraLoss_v2(nn.Module):
    def __init__(self, nb_paths=4, W_Wind=4, H_Wind=4, nms_radius=10):
        super().__init__()
        self.nb_paths = nb_paths
        self.W_Wind = W_Wind
        self.H_Wind = H_Wind
        self.nms_radius = nms_radius

    def find_min_in_radius(self, image: np.ndarray, center: tuple, radius: float):
        """
        Finds the coordinates of the minimum value inside a given radius from a center point.
        Uses skimage.morphology.disk for efficiency and adds visualization.
        """
        y0, x0 = center
        height, width = image.shape

        y_min, y_max = max(0, y0 - int(radius)), min(height, y0 + int(radius) + 1)
        x_min, x_max = max(0, x0 - int(radius)), min(width, x0 + int(radius) + 1)

        sub_image = image[y_min:y_max, x_min:x_max]

        disk_mask = disk(radius)
        mask_size = disk_mask.shape[0]
        
        mask_y, mask_x = min(mask_size, sub_image.shape[0]), min(mask_size, sub_image.shape[1])
        disk_mask = disk_mask[:mask_y, :mask_x]

        masked_values = np.where(disk_mask, sub_image, -np.inf)

        min_idx = np.unravel_index(np.argmax(masked_values), masked_values.shape)

        min_coords = (y_min + min_idx[0], x_min + min_idx[1])


        return min_coords

    def short_loss(self, Gg, pred, gt, source, target, dilation_radius=10, visualize=False):
        """
        Compute the short loss and visualize the shortest paths for both gt and pred.
        """
        
        binary_image = np.zeros_like(gt, dtype=np.uint8)
        
        cv2.line(binary_image, (source[1], source[0]), (target[1], target[0]), color=1, thickness=20)
        dilated_image = binary_image

        pred = 20 - pred
        dilated_image = dilated_image * pred
        dilated_image = 20 - dilated_image
        dilated_image = np.where(dilated_image == 20, float('inf'), dilated_image)


        cost_pr = torch.tensor(0.0, requires_grad=True).to(device)
        
        
        source_p = self.find_min_in_radius(pred, source, radius=8)
        target_p = self.find_min_in_radius(pred, target, radius=8)
        
        # source_p = source
        # target_p = target

        
        try:

            path_pr, _ = skimage.graph.route_through_array(
                dilated_image, start=source_p, end=target_p, fully_connected=True, geometric=True)

            
            path_pr = np.transpose(np.array(path_pr), (1, 0))
            cost_pr = torch.sum(Gg[path_pr[0], path_pr[1]] ** 2).to(device)
            
            if visualize: 
                self.visualize_paths(gt, dilated_image, [(0,0)], path_pr, source_p, target_p, 0, cost_pr)

            return cost_pr ** 2

            
        except Exception as e:
            return cost_pr ** 2

    def forward(self, pred, gt, weights=None):
        """
        Compute Dijkstra-based loss for a batch of predictions and ground truths,
        and visualize the shortest paths for some images.
        """

        batch_size = pred.size(0)
        total_loss = 0.0


        for b in range(batch_size):

            not_cropped_im = pred[b, 0]#.detach().cpu().numpy()
            not_cropped_im_binary = gt[b, 0].detach().cpu().numpy()
            
            
            H_Wind = self.H_Wind
            W_Wind = self.W_Wind
            sum_of_crop_losses = 0.0
            
            for i in range(H_Wind):
                for j in range(W_Wind):
                    im = not_cropped_im[i * not_cropped_im.shape[0] // H_Wind:(i + 1) * not_cropped_im.shape[0] // H_Wind, :]
                    im = im[:, j * not_cropped_im.shape[1] // W_Wind:(j + 1) * not_cropped_im.shape[1] // W_Wind]
                    
                    
                    im_binary = not_cropped_im_binary[i * not_cropped_im.shape[0] // H_Wind:(i + 1) * not_cropped_im.shape[0] // H_Wind, :]
                    im_binary = 1 - im_binary[:, j * not_cropped_im.shape[1] // W_Wind:(j + 1) * not_cropped_im.shape[1] // W_Wind]

                    skel = skeletonize(1 - im_binary)
                    
                    
                    G = graph_from_skeleton(skel, angle_range=(170,190), dist_line=3, 
                        dist_node=10, verbose=False)

                    edges = list(G.edges())
                    
                    loss = 0.0
                    while list(G.edges()):
                        edges = list(G.edges())
                        edge = random.choice(edges)
                        hem1 = edge[0]
                        hem2 = edge[1]
                        
                        node1 = list(G.nodes)[hem1]
                        node2 = list(G.nodes)[hem2]
                        
                        node1_pos_tuple = G.nodes()[node1]['pos']
                        node2_pos_tuple = G.nodes()[node2]['pos']
                        
                        tar1 = (node1_pos_tuple[1], node1_pos_tuple[0])
                        tar2 = (node2_pos_tuple[1], node2_pos_tuple[0])
                        
                        single = self.short_loss(
                            im,
                            im.detach().cpu().numpy(),
                            im_binary + 0.001,
                            tar1,
                            tar2,
                            dilation_radius=10,
                        )
                        
                        G.remove_edge(*edge)
                        
                        
                        
                        loss += single


                    sum_of_crop_losses += loss
            
                    
            total_loss += sum_of_crop_losses
            

        return total_loss / batch_size if batch_size > 0 else 0
    
class DijkstraLoss(nn.Module):
    def __init__(self, nb_paths=4, W_Wind=4, H_Wind=4, nms_radius=10):
        super().__init__()
        self.nb_paths = nb_paths
        self.W_Wind = W_Wind
        self.H_Wind = H_Wind
        self.nms_radius = nms_radius
        

    def short_loss(self, Gg, pred, gt, source, target, dilation_radius=10, visualize=False):
        """
        Compute the short loss and visualize the shortest paths for both gt and pred.
        """
        flag1 = 0
        flag2 = 0
        binary_image = np.zeros_like(gt, dtype=np.uint8)

        try:
            # Shortest path on ground truth
            path_gt, _ = skimage.graph.route_through_array(
                gt, start=source, end=target, fully_connected=True, geometric=True)
            
            cost_gt = 0
            cost_gt_2 = 0

            for i in range(len(path_gt) - 1):
                if path_gt[i][0] == path_gt[i + 1][0] or path_gt[i][1] == path_gt[i + 1][1]:
                    cost_gt += (gt[path_gt[i]]) + 1
                    cost_gt_2 += (gt[path_gt[i]]) + 0
                else:
                    cost_gt += (gt[path_gt[i]]) + np.sqrt(2)
                    cost_gt_2 += (gt[path_gt[i]]) + 0

            # binary_image[path_gt] = 1
            for point in path_gt:
                binary_image[point] = 1


        except Exception as e:
            flag1 = 1

        if cost_gt_2 > 50 or flag1 == 1:
            return 0
        
        dilated_image = bind(binary_image, iterations=dilation_radius)
        pred = 20 - pred
        dilated_image = dilated_image * pred
        dilated_image = 20 - dilated_image
        dilated_image = np.where(dilated_image == 20, float('inf'), dilated_image)

        cost_pr = 0

        try:
            # Shortest path on dilated image (pred)
            path_pr, _ = skimage.graph.route_through_array(
                dilated_image, start=source, end=target, fully_connected=True, geometric=True)
            
            for i in range(len(path_pr) - 1):
                if path_pr[i][0] == path_pr[i + 1][0] or path_pr[i][1] == path_pr[i + 1][1]:
                    cost_pr += (Gg[path_pr[i]]) + 1
                else:
                    cost_pr += (Gg[path_pr[i]]) + np.sqrt(2)

        except Exception as e:
            flag2 = 1

        if visualize and flag1 == 0 and flag2 == 0 and ((cost_gt - cost_pr)**2 > 0.2):
            self.visualize_paths(gt, dilated_image, path_gt, path_pr, source, target, cost_gt, cost_pr)

        if flag1 == 1 and flag2 == 1:
            return 0
        elif flag1 == 0 and flag2 == 0:
            return (cost_gt - cost_pr) ** 2
        
        elif flag1 == 0 and flag2 == 1:
            return (cost_gt - cost_pr) ** 2
        else:
            print("THIS CODE")
            return 9999999.9

    def non_maximum_suppression(self, im, threshold, radius):
        """
        Perform non-maximum suppression on a single image.
        Expecting shape (height, width) for `im`.
        """

        assert len(im.shape) == 2, "Input to non_maximum_suppression must be 2D."
        H, W = im.shape
        V = [(i, j) for i in range(H) for j in range(W) if im[i, j] < threshold]
        V_sorted = sorted(V, key=lambda x: im[x[0], x[1]])
        # print('length', len(V_sorted))
        V_filtered = []
        for i in range(len(V_sorted)):
            x, y = V_sorted[i]
            add_point = True
            for j in range(i + 1, len(V_sorted)):
                x_prime, y_prime = V_sorted[j]
                distance = np.sqrt((x_prime - x)**2 + (y_prime - y)**2)
                if distance < radius:
                    add_point = False
                    break
            if add_point:
                V_filtered.append((x, y))
        return V_filtered

    def forward(self, pred, gt, weights=None):
        """
        Compute Dijkstra-based loss for a batch of predictions and ground truths,
        and visualize the shortest paths for some images.
        """

        batch_size = pred.size(0)
        total_loss = 0.0

        for b in range(batch_size):
            import time
            start_time = time.time()

            
            not_cropped_im = pred[b, 0]#.detach().cpu().numpy()
            not_cropped_im_binary = gt[b, 0].detach().cpu().numpy()
            
            H_Wind = self.H_Wind
            W_Wind = self.W_Wind
            sum_of_crop_losses = 0.0
            
            
            for i in range(H_Wind):
                for j in range(W_Wind):
                    
                    im = not_cropped_im[i * not_cropped_im.shape[0] // H_Wind:(i + 1) * not_cropped_im.shape[0] // H_Wind, :]
                    im = im[:, j * not_cropped_im.shape[1] // W_Wind:(j + 1) * not_cropped_im.shape[1] // W_Wind]
                    
                    im_binary = not_cropped_im_binary[i * not_cropped_im.shape[0] // H_Wind:(i + 1) * not_cropped_im.shape[0] // H_Wind, :]
                    im_binary = im_binary[:, j * not_cropped_im.shape[1] // W_Wind:(j + 1) * not_cropped_im.shape[1] // W_Wind]
#                     im_binary =  distance_transform_edt(1-im_binary)
#                     im_binary[im_binary > 20] = 20.0
                    
                    im_binary_jus = np.random.normal(im_binary, scale=0.001)
                    radius = self.nms_radius
                    threshold = 0.05
                    thresholded_im = np.where(im_binary_jus > threshold, 20, im_binary_jus)

                    targets = self.non_maximum_suppression(thresholded_im, threshold, radius)


                    if len(targets) < 2:  # Not enough targets to compute paths
                        continue

                    loss = 0
                    for _ in range(self.nb_paths):
                        tar1 = targets[random.randint(0, len(targets) - 1)]
                        tar2 = targets[random.randint(0, len(targets) - 1)]

                        if tar1 == tar2:
                            continue

                        single = self.short_loss(
                            im,
                            im.detach().cpu().numpy(),
                            im_binary + 0.001,
                            tar1,
                            tar2,
                            dilation_radius=10,
                        )
                        loss += single

                    sum_of_crop_losses += loss
            
                    
            total_loss += sum_of_crop_losses

            end_time = time.time()
            elapsed_time = end_time - start_time

        return total_loss / batch_size if batch_size > 0 else 0
    
    
class MALA(nn.Module):

    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, pred, target, malis_lr=1, malis_lr_pos=1, weights=None):
        pred_np = pred.cpu().detach().numpy()
        target_np = target.cpu().detach().numpy()
        B,C,H,W = pred_np.shape

        weights_n = np.zeros(pred_np.shape)
        weights_p = np.zeros(pred_np.shape)

        nodes_indexes = np.arange(H*W).reshape(H,W)
        nodes_indexes_h = np.vstack([nodes_indexes[:,:-1].ravel(), nodes_indexes[:,1:].ravel()]).tolist()
        nodes_indexes_v = np.vstack([nodes_indexes[:-1,:].ravel(), nodes_indexes[1:,:].ravel()]).tolist()
        nodes_indexes = np.hstack([nodes_indexes_h, nodes_indexes_v])
        nodes_indexes = np.uint64(nodes_indexes)

        costs_h = np.minimum(pred_np[:,:,:,:-1], pred_np[:,:,:,1:]).reshape(B,-1)
        costs_v = np.minimum(pred_np[:,:,:-1,:], pred_np[:,:,1:,:]).reshape(B,-1)
        costs = np.hstack([costs_h, costs_v])
        costs = np.float32(costs)

        gtcosts_h = np.minimum(target_np[:,:,:,:-1], target_np[:,:,:,1:]).reshape(B,-1)
        gtcosts_v = np.minimum(target_np[:,:,:-1,:], target_np[:,:,1:,:]).reshape(B,-1)
        gtcosts = np.hstack([gtcosts_h, gtcosts_v])
        gtcosts = np.float32(gtcosts)

        costs_n = costs.copy()
        costs_p = costs.copy()
        ## Depending on your clip values
        costs_n[gtcosts == 1] = 20
        costs_p[gtcosts == 0] = 0
#         gtcosts[gtcosts > 20] = 20

        for i in range(len(pred_np)):
            sg_gt = measure.label(target_np[i,0])
            sg_gt[sg_gt==0] = sg_gt.max()+1    
            
            edge_weights_n = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
                                   nodes_indexes[1], costs_n[i], 0)

            edge_weights_p = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
                                   nodes_indexes[1], costs_p[i], 1)


            num_pairs_n = np.sum(edge_weights_n)
            if num_pairs_n > 0:
                edge_weights_n = edge_weights_n/num_pairs_n

            num_pairs_p = np.sum(edge_weights_p)
            if num_pairs_p > 0:
                edge_weights_p = edge_weights_p/num_pairs_p

            ## Depending on your clip values
            edge_weights_n[gtcosts[i] == 1] = 0
            edge_weights_p[gtcosts[i] == 0] = 0

            malis_w = edge_weights_n.copy()

            malis_w_h, malis_w_v = np.split(malis_w, 2)
            malis_w_h, malis_w_v = malis_w_h.reshape(H,W-1), malis_w_v.reshape(H-1,W)

            nodes_weights = np.zeros((H,W), np.float32)
            nodes_weights[:,:-1] += malis_w_h
            nodes_weights[:,1:] += malis_w_h
            nodes_weights[:-1,:] += malis_w_v
            nodes_weights[1:,:] += malis_w_v

            weights_n[i, 0] = nodes_weights

            malis_w = edge_weights_p.copy()

            malis_w_h, malis_w_v = np.split(malis_w, 2)
            malis_w_h, malis_w_v = malis_w_h.reshape(H,W-1), malis_w_v.reshape(H-1,W)

            nodes_weights = np.zeros((H,W), np.float32)
            nodes_weights[:,:-1] += malis_w_h
            nodes_weights[:,1:] += malis_w_h
            nodes_weights[:-1,:] += malis_w_v
            nodes_weights[1:,:] += malis_w_v

            weights_p[i, 0] = nodes_weights
    
        loss_n = (pred).pow(2)
        loss_p = (20-pred).pow(2)
        loss = malis_lr * loss_n * torch.Tensor(weights_n).cuda() + malis_lr_pos * loss_p * torch.Tensor(weights_p).cuda()

        return loss.sum()

class MSELoss(nn.Module):

    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, pred, target, weights=None):
        loss = (pred-target).pow(2)
        if weights is not None:
            loss *= weights

        if self.ignore_index is not None:
            loss = loss[target!=self.ignore_index]

        return loss.mean()

# class MALISLoss(nn.Module):
#
#     def __init__(self, ignore_index=255):
#         super().__init__()
#         self.ignore_index = ignore_index
#
#     def forward(self, pred, target, weights=None):
#         pred_np = pred.cpu().detach().numpy()
#         target_np = target.cpu().detach().numpy()
#         B,C,H,W = pred_np.shape
#         nodes_indexes = np.arange(H*W).reshape(H,W)
#         nodes_indexes_h = np.vstack([nodes_indexes[:,:-1].ravel(), nodes_indexes[:,1:].ravel()]).tolist()
#         nodes_indexes_v = np.vstack([nodes_indexes[:-1,:].ravel(), nodes_indexes[1:,:].ravel()]).tolist()
#         nodes_indexes = np.hstack([nodes_indexes_h, nodes_indexes_v])
#         nodes_indexes = np.uint64(nodes_indexes)
#
#         costs_h = (pred_np[:,:,:,:-1] + pred_np[:,:,:,1:]).reshape(B,-1)
#         costs_v = (pred_np[:,:,:-1,:] + pred_np[:,:,1:,:]).reshape(B,-1)
#         costs = np.hstack([costs_h, costs_v])
#         costs = np.float32(costs)
#
#         gtcosts_h = (target_np[:,:,:,:-1] + target_np[:,:,:,1:]).reshape(B,-1)
#         gtcosts_v = (target_np[:,:,:-1,:] + target_np[:,:,1:,:]).reshape(B,-1)
#         gtcosts = np.hstack([gtcosts_h, gtcosts_v])
#         gtcosts = np.float32(gtcosts)
#
#         costs[gtcosts > 20] = 20
#         gtcosts[gtcosts > 20] = 20
#
#         weights_n = np.zeros(pred_np.shape)
#
#         for i in range(len(pred_np)):
#             sg_gt = measure.label(bind((target_np[i,0] == 0), iterations=5)==0)
#
#             edge_weights = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
#                                    nodes_indexes[1], costs[i], 0)
#
#
#             num_pairs = np.sum(edge_weights)
#             if num_pairs > 0:
#                 edge_weights = edge_weights/num_pairs
#
#             edge_weights[gtcosts[i] >= 8] = 0
#
#             malis_w = edge_weights.copy()
#
#             malis_w_h, malis_w_v = np.split(malis_w, 2)
#             malis_w_h, malis_w_v = malis_w_h.reshape(H,W-1), malis_w_v.reshape(H-1,W)
#
#             nodes_weights = np.zeros((H,W), np.float32)
#             nodes_weights[:,:-1] += malis_w_h
#             nodes_weights[:,1:] += malis_w_h
#             nodes_weights[:-1,:] += malis_w_v
#             nodes_weights[1:,:] += malis_w_v
#
#             weights_n[i, 0] = nodes_weights
#
#         loss = (pred).pow(2)
# #         weights = (weights_n + weights_p)
# #         pixel_weights = np.zeros(loss.shape)
# #         for i, _ in enumerate(pixel_weights.ravel()):
# #             pixel_weights[0,i//loss.shape[1], i%loss.shape[1]] = weights_n[np.logical_or(edges[:,0]==(i), edges[:,1]==(i))].sum()
#         loss *= torch.Tensor(weights_n).cuda()
#
# #         if self.ignore_index is not None:
# #             loss = loss[target!=self.ignore_index]
#
#         return loss.sum()

class SnakesLoss(nn.Module):

    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, pred, target, weights=None):
        """
        TODO: complete loss function then add weights
        """

class MALISLoss(nn.Module):

    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, pred, target, weights=None):
        pred_np = pred.cpu().detach().numpy()
        target_np = target.cpu().detach().numpy()
        B,C,H,W = pred_np.shape

        nodes_indexes = np.arange(H*W).reshape(H,W)
        nodes_indexes_h = np.vstack([nodes_indexes[:,:-1].ravel(), nodes_indexes[:,1:].ravel()]).tolist()
        nodes_indexes_v = np.vstack([nodes_indexes[:-1,:].ravel(), nodes_indexes[1:,:].ravel()]).tolist()
        nodes_indexes = np.hstack([nodes_indexes_h, nodes_indexes_v])
        nodes_indexes = np.uint64(nodes_indexes)

        costs_h = (pred_np[:,:,:,:-1] + pred_np[:,:,:,1:]).reshape(B,-1)
        costs_v = (pred_np[:,:,:-1,:] + pred_np[:,:,1:,:]).reshape(B,-1)
        costs = np.hstack([costs_h, costs_v])
        costs = np.float32(costs)

        gtcosts_h = (target_np[:,:,:,:-1] + target_np[:,:,:,1:]).reshape(B,-1)
        gtcosts_v = (target_np[:,:,:-1,:] + target_np[:,:,1:,:]).reshape(B,-1)
        gtcosts = np.hstack([gtcosts_h, gtcosts_v])
        gtcosts = np.float32(gtcosts)

        costs_n = costs.copy()
        # costs_p = costs.copy()

        # costs_n[gtcosts > 20] = 20
        # costs_p[gtcosts < 10] = 0
        # gtcosts[gtcosts > 20] = 20

        weights_n = np.zeros(pred_np.shape)
        # weights_p = np.zeros(pred_np.shape)

        for i in range(len(pred_np)):
            sg_gt = measure.label(bind((target_np[i,0] == 0), iterations=5)==0)

            n1 = np.delete(nodes_indexes, np.where(costs_n[i] >= 20)[0], axis=1)

            edge_weights_n = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), n1[0], \
                                   n1[1], costs_n[i], 0)

            # edge_weights_p = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
            #                        nodes_indexes[1], costs_p[i], 1)


            num_pairs_n = np.sum(edge_weights_n)
            if num_pairs_n > 0:
                edge_weights_n = edge_weights_n/num_pairs_n

            # num_pairs_p = np.sum(edge_weights_p)
            # if num_pairs_p > 0:
            #     edge_weights_p = edge_weights_p/num_pairs_p

            edge_weights_n[gtcosts[i] >= 10] = 0
            # edge_weights_p[gtcosts[i] < 18] = 0

            malis_w = edge_weights_n.copy()

            malis_w_h, malis_w_v = np.split(malis_w, 2)
            malis_w_h, malis_w_v = malis_w_h.reshape(H,W-1), malis_w_v.reshape(H-1,W)

            nodes_weights = np.zeros((H,W), np.float32)
            nodes_weights[:,:-1] += malis_w_h
            nodes_weights[:,1:] += malis_w_h
            nodes_weights[:-1,:] += malis_w_v
            nodes_weights[1:,:] += malis_w_v

            weights_n[i, 0] = nodes_weights

            # malis_w = edge_weights_p.copy()
            #
            # malis_w_h, malis_w_v = np.split(malis_w, 2)
            # malis_w_h, malis_w_v = malis_w_h.reshape(H,W-1), malis_w_v.reshape(H-1,W)
            #
            # nodes_weights = np.zeros((H,W), np.float32)
            # nodes_weights[:,:-1] += malis_w_h
            # nodes_weights[:,1:] += malis_w_h
            # nodes_weights[:-1,:] += malis_w_v
            # nodes_weights[1:,:] += malis_w_v
            #
            # weights_p[i, 0] = nodes_weights

        loss_n = (pred).pow(2)
        # loss_p = (20 - pred).pow(2)
#         weights = (weights_n + weights_p)
#         pixel_weights = np.zeros(loss.shape)
#         for i, _ in enumerate(pixel_weights.ravel()):
#             pixel_weights[0,i//loss.shape[1], i%loss.shape[1]] = weights_n[np.logical_or(edges[:,0]==(i), edges[:,1]==(i))].sum()
        loss = loss_n * torch.Tensor(weights_n).cuda() #+ loss_p * torch.Tensor(weights_p).cuda()

#         if self.ignore_index is not None:
#             loss = loss[target!=self.ignore_index]

        return loss.sum()

class MALISLoss_window(nn.Module):

    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, pred, target, malis_lr, malis_lr_pos=0, weights=None):
        pred_np_full = pred.cpu().detach().numpy()
        target_np_full = target.cpu().detach().numpy()
        B,C,H,W = pred_np_full.shape

        weights_n = np.zeros(pred_np_full.shape)
        # weights_p = np.zeros(pred_np.shape)
        window = 64

        for k in range(H // window):
            for j in range(W // window):
                pred_np = pred_np_full[:,:,k*window:(k+1)*window,j*window:(j+1)*window]
                target_np = target_np_full[:,:,k*window:(k+1)*window,j*window:(j+1)*window]

                nodes_indexes = np.arange(window*window).reshape(window,window)
                nodes_indexes_h = np.vstack([nodes_indexes[:,:-1].ravel(), nodes_indexes[:,1:].ravel()]).tolist()
                nodes_indexes_v = np.vstack([nodes_indexes[:-1,:].ravel(), nodes_indexes[1:,:].ravel()]).tolist()
                nodes_indexes = np.hstack([nodes_indexes_h, nodes_indexes_v])
                nodes_indexes = np.uint64(nodes_indexes)

                costs_h = (pred_np[:,:,:,:-1] + pred_np[:,:,:,1:]).reshape(B,-1)
                costs_v = (pred_np[:,:,:-1,:] + pred_np[:,:,1:,:]).reshape(B,-1)
                costs = np.hstack([costs_h, costs_v])
                costs = np.float32(costs)

                gtcosts_h = (target_np[:,:,:,:-1] + target_np[:,:,:,1:]).reshape(B,-1)
                gtcosts_v = (target_np[:,:,:-1,:] + target_np[:,:,1:,:]).reshape(B,-1)
                gtcosts = np.hstack([gtcosts_h, gtcosts_v])
                gtcosts = np.float32(gtcosts)

                costs_n = costs.copy()
                # costs_p = costs.copy()

                costs_n[gtcosts > 20] = 20
                # costs_p[gtcosts < 10] = 0
                gtcosts[gtcosts > 20] = 20

                for i in range(len(pred_np)):
                    sg_gt = measure.label(bind((target_np[i,0] == 0), iterations=5)==0)

                    edge_weights_n = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
                                           nodes_indexes[1], costs_n[i], 0)

                    # edge_weights_p = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
                    #                        nodes_indexes[1], costs_p[i], 1)


                    num_pairs_n = np.sum(edge_weights_n)
                    if num_pairs_n > 0:
                        edge_weights_n = edge_weights_n/num_pairs_n

                    # num_pairs_p = np.sum(edge_weights_p)
                    # if num_pairs_p > 0:
                    #     edge_weights_p = edge_weights_p/num_pairs_p

                    edge_weights_n[gtcosts[i] >= 10] = 0
                    # edge_weights_p[gtcosts[i] < 18] = 0

                    malis_w = edge_weights_n.copy()

                    malis_w_h, malis_w_v = np.split(malis_w, 2)
                    malis_w_h, malis_w_v = malis_w_h.reshape(window,window-1), malis_w_v.reshape(window-1,window)

                    nodes_weights = np.zeros((window,window), np.float32)
                    nodes_weights[:,:-1] += malis_w_h
                    nodes_weights[:,1:] += malis_w_h
                    nodes_weights[:-1,:] += malis_w_v
                    nodes_weights[1:,:] += malis_w_v

                    weights_n[i, 0, k*window:(k+1)*window, j*window:(j+1)*window] = nodes_weights

                    # malis_w = edge_weights_p.copy()
                    #
                    # malis_w_h, malis_w_v = np.split(malis_w, 2)
                    # malis_w_h, malis_w_v = malis_w_h.reshape(H,W-1), malis_w_v.reshape(H-1,W)
                    #
                    # nodes_weights = np.zeros((H,W), np.float32)
                    # nodes_weights[:,:-1] += malis_w_h
                    # nodes_weights[:,1:] += malis_w_h
                    # nodes_weights[:-1,:] += malis_w_v
                    # nodes_weights[1:,:] += malis_w_v
                    #
                    # weights_p[i, 0] = nodes_weights

        loss_n = (pred).pow(2)
        # loss_p = (20 - pred).pow(2)
#         weights = (weights_n + weights_p)
#         pixel_weights = np.zeros(loss.shape)
#         for i, _ in enumerate(pixel_weights.ravel()):
#             pixel_weights[0,i//loss.shape[1], i%loss.shape[1]] = weights_n[np.logical_or(edges[:,0]==(i), edges[:,1]==(i))].sum()
        loss = malis_lr * loss_n * torch.Tensor(weights_n).cuda() #+ loss_p * torch.Tensor(weights_p).cuda()

#         if self.ignore_index is not None:
#             loss = loss[target!=self.ignore_index]

        return loss.sum()


class MALISLoss_window_pos(nn.Module):

    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, pred, target, malis_lr, malis_lr_pos, weights=None):
        pred_np_full = pred.cpu().detach().numpy()
        target_np_full = target.cpu().detach().numpy()
        B,C,H,W = pred_np_full.shape

        weights_n = np.zeros(pred_np_full.shape)
        weights_p = np.zeros(pred_np_full.shape)
        window = 32

        for k in range(H // window):
            for j in range(W // window):
                pred_np = pred_np_full[:,:,k*window:(k+1)*window,j*window:(j+1)*window]
                target_np = target_np_full[:,:,k*window:(k+1)*window,j*window:(j+1)*window]

                nodes_indexes = np.arange(window*window).reshape(window,window)
                nodes_indexes_h = np.vstack([nodes_indexes[:,:-1].ravel(), nodes_indexes[:,1:].ravel()]).tolist()
                nodes_indexes_v = np.vstack([nodes_indexes[:-1,:].ravel(), nodes_indexes[1:,:].ravel()]).tolist()
                nodes_indexes = np.hstack([nodes_indexes_h, nodes_indexes_v])
                nodes_indexes = np.uint64(nodes_indexes)

                costs_h = (pred_np[:,:,:,:-1] + pred_np[:,:,:,1:]).reshape(B,-1)
                costs_v = (pred_np[:,:,:-1,:] + pred_np[:,:,1:,:]).reshape(B,-1)
                costs = np.hstack([costs_h, costs_v])
                costs = np.float32(costs)

                gtcosts_h = (target_np[:,:,:,:-1] + target_np[:,:,:,1:]).reshape(B,-1)
                gtcosts_v = (target_np[:,:,:-1,:] + target_np[:,:,1:,:]).reshape(B,-1)
                gtcosts = np.hstack([gtcosts_h, gtcosts_v])
                gtcosts = np.float32(gtcosts)

                costs_n = costs.copy()
                costs_p = costs.copy()

                costs_n[gtcosts > 20] = 20
                costs_p[gtcosts < 10] = 0
                gtcosts[gtcosts > 20] = 20

                for i in range(len(pred_np)):
                    sg_gt = measure.label(bind((target_np[i,0] == 0), iterations=5)==0)
                   # sg_gt[sg_gt==0] = sg_gt.max()+1 

                    edge_weights_n = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
                                           nodes_indexes[1], costs_n[i], 0)

                    edge_weights_p = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
                                           nodes_indexes[1], costs_p[i], 1)


                    num_pairs_n = np.sum(edge_weights_n)
                    if num_pairs_n > 0:
                        edge_weights_n = edge_weights_n/num_pairs_n

                    num_pairs_p = np.sum(edge_weights_p)
                    if num_pairs_p > 0:
                        edge_weights_p = edge_weights_p/num_pairs_p

                    edge_weights_n[gtcosts[i] >= 10] = 0
                    edge_weights_p[gtcosts[i] < 18] = 0

                    malis_w = edge_weights_n.copy()

                    malis_w_h, malis_w_v = np.split(malis_w, 2)
                    malis_w_h, malis_w_v = malis_w_h.reshape(window,window-1), malis_w_v.reshape(window-1,window)

                    nodes_weights = np.zeros((window,window), np.float32)
                    nodes_weights[:,:-1] += malis_w_h
                    nodes_weights[:,1:] += malis_w_h
                    nodes_weights[:-1,:] += malis_w_v
                    nodes_weights[1:,:] += malis_w_v

                    weights_n[i, 0, k*window:(k+1)*window, j*window:(j+1)*window] = nodes_weights

                    malis_w = edge_weights_p.copy()

                    malis_w_h, malis_w_v = np.split(malis_w, 2)
                    malis_w_h, malis_w_v = malis_w_h.reshape(window,window-1), malis_w_v.reshape(window-1,window)

                    nodes_weights = np.zeros((window,window), np.float32)
                    nodes_weights[:,:-1] += malis_w_h
                    nodes_weights[:,1:] += malis_w_h
                    nodes_weights[:-1,:] += malis_w_v
                    nodes_weights[1:,:] += malis_w_v

                    weights_p[i, 0, k*window:(k+1)*window, j*window:(j+1)*window] = nodes_weights

        loss_n = (pred).pow(2)
        loss_p = (20 - pred).pow(2)
        loss = malis_lr * loss_n * torch.Tensor(weights_n).cuda() + malis_lr_pos * loss_p * torch.Tensor(weights_p).cuda()

        return loss.sum()

class MALISLoss_window_pos_multi(nn.Module):

    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, pred, target, malis_lr, malis_lr_pos, weights=None):
        pred_np_full = pred.cpu().detach().numpy()
        target_np_full = target.cpu().detach().numpy()
        B,C,H,W = pred_np_full.shape

        weights_n = np.zeros(pred_np_full.shape)
        weights_p = np.zeros(pred_np_full.shape)
        window = 64

        for k in range(H // window):
            for j in range(W // window):
                pred_np = pred_np_full[:,:,k*window:(k+1)*window,j*window:(j+1)*window]
                target_np = target_np_full[:,:,k*window:(k+1)*window,j*window:(j+1)*window]

                nodes_indexes = np.arange(window*window).reshape(window,window)
                nodes_indexes_h = np.vstack([nodes_indexes[:,:-1].ravel(), nodes_indexes[:,1:].ravel()]).tolist()
                nodes_indexes_v = np.vstack([nodes_indexes[:-1,:].ravel(), nodes_indexes[1:,:].ravel()]).tolist()
                nodes_indexes = np.hstack([nodes_indexes_h, nodes_indexes_v])
                nodes_indexes = np.uint64(nodes_indexes)

                costs_h = (pred_np[:,:,:,:-1] + pred_np[:,:,:,1:]).reshape(B,-1)
                costs_v = (pred_np[:,:,:-1,:] + pred_np[:,:,1:,:]).reshape(B,-1)
                costs = np.hstack([costs_h, costs_v])
                costs = np.float32(costs)

                gtcosts_h = (target_np[:,:,:,:-1] + target_np[:,:,:,1:]).reshape(B,-1)
                gtcosts_v = (target_np[:,:,:-1,:] + target_np[:,:,1:,:]).reshape(B,-1)
                gtcosts = np.hstack([gtcosts_h, gtcosts_v])
                gtcosts = np.float32(gtcosts)

                costs_n = costs.copy()
                costs_p = costs.copy()

                costs_n[gtcosts > 20] = 20
                costs_p[gtcosts < 10] = 0
                gtcosts[gtcosts > 20] = 20

                for i in range(len(pred_np)):
                    sg_gt = measure.label(bind((target_np[i,0] == 0), iterations=5)==0)
                    sg_gt[sg_gt==0] = sg_gt.max()+1 

                    edge_weights_n = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
                                           nodes_indexes[1], costs_n[i], 0)

                    edge_weights_p = m.malis_loss_weights(sg_gt.astype(np.uint64).flatten(), nodes_indexes[0], \
                                           nodes_indexes[1], costs_p[i], 1)


                    num_pairs_n = np.sum(edge_weights_n)
                    if num_pairs_n > 0:
                        edge_weights_n = edge_weights_n/num_pairs_n

                    num_pairs_p = np.sum(edge_weights_p)
                    if num_pairs_p > 0:
                        edge_weights_p = edge_weights_p/num_pairs_p

                    edge_weights_n[gtcosts[i] >= 10] = 0
                    edge_weights_p[gtcosts[i] < 18] = 0

                    malis_w = edge_weights_n.copy()

                    malis_w_h, malis_w_v = np.split(malis_w, 2)
                    malis_w_h, malis_w_v = malis_w_h.reshape(window,window-1), malis_w_v.reshape(window-1,window)

                    nodes_weights = np.zeros((window,window), np.float32)
                    nodes_weights[:,:-1] += malis_w_h
                    nodes_weights[:,1:] += malis_w_h
                    nodes_weights[:-1,:] += malis_w_v
                    nodes_weights[1:,:] += malis_w_v

                    weights_n[i, 0, k*window:(k+1)*window, j*window:(j+1)*window] = nodes_weights

                    malis_w = edge_weights_p.copy()

                    malis_w_h, malis_w_v = np.split(malis_w, 2)
                    malis_w_h, malis_w_v = malis_w_h.reshape(window,window-1), malis_w_v.reshape(window-1,window)

                    nodes_weights = np.zeros((window,window), np.float32)
                    nodes_weights[:,:-1] += malis_w_h
                    nodes_weights[:,1:] += malis_w_h
                    nodes_weights[:-1,:] += malis_w_v
                    nodes_weights[1:,:] += malis_w_v

                    weights_p[i, 0, k*window:(k+1)*window, j*window:(j+1)*window] = nodes_weights

        loss_n = (pred).pow(2)
        loss_p = (20 - pred).pow(2)
        loss = malis_lr * loss_n * torch.Tensor(weights_n).cuda() + malis_lr_pos * loss_p * torch.Tensor(weights_p).cuda()

        return loss.sum()

