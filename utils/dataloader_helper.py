import numpy as np
import torchvision.transforms.functional as TF
from shapely.geometry import box, LineString, Point
import torchvision.transforms
import cv2
from skimage.morphology import skeletonize
import torch
import networkx as nx
import matplotlib.pyplot as plt
from pprint import pprint
from utils.dataloader_helper import *
import itertools
import shapely.geometry
import scipy
import pickle
import os


nx.MultiGraph.node = property(lambda self: dict(self.nodes(data=True)))


# =============================================================================
# Helper functions to load external modules
# =============================================================================
def load_graph_txt(filename):
    G = nx.Graph()
    nodes = []
    edges = []
    i = 0
    switch = True
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if len(line)==0 and switch:
                switch = False
                continue
            if switch:
                x,y = line.split(' ')
                G.add_node(i, pos=(float(x),float(y)))
                i+=1
            else:
                idx_node1, idx_node2 = line.split(' ')
                G.add_edge(int(idx_node1),int(idx_node2))
    return G


def find_duplicate_positions(G):
    pos_dict = {}
    duplicates = []

    for node, data in G.nodes(data=True):
        pos = data.get("pos")
        if pos is None:
            continue  # Skip nodes without a 'pos' attribute
        
        pos_tuple = tuple(pos)  # Ensure position is a tuple
        
        if pos_tuple in pos_dict:
            duplicates.append((pos_dict[pos_tuple], node))
        else:
            pos_dict[pos_tuple] = node

    if duplicates:
        print("Duplicate nodes found:")
        for node1, node2 in duplicates:
            print(f"Node {node1} and Node {node2} have the same position {tuple(G.nodes[node1]['pos'])}")
    else:
        print("No duplicate nodes found.")

# Example usage:
# G = nx.Graph()
# G.add_nodes_from([(1, {'pos': (0, 0)}), (2, {'pos': (1, 1)}), (3, {'pos': (0, 0)})])
# find_duplicate_positions(G)



def crop_graph(graph, xmin, ymin, xmax, ymax, precision=8):
    # Create the bounding box.
    bounding_box = box(xmin, ymin, xmax, ymax)
    
    # Prepare the cropped graph and caches.
    cropped_graph = nx.Graph()
    node_positions = {}      # Cache original positions.
    inside_nodes = {}        # Map node -> adjusted position if inside.
    coord_to_node = {}       # Map rounded (adjusted) coordinates to node IDs.
    
    # Preprocess nodes: cache positions and add nodes fully inside the box.
    for n, data in graph.nodes(data=True):
        pos = data['pos']
        node_positions[n] = pos
        x, y = pos
        if xmin <= x <= xmax and ymin <= y <= ymax:
            new_pos = (x - xmin, y - ymin)
            inside_nodes[n] = new_pos
            cropped_graph.add_node(n, pos=new_pos)
            # Also add to coord cache to avoid duplicates.
            key = (round(new_pos[0], precision), round(new_pos[1], precision))
            coord_to_node[key] = n

    # Start new node numbering after existing nodes.
    max_node_index = max(graph.nodes()) if graph.nodes else 0

    # Process each edge.
    for u, v, data in graph.edges(data=True):
        u_pos = node_positions[u]
        v_pos = node_positions[v]
        line = LineString([u_pos, v_pos])
        
        # If both endpoints are inside, add the edge directly (avoiding self-loops).
        if u in inside_nodes and v in inside_nodes:
            if u != v:
                cropped_graph.add_edge(u, v, **data)
            continue
        
        # Otherwise, check if the edge crosses the bounding box.
        if not bounding_box.intersects(line):
            continue

        intersection = bounding_box.intersection(line)
        if intersection.is_empty:
            continue

        # Gather intersection points.
        if intersection.geom_type == 'Point':
            pts = [(intersection.x, intersection.y)]
        elif intersection.geom_type == 'MultiPoint':
            pts = [(pt.x, pt.y) for pt in intersection.geoms]
        elif intersection.geom_type == 'LineString':
            pts = list(intersection.coords)
        else:
            # Ignore unexpected geometry types.
            continue

        # Sort the points in the order they appear along the edge.
        pts.sort(key=lambda pt: line.project(Point(pt)))
        
        new_nodes = []
        # Process each intersection point.
        for pt in pts:
            # Adjust the coordinate relative to the bounding box.
            new_pos = (pt[0] - xmin, pt[1] - ymin)
            key = (round(new_pos[0], precision), round(new_pos[1], precision))
            # Reuse an existing node if available.
            if key in coord_to_node:
                node_id = coord_to_node[key]
            else:
                max_node_index += 1
                node_id = max_node_index
                cropped_graph.add_node(node_id, pos=new_pos)
                coord_to_node[key] = node_id
            new_nodes.append(node_id)
        
        # Build the sequence of endpoints for this edge.
        endpoints = []
        if u in inside_nodes:
            endpoints.append(u)
        endpoints.extend(new_nodes)
        if v in inside_nodes:
            endpoints.append(v)

        # Connect consecutive endpoints, ensuring no self-loops.
        for i in range(len(endpoints) - 1):
            if endpoints[i] != endpoints[i+1]:
                cropped_graph.add_edge(endpoints[i], endpoints[i+1], **data)
    
    return cropped_graph




def loss_crop_graph(graph, xmin, ymin, xmax, ymax, to_int=False):
    """
    Crops a NetworkX graph based on node positions, adds nodes at intersection points,
    and ensures edges do not connect across cropped regions incorrectly.
    
    Additionally, updates the node IDs to be consecutive integers starting from 0,
    and stores the new ID in a node attribute 'id'.
    
    Parameters:
    graph (networkx.Graph): Input graph with node positions in the 'pos' attribute.
    xmin, ymin, xmax, ymax (float): Bounding box coordinates for cropping.
    to_int (bool, optional): If True, converts node positions to integer coordinates. Default is False.
    
    Returns:
    networkx.Graph: Cropped graph with properly connected edges and updated node IDs.
    """
    # Create a new graph for the cropped result
    cropped_graph = nx.Graph()
    
    # Define the bounding box using shapely
    bounding_box = box(xmin, ymin, xmax, ymax)

    # Store original node positions
    node_positions = {n: data['pos'] for n, data in graph.nodes(data=True)}

    # Keep track of intersection nodes (start with the maximum node id from the original graph)
    max_node_index = max(graph.nodes()) if graph.nodes else 0

    # Filter nodes inside bounding box and adjust their positions (relative to bounding box)
    for node, (x, y) in node_positions.items():
        if xmin <= x <= xmax and ymin <= y <= ymax:
            pos = (x - xmin, y - ymin)
            if to_int:
                pos = (int(pos[0]), int(pos[1]))
            cropped_graph.add_node(node, pos=pos)

    # Process edges, checking for intersections with the bounding box
    for u, v, data in graph.edges(data=True):
        u_pos = node_positions[u]
        v_pos = node_positions[v]
        line = LineString([u_pos, v_pos])

        if u in cropped_graph.nodes and v in cropped_graph.nodes:
            # Both endpoints are inside the bounding box, so keep the edge (with adjusted positions)
            cropped_graph.add_edge(u, v, **data)
        elif bounding_box.intersects(line):
            intersection = bounding_box.intersection(line)

            if intersection.is_empty:
                continue

            intersect_points = []
            if intersection.geom_type == 'Point':
                intersect_points.append((intersection.x, intersection.y))
            elif intersection.geom_type == 'MultiPoint':
                intersect_points = [(p.x, p.y) for p in intersection.geoms]
            elif intersection.geom_type == 'LineString':
                intersect_points = [(pt[0], pt[1]) for pt in intersection.coords]
            else:
                continue  # Ignore other geometries

            # Sort intersection points along the edge
            intersect_points.sort(key=lambda pt: line.project(Point(pt)))

            # Create new nodes at each intersection point
            new_nodes = []
            for ix, iy in intersect_points:
                max_node_index += 1
                new_node = max_node_index
                new_pos = (ix - xmin, iy - ymin)
                if to_int:
                    new_pos = (int(new_pos[0]), int(new_pos[1]))
                cropped_graph.add_node(new_node, pos=new_pos)
                new_nodes.append(new_node)

            # Connect the nodes appropriately:
            # Include original endpoints if they are inside the box.
            all_nodes = ([u] if u in cropped_graph.nodes else []) + new_nodes + ([v] if v in cropped_graph.nodes else [])
            for i in range(len(all_nodes) - 1):
                cropped_graph.add_edge(all_nodes[i], all_nodes[i + 1], **data)

    # --- Update node IDs to be consecutive integers starting at 0 ---
    # Create a mapping from old node IDs to new node IDs.
    mapping = {old_id: new_id for new_id, old_id in enumerate(cropped_graph.nodes())}
    cropped_graph = nx.relabel_nodes(cropped_graph, mapping, copy=False)

    # Optionally, update the node attribute 'id' with the new ID
    for node in cropped_graph.nodes():
        cropped_graph.nodes[node]['id'] = node

    return cropped_graph


def rotate_image(image, angle):
    """
    Rotates an image tensor by a given angle while maintaining dimensions.

    Parameters:
        image (torch.Tensor): Input image tensor with shape (C, H, W).
        angle (float): Rotation angle in degrees (counterclockwise).

    Returns:
        torch.Tensor: Rotated image tensor with the same shape as input.
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError("Input image must be a torch.Tensor")

    # Ensure image has 3D shape (C, H, W)
    if image.dim() != 3:
        raise ValueError(f"Input image must have shape (C, H, W) {image.shape}")
    
    # Rotate the image using torchvision
    rotated_image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
    
    return rotated_image

def rotate_label(label, angle):
    """
    Rotates a binary label image while preserving its binary nature.

    Parameters:
        label (torch.Tensor): Label image with shape (H, W).
        angle (float): Rotation angle in degrees (counterclockwise).

    Returns:
        torch.Tensor: Rotated label with shape (H, W).
    """
    if not isinstance(label, torch.Tensor):
        raise TypeError("Input label must be a torch.Tensor")

    # Ensure label has 3D shape (1, H, W)
    if label.dim() != 3:
        raise ValueError("Input label must have shape (H, W)")

    # Rotate using nearest-neighbor interpolation to maintain binary values
    rotated_label = TF.rotate(label, angle, interpolation=TF.InterpolationMode.NEAREST)

    # Convert back to binary (thresholding at 0.5)
    rotated_label = (rotated_label > 0.5).to(torch.uint8)

    return rotated_label.squeeze(0)  # Convert back to (H, W)

def rotate_graph(graph, angle_degrees, center):
    """Rotates a graph around a specified center."""
    angle_rad = np.radians(-angle_degrees)
    cos_theta, sin_theta = np.cos(angle_rad), np.sin(angle_rad)
    rotation_matrix = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
    
    rotated_graph = nx.Graph()
    
    for node, (x, y) in graph.nodes(data="pos"):
        original_pos = np.array([x, y])
        translated_pos = original_pos - center  # Move to origin
        rotated_relative_pos = rotation_matrix @ translated_pos  # Rotate
        final_pos = rotated_relative_pos + center  # Move back
        rotated_graph.add_node(node, pos=tuple(final_pos))

    rotated_graph.add_edges_from(graph.edges())

    return rotated_graph

def rotate_skeleton_torch(skeleton, angle):
    """
    Rotates a binary skeleton image using PyTorch while preserving connectivity.

    Parameters:
        skeleton (np.ndarray): Binary skeleton image (NumPy array).
        angle (float): Rotation angle in degrees (counterclockwise).

    Returns:
        np.ndarray: Rotated skeleton image with connectivity preserved.
    """
    # Convert NumPy array to PyTorch tensor
    # skeleton_tensor = torch.tensor(skeleton, dtype=torch.float32).clone().detach()  # Shape (1, 1, H, W)
    skeleton_tensor = skeleton.clone().detach()
    # Rotate using torchvision with nearest-neighbor interpolation
    rotated_tensor = TF.rotate(skeleton_tensor, angle, interpolation=torchvision.transforms.InterpolationMode.NEAREST)

    # Convert back to NumPy binary array
    rotated_skeleton = (rotated_tensor.numpy() > 0.5).astype(np.uint8)

    # Apply morphological dilation to restore connectivity
    kernel = np.ones((4, 4), np.uint8)  # Adjust kernel size if needed
    rotated_skeleton = cv2.dilate(rotated_skeleton, kernel, iterations=1)

    return skeletonize(rotated_skeleton)

def flip_graph(graph, direction="horizontal", image_size=None):
    """
    Flips a NetworkX graph either horizontally or vertically.
    
    If image_size is provided as a tuple (H, W), the graph nodes are flipped
    relative to the full image dimensions. Otherwise, the graph's bounding box is used.
    
    Parameters:
        graph (networkx.Graph): Input graph with node positions under 'pos'.
        direction (str): "horizontal" or "vertical".
        image_size (tuple, optional): (H, W) of the full image.
        
    Returns:
        networkx.Graph: Flipped graph with updated node positions.
    """
    if image_size is not None:
        H, W = image_size
        flipped_pos = {}
        for node, data in graph.nodes(data=True):
            x, y = data["pos"]
            if direction == "horizontal":
                # Flip relative to the full width of the padded image.
                flipped_pos[node] = (W - x, y)
            elif direction == "vertical":
                flipped_pos[node] = (x, H - y)
            else:
                raise ValueError("Invalid flip direction. Use 'horizontal' or 'vertical'.")
        flipped_graph = graph.copy()
        nx.set_node_attributes(flipped_graph, flipped_pos, "pos")
        return flipped_graph
    else:
        # Fallback: flip relative to the graph's bounding box.
        pos = nx.get_node_attributes(graph, "pos")
        x_vals, y_vals = zip(*pos.values())
        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)
        flipped_pos = {}
        for node, (x, y) in pos.items():
            if direction == "horizontal":
                flipped_pos[node] = (x_max - (x - x_min), y)
            elif direction == "vertical":
                flipped_pos[node] = (x, y_max - (y - y_min))
        flipped_graph = graph.copy()
        nx.set_node_attributes(flipped_graph, flipped_pos, "pos")
        return flipped_graph


def flip_image(image, direction="horizontal"):
    """
    Flips a PyTorch image tensor either horizontally or vertically.

    Parameters:
        image (torch.Tensor): Image tensor with shape (C, H, W).
        direction (str): "horizontal" (default) or "vertical" flip.

    Returns:
        torch.Tensor: Flipped image tensor.
    """
    if not isinstance(image, torch.Tensor):
        raise TypeError("Input image must be a torch.Tensor")

    if image.dim() != 3:
        raise ValueError("Input image must have shape (C, H, W)")

    if direction == "horizontal":
        return torch.flip(image, dims=[2])  # Flip along width axis
    elif direction == "vertical":
        return torch.flip(image, dims=[1])  # Flip along height axis
    else:
        raise ValueError("Invalid flip direction. Use 'horizontal' or 'vertical'.")

# def flip_skeleton(skeleton, direction="horizontal"):
#     if direction == "horizontal":
#         flipped = np.fliplr(skeleton)
#     elif direction == "vertical":
#         flipped = np.flipud(skeleton)
#     else:
#         raise ValueError("Invalid flip direction. Use 'horizontal' or 'vertical'.")
#     # Ensure the returned array is contiguous (with positive strides)
#     return np.ascontiguousarray(flipped)

def flip_skeleton(skeleton, direction="horizontal"):
    if direction == "horizontal":
        flipped = np.fliplr(skeleton)
    elif direction == "vertical":
        flipped = np.flipud(skeleton)
    else:
        raise ValueError("Invalid flip direction. Use 'horizontal' or 'vertical'.")
    
    # Ensure conversion to tensor
    flipped = np.ascontiguousarray(flipped.copy())
    return torch.tensor(np.ascontiguousarray(flipped), dtype=torch.float32)

def plot_graph(graph, title="Graph Visualization"):
    """
    Plots a NetworkX graph with node positions and prints the min/max x and y values.

    Parameters:
        graph (networkx.Graph): The input graph with node positions stored in 'pos' attribute.
        title (str): Title of the plot.
    """
    # Get node positions
    pos = nx.get_node_attributes(graph, "pos")
    # Extract x and y values
    x_values = [p[0] for p in pos.values()]
    y_values = [p[1] for p in pos.values()]

    # Compute min and max
    pos_stats = {
        "min_x": min(x_values) if x_values else None,
        "max_x": max(x_values) if x_values else None,
        "min_y": min(y_values) if y_values else None,
        "max_y": max(y_values) if y_values else None,
    }

    # Pretty print stats
    print("Graph position statistics:")
    pprint(pos_stats)

    # Create plot
    plt.figure(figsize=(6, 6))
    nx.draw(graph, pos, with_labels=False, node_size=20, edge_color="gray", alpha=0.7)

    # Set title and display
    plt.title(title)
    plt.axis("off")
    plt.show()

def plot_image(image, title="Image"):
    """Displays an image. If the image has 3 channels, it is assumed to be RGB."""
    plt.figure(figsize=(5, 5))
    
    # Convert torch tensor to numpy if necessary
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    
    # If the image is in channels-first format and has 3 channels, transpose it.
    if image.ndim == 3:
        if image.shape[0] == 1:
            # Single-channel (grayscale)
            image = image.squeeze(0)
            plt.imshow(image, cmap="gray")
        elif image.shape[0] == 3:
            # 3-channel image (assumed RGB)
            image = np.transpose(image, (1, 2, 0))
            plt.imshow(image)
        else:
            # Other cases: try squeezing and showing as grayscale
            plt.imshow(image.squeeze(), cmap="gray")
    else:
        # For images already in (H, W) format
        plt.imshow(image, cmap="gray")
    
    plt.title(title)
    plt.axis("off")
    plt.show()


def plot_image_graph(image, graph, title="Image & Graph Overlay"):
    """
    Plots an image with a NetworkX graph overlay.
    
    If the image is in channels-first format (C, H, W):
      - A single channel (C == 1) is displayed as a grayscale image.
      - Three channels (C == 3) are transposed to (H, W, 3) and displayed as RGB.
    If the image is already in (H, W) or (H, W, C) format, it is displayed directly.
    
    Parameters:
        image (torch.Tensor or np.ndarray): The image in shape (C, H, W), (H, W), or (H, W, C).
        graph (networkx.Graph): The graph with node positions.
        title (str): Title of the plot.
    """
    # Convert torch tensor to numpy if necessary.
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()

    # Handle different image shapes.
    if image.ndim == 3:
        # Check if channels-first.
        if image.shape[0] in [1, 3]:
            if image.shape[0] == 1:
                # Single-channel: squeeze to (H, W)
                image = image.squeeze(0)
            else:
                # Three-channel (RGB): transpose to (H, W, C)
                image = np.transpose(image, (1, 2, 0))
    elif image.ndim == 2:
        # Already in (H, W) format.
        pass
    else:
        raise ValueError(f"Unexpected image shape: {image.shape}")

    # Get node positions from the graph.
    pos = nx.get_node_attributes(graph, "pos")

    # Create plot.
    plt.figure(figsize=(6, 6))
    
    # Plot the image background.
    if image.ndim == 2:
        # Grayscale image.
        plt.imshow(image, cmap="gray", alpha=0.5)
    elif image.ndim == 3 and image.shape[2] == 3:
        # RGB image.
        plt.imshow(image, alpha=0.5)
    else:
        plt.imshow(image, alpha=0.5)
    
    # Overlay the graph.
    nx.draw(graph, pos, with_labels=False, node_size=20, edge_color="red", alpha=0.7)

    plt.title(title)
    plt.axis("off")
    plt.show()

def get_graph_bounds(graph):
    pos = nx.get_node_attributes(graph, "pos")
    x_vals = [p[0] for p in pos.values()]
    y_vals = [p[1] for p in pos.values()]
    return {
        "min_x": min(x_vals),
        "max_x": max(x_vals),
        "min_y": min(y_vals),
        "max_y": max(y_vals)
    }

def graph_to_txt(G):
    nodes = list(G.nodes())
    file = ''
    for n in nodes:
        file+="{:.6f} {:.6f}\r\n".format(G.nodes[n]['pos'][0], G.nodes[n]['pos'][1])
    file+="\r\n"
    for s,t in G.edges():
        file+="{} {}\r\n".format(nodes.index(s), nodes.index(t))
    return file

def get_sliding_crops(input_tensor, crop_size, stride):
    """
    Extract sliding window crops from an input tensor/array.

    Parameters
    ----------
    input_tensor : torch.Tensor or np.ndarray
        The input image or label. It should have spatial dimensions as the last two axes.
    crop_size : tuple or list of two ints
        The height and width of the crop (e.g., [512, 512]).
    stride : tuple or list of two ints
        The vertical and horizontal stride for sliding the window (e.g., [100, 100]).

    Returns
    -------
    List
        A list containing all the crops extracted from the input.
    """
    crop_H, crop_W = crop_size
    stride_H, stride_W = stride

    # Get spatial dimensions (assumed to be the last two dims)
    H, W = input_tensor.shape[-2:]

    crops = []
    for i in range(0, H - crop_H + 1, stride_H):
        for j in range(0, W - crop_W + 1, stride_W):
            crop = input_tensor[..., i:i + crop_H, j:j + crop_W]
            crops.append(crop)
    return crops


def combine_sliding_preds(preds, image_shape, crop_size, stride):
    """
    Combine sliding window predictions into a full image output without averaging overlapping regions.
    Each crop prediction is directly placed into the output tensor at its corresponding spatial location.
    If regions overlap, later predictions will overwrite earlier ones.

    Parameters
    ----------
    preds : list of torch.Tensor
        List of prediction tensors, each with shape:
            prefix_dims + tuple(crop_size)
        The last len(crop_size) dimensions are spatial (e.g., height, width for 2D images).
    image_shape : tuple of ints
        The spatial shape of the original image (e.g., (H, W) for 2D images).
    crop_size : tuple or list of ints
        The spatial size of each crop (e.g., (256, 256)).
    stride : tuple or list of ints
        The stride used for the sliding window (e.g., (100, 100)).
    
    Returns
    -------
    torch.Tensor
        The combined prediction tensor with shape: prefix_dims + image_shape.
        Overlapping regions are overwritten by the later crop.
    """
    spatial_ndims = len(crop_size)
    # Determine the prefix (non-spatial) dimensions from the first prediction.
    prefix_shape = preds[0].shape[:-spatial_ndims]
    output_shape = prefix_shape + tuple(image_shape)
    device = preds[0].device

    # Create an output tensor. You may choose zeros, or any other default value.
    output = torch.zeros(output_shape, dtype=preds[0].dtype, device=device)

    # For each spatial dimension, determine the starting indices for the sliding window.
    index_ranges = [
        range(0, image_shape[d] - crop_size[d] + 1, stride[d])
        for d in range(spatial_ndims)
    ]
    
    idx = 0
    # Iterate over all combinations of starting indices.
    for starts in itertools.product(*index_ranges):
        # Build slices for each spatial dimension.
        spatial_slices = tuple(slice(s, s + cs) for s, cs in zip(starts, crop_size))
        # Build the full slicing tuple (all prefix dims and the spatial slices).
        full_slices = (slice(None),) * len(prefix_shape) + spatial_slices
        # Directly place the current prediction crop into the output.
        output[full_slices] = preds[idx]
        idx += 1

    return output




# def make_graph(G, is_gt=False):
#     nodes = []
#     edges = []
#     for n in G.nodes():
#         nodes.append([G.nodes[n]["pos"][0], G.nodes[n]["pos"][1]] if is_gt else [G.nodes[n]["pos"][0]+0.01, G.nodes[n]["pos"][1]+0.01])

#     for e in G.edges():
#         edges.append(list(e))

#     G_m = nx.MultiGraph()

#     for i,n in enumerate(nodes):
#         G_m.add_node(i if is_gt else -i,
#                    x=n[0],
#                    y=n[1],
#                    lat=-1,
#                    lon=-1)

#     for s,t in edges:
#         line_geom = LineString([nodes[s],nodes[t]])
#         G_m.add_edge(s if is_gt else -s, t if is_gt else -t,
#                    geometry=line_geom,
#                    length=get_length(line_geom))

#     return G_m

# import networkx as nx
# from shapely.geometry import LineString

# def convert_graph_for_apls(G):
#     """
#     Convert a NetworkX graph (e.g., created by graph_from_skeleton)
#     into a MultiGraph with the node and edge attributes required by APLS.
    
#     For each node:
#       - Nodes with a key of None are removed.
#       - If 'x' and 'y' are missing, first check for a 'pos' attribute.
#       - Next, if the node key is a tuple/list with at least two elements,
#         use the first two elements as coordinates.
#       - Otherwise, use a computed layout (spring_layout) to assign coordinates.
    
#     For each edge:
#       - If the edge does not have a 'geometry' attribute or it is empty,
#         create a LineString using the node coordinates.
    
#     Returns:
#       A networkx.MultiGraph with the required attributes.
#     """
#     # Make a copy of the graph and remove any node with key None.
#     H = G.copy()
#     if None in H:
#         H.remove_node(None)
    
#     # Identify nodes missing coordinate info.
#     missing = [node for node, data in H.nodes(data=True) if 'x' not in data or 'y' not in data]
#     layout = nx.spring_layout(H) if missing else {}
    
#     MG = nx.MultiGraph()
    
#     # Process nodes: preserve keys and update attributes.
#     for node, data in H.nodes(data=True):
#         new_data = data.copy()
#         if 'x' not in new_data or 'y' not in new_data:
#             if 'pos' in new_data:
#                 new_data['x'] = new_data['pos'][0]
#                 new_data['y'] = new_data['pos'][1]
#             elif isinstance(node, (tuple, list)) and len(node) >= 2:
#                 new_data['x'] = node[0]
#                 new_data['y'] = node[1]
#             else:
#                 # Use the computed layout for missing coordinates.
#                 new_data['x'] = layout[node][0]
#                 new_data['y'] = layout[node][1]
#         MG.add_node(node, **new_data)
    
#     # Process edges: add only if both endpoints exist.
#     for u, v, data in H.edges(data=True):
#         # Skip edge if either endpoint was removed.
#         if u not in MG or v not in MG:
#             continue
#         new_data = data.copy()
#         if ('geometry' not in new_data or 
#             (hasattr(new_data['geometry'], 'is_empty') and new_data['geometry'].is_empty)):
#             ux = MG.nodes[u]['x']
#             uy = MG.nodes[u]['y']
#             vx = MG.nodes[v]['x']
#             vy = MG.nodes[v]['y']
#             new_data['geometry'] = LineString([(ux, uy), (vx, vy)])
#         MG.add_edge(u, v, **new_data)
    
#     return MG


############################################################
#
# make sure that you need to set node property to MultiGraph in order to version dependency
# nx.MultiGraph.node = property(lambda self: dict(self.nodes(data=True)))
#
############################################################
def get_length(line):
    return scipy.spatial.distance.euclidean(line.coords[0], line.coords[1])

def convert_graph_for_apls(G, is_gt=False, default_speed=1.0):
    node_map = {}
    coords = []
    for i, n in enumerate(G.nodes()):
        new_id = i if is_gt else -i
        node_map[n] = new_id
        pos = G.nodes[n]["pos"]
        coord = [pos[0], pos[1]] if is_gt else [pos[0] + 0.01, pos[1] + 0.01]
        coords.append(coord)
    
    new_edges = []
    for s, t, data in G.edges(data=True):
        if s in node_map and t in node_map:
            new_edges.append((node_map[s], node_map[t], data))
    
    G_m = nx.MultiGraph()
    for orig_idx, coord in enumerate(coords):
        new_id = orig_idx if is_gt else -orig_idx
        # 'lat' and 'lon' are placeholders (-1).
        G_m.add_node(new_id, x=coord[0], y=coord[1], lat=-1, lon=-1)
    
    for s, t, data in new_edges:
        line_geom = LineString([coords[abs(s)], coords[abs(t)]])
        edge_length = get_length(line_geom)
        speed = data.get("inferred_speed_mps", default_speed)
        G_m.add_edge(s, t, geometry=line_geom, length=edge_length, inferred_speed_mps=speed)
    
    return G_m




def load_gt_paths(base_dir, dataset_name):
    """
    Load precomputed ground truth paths from a pickle file.
    """
    path = os.path.join(base_dir, dataset_name, f"{dataset_name}_gt_paths.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    else:
        print(f"Ground truth paths not found at {path}. Re-run save_gt_paths().")
        return None

def update_graph_positions_for_padding(graph, pad_left, pad_top):
    """
    Updates the node positions in the graph to account for image padding.

    Args:
        graph (networkx.Graph): Graph where each node has a 'pos' attribute as a tuple (x, y).
        pad_left (int): The amount of padding added to the left side of the image.
        pad_top (int): The amount of padding added to the top of the image.

    Returns:
        networkx.Graph: The graph with updated node positions.
    """
    for node in graph.nodes:
        if 'pos' in graph.nodes[node]:
            x, y = graph.nodes[node]['pos']
            graph.nodes[node]['pos'] = (x + pad_left, y + pad_top)
    return graph

def txt_to_graph(filecontent):
    G = nx.Graph()
    lines = filecontent.strip().splitlines()
    switch = True  
    node_index = 0
    
    for line in lines:
        line = line.strip()
        if len(line) == 0 and switch:
            switch = False
            continue
        
        if switch:
            try:
                x, y = line.split()
                G.add_node(node_index, pos=(float(x), float(y)))
                node_index += 1
            except ValueError:
                raise ValueError(f"Error parsing node line: {line}")
        else:
            try:
                idx_node1, idx_node2 = line.split()
                G.add_edge(int(idx_node1), int(idx_node2))
            except ValueError:
                raise ValueError(f"Error parsing edge line: {line}")
    
    return G