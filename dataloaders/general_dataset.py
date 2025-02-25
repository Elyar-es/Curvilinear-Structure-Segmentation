import os
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import KFold
import torchvision.transforms.functional as TF
import random
from skimage.morphology import skeletonize
import torch
from utils.dataloader_helper import *
import math

# =============================================================================
# Data Factory
# =============================================================================
from sklearn.model_selection import KFold

class GeneralDataset(Dataset):
    def __init__(self, root_dir, dataset_name, fold=0, num_folds=3, 
                 fixed_test_size=51, fold_random_state=42, split="train", 
                 dist_thresh=20, crop_size=[512, 512], margin_size=[256, 256], 
                 angle_range=(-180,180), prob_augment=12, save_inds_path=None, multiplier_size=8):
        """
        Args:
            root_dir (str): Path to dataset.
            dataset_name (str): Name of dataset.
            fold (int): Fold index (for cross-validation).
            num_folds (int): Total folds.
            fixed_test_size (int): Fixed number of images for test set.
            split (str): 'train', 'val', or 'test'.
            margin_size (list): margin_size for sliding window.
        """

        self.root_dir = root_dir
        self.dataset_name = dataset_name
        self.fold = fold
        self.num_folds = num_folds
        self.split = split
        self.dist_thresh = dist_thresh
        self.prob_augment = prob_augment
        self.fold_random_state = fold_random_state
        self.crop_size = crop_size
        self.margin_size = margin_size
        self.angle_range = angle_range
        self.multiplier_size = multiplier_size

        # Define dataset directories
        dataset_dir = os.path.join(self.root_dir, self.dataset_name)
        self.image_dir = os.path.join(dataset_dir, "images")
        self.label_dir = os.path.join(dataset_dir, "labels")
        self.distance_dir = os.path.join(dataset_dir, "distances")
        self.graph_dir = os.path.join(dataset_dir, "graphs")
        self.skeleton_dir = os.path.join(dataset_dir, "skeletons")

        # Get all file IDs
        all_files = sorted([f.replace("_image.npy", "") for f in os.listdir(self.image_dir) if f.endswith("_image.npy")])
        
        random.seed(self.fold_random_state)
        random.shuffle(all_files)
        random.seed(None)

        # Select fixed test images
        self.test_ids = all_files[:fixed_test_size]
        remaining_ids = all_files[fixed_test_size:]

        # Create folds for training and validation
        kf = KFold(n_splits=self.num_folds, shuffle=True, random_state=self.fold_random_state)
        folds = list(kf.split(remaining_ids))
        train_idx, val_idx = folds[self.fold]

        os.makedirs(save_inds_path, exist_ok=True)
        with open(os.path.join(save_inds_path, f"split_{self.fold}_train.txt"), "w") as f:
            for idx_ in train_idx:
                f.write(f"{remaining_ids[idx_]}\n")
        with open(os.path.join(save_inds_path, f"split_{self.fold}_val.txt"), "w") as f:
            for idx_ in val_idx:
                f.write(f"{remaining_ids[idx_]}\n")
        with open(os.path.join(save_inds_path, f"split_{self.fold}_test.txt"), "w") as f:
            for idx_ in self.test_ids:
                f.write(f"{idx_}\n")

        if self.split == "train":
            self.indices = [remaining_ids[i] for i in train_idx]
        elif self.split == "val":
            self.indices = [remaining_ids[i] for i in val_idx]
        elif self.split == "test":
            self.indices = self.test_ids
        else:
            raise ValueError("Invalid split. Choose 'train', 'val', or 'test'.")

    def __len__(self):
        return len(self.indices)
        # return 1

    def _sliding_window(self, image, margin_size):
        """
        Splits an image into overlapping patches using a sliding window.
        """
        C, H, W = image.shape
        crops = []
        for y in range(0, H - self.crop_size[0] + 1, margin_size[0]):
            for x in range(0, W - self.crop_size[1] + 1, margin_size[1]):
                crops.append(image[:, y:y+self.crop_size[0], x:x+self.crop_size[1]])
        return crops

    def __getitem__(self, idx):
        """
        Returns multiple patches for one image if using sliding window.
        """
        fid = self.indices[idx]

        # Load image
        image_path = os.path.join(self.image_dir, f"{fid}_image.npy")
        image = np.load(image_path).astype(np.float32) / 255.0
        if len(image.shape) == 2:
            image = torch.tensor(image).unsqueeze(0)  # Convert to tensor (CxHxW)
        else:
            image = torch.tensor(image)

        # Load label
        label_path = os.path.join(self.label_dir, f"{fid}_label.npy")
        label = torch.tensor(np.load(label_path).astype(np.float32)).unsqueeze(0)

        # Load distance
        distance_path = os.path.join(self.distance_dir, f"{fid}_distance.npy")
        distance = torch.tensor(np.load(distance_path).astype(np.float32)).unsqueeze(0)
        distance = torch.clamp(distance, max=self.dist_thresh)

        # Load graph
        graph_path = os.path.join(self.graph_dir, f"{fid}_graph.txt")
        graph = load_graph_txt(graph_path)

        # Load skeleton
        skeleton_path = os.path.join(self.skeleton_dir, f"{fid}_skeleton.npy")
        skeleton = np.load(skeleton_path).astype(np.float32)
        skeleton = torch.tensor(skeleton).unsqueeze(0)  # Convert to tensor (CxHxW)

        # Apply sliding window for validation/test
        # if self.split in ["val", "test"]:
            # image_crops = self._sliding_window(image, self.margin_size)
            # label_crops = self._sliding_window(label, self.margin_size)
            # distance_crops = self._sliding_window(distance, self.margin_size)

            # return {
            #     "image_crops": image_crops,
            #     "label_crops": label_crops,
            #     "distance_crops": distance_crops,
            #     "original_size": image.shape
            # }
            

        if self.split == "train":
            image, label, distance, graph, skeleton = self._apply_augmentation(image, label, distance, graph, skeleton)
        # distance = torch.ones_like(distance) * 20.0
        # image = torch.ones_like(image) * 1
        return {"image": image, "label": label, "distance": distance, "graph": graph_to_txt(graph), 'skeleton':skeleton, 'file_id':fid}


    def _apply_augmentation(self, image, label, distance, graph, skeleton, randomly=False):
        """Applies augmentations. If image size is lower than 1.2*crop_size, pad and only flip;
        otherwise perform crop → rotate → crop → flip."""
        # Get image dimensions
        img_height, img_width = image.shape[1], image.shape[2]
        
        if img_height < 1.2 * self.crop_size[0] or img_width < 1.2 * self.crop_size[1]:
            new_h = math.ceil(img_height / self.multiplier_size) * self.multiplier_size
            new_w = math.ceil(img_width / self.multiplier_size) * self.multiplier_size
            pad_h = new_h - img_height
            pad_w = new_w - img_width

            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            padding = [pad_left, pad_top, pad_right, pad_bottom]  # (left, top, right, bottom)
            
            padded_image = TF.pad(image, padding, fill=0)
            padded_label = TF.pad(label, padding, fill=0)
            padded_distance = TF.pad(distance, padding, fill=self.dist_thresh)
            padded_skeleton = TF.pad(skeleton, padding, fill=0)

            # Use a copy of the graph to avoid modifying the original.
            padded_graph = update_graph_positions_for_padding(graph.copy(), pad_left, pad_top)

            flip_direction = random.choice(["horizontal", "vertical"])
            flipped_image = flip_image(padded_image, direction=flip_direction)
            flipped_label = flip_skeleton(padded_label[0], direction=flip_direction)
            flipped_distance = flip_skeleton(padded_distance[0], direction=flip_direction)
            flipped_skeleton = flip_skeleton(padded_skeleton[0], direction=flip_direction)
            # Now flip the graph relative to the full padded image dimensions:
            padded_size = (padded_image.shape[1], padded_image.shape[2])
            flipped_graph = flip_graph(padded_graph, direction=flip_direction, image_size=padded_size)

            return flipped_image, flipped_label, flipped_distance, flipped_graph, flipped_skeleton


        ######### Normal augmentation (crop → rotate → crop → flip) below #########
        angle = random.uniform(*self.angle_range)
        crop_diag = int(np.ceil(np.sqrt(self.crop_size[0]**2 + self.crop_size[1]**2)))
        
        # Determine valid starting coordinates for the first crop
        x_min = random.randint(0, max(0, img_width - crop_diag))
        y_min = random.randint(0, max(0, img_height - crop_diag))
        x_max = min(img_width, x_min + crop_diag)
        y_max = min(img_height, y_min + crop_diag)
        
        if randomly or random.random() < self.prob_augment:
            cropped_image = image[:, y_min:y_max, x_min:x_max]
            cropped_label = label[:, y_min:y_max, x_min:x_max]
            cropped_distance = distance[:, y_min:y_max, x_min:x_max]
            cropped_skeleton = skeleton[:, y_min:y_max, x_min:x_max]
            cropped_graph = crop_graph(graph, x_min, y_min, x_max, y_max)
            
            rotated_cropped_image = rotate_image(cropped_image, angle)
            rotated_cropped_label = rotate_label(cropped_label, angle)
            rotated_cropped_distance = rotate_image(cropped_distance, angle).squeeze(0)
            rotated_cropped_skeleton = torch.tensor(skeletonize(rotated_cropped_label.cpu().numpy()), dtype=torch.uint8)
            center = (cropped_image.shape[2] / 2, cropped_image.shape[1] / 2)
            rotated_cropped_graph = rotate_graph(cropped_graph, angle, center)

            # Define the second crop within the rotated image
            H, W = rotated_cropped_image.shape[1], rotated_cropped_image.shape[2]
            center_x, center_y = W // 2, H // 2
            x_min2 = center_x - self.crop_size[0] // 2
            y_min2 = center_y - self.crop_size[1] // 2
            x_max2 = x_min2 + self.crop_size[0]
            y_max2 = y_min2 + self.crop_size[1]
            
            cropped_rotated_image = rotated_cropped_image[:, y_min2:y_max2, x_min2:x_max2]
            cropped_rotated_label = rotated_cropped_label[y_min2:y_max2, x_min2:x_max2]
            cropped_rotated_distance = rotated_cropped_distance[y_min2:y_max2, x_min2:x_max2]
            cropped_rotated_skeleton = rotated_cropped_skeleton[y_min2:y_max2, x_min2:x_max2]
            cropped_rotated_graph = crop_graph(rotated_cropped_graph, x_min2, y_min2, x_max2, y_max2)

            flip_direction = random.choice(["horizontal", "vertical"])
            flipped_image = flip_image(cropped_rotated_image, direction=flip_direction)
            flipped_label = flip_skeleton(cropped_rotated_label, direction=flip_direction)
            flipped_distance = flip_skeleton(cropped_rotated_distance, direction=flip_direction)
            flipped_skeleton = flip_skeleton(cropped_rotated_skeleton, direction=flip_direction)
            try:
                flipped_graph = flip_graph(cropped_rotated_graph, direction=flip_direction)
            except Exception:
                # Fallback to center crop if graph flip fails.
                center_x, center_y = img_width // 2, img_height // 2
                x_min2 = center_x - self.crop_size[0] // 2
                y_min2 = center_y - self.crop_size[1] // 2
                x_max2 = x_min2 + self.crop_size[0]
                y_max2 = y_min2 + self.crop_size[1]
                cropped_image = image[:, y_min2:y_max2, x_min2:x_max2]
                cropped_label = label[:, y_min2:y_max2, x_min2:x_max2].squeeze(0)
                cropped_distance = distance[:, y_min2:y_max2, x_min2:x_max2].squeeze(0)
                cropped_skeleton = skeleton[:, y_min2:y_max2, x_min2:x_max2].squeeze(0)
                cropped_graph = crop_graph(graph, x_min2, y_min2, x_max2, y_max2)
                return cropped_image, cropped_label, cropped_distance, cropped_graph, cropped_skeleton

            return flipped_image, flipped_label, flipped_distance, flipped_graph, flipped_skeleton

        else:
            # If augmentation is not applied, perform a center crop
            center_x, center_y = img_width // 2, img_height // 2
            x_min2 = center_x - self.crop_size[0] // 2
            y_min2 = center_y - self.crop_size[1] // 2
            x_max2 = x_min2 + self.crop_size[0]
            y_max2 = y_min2 + self.crop_size[1]
            cropped_image = image[:, y_min2:y_max2, x_min2:x_max2]
            cropped_label = label[:, y_min2:y_max2, x_min2:x_max2].squeeze(0)
            cropped_distance = distance[:, y_min2:y_max2, x_min2:x_max2].squeeze(0)
            cropped_skeleton = skeleton[:, y_min2:y_max2, x_min2:x_max2].squeeze(0)
            cropped_graph = crop_graph(graph, x_min2, y_min2, x_max2, y_max2)
            return cropped_image, cropped_label, cropped_distance, cropped_graph, cropped_skeleton
    
    
    
def test_dataset(dataset, num_samples=None):
    """
    Tests dataset by visualizing images, skeletons, and graphs before and after augmentation.
    """
    print(f"Testing dataset with {len(dataset)} samples...\n")

    for i in range(num_samples if num_samples else len(dataset)):
        sample = dataset[i]
        print(f"Image Shape: {sample['image'].shape}")  # Expect [1, 512, 512]
        print('-'*30)
        print(f"Sample {i + 1}/{num_samples}")
        print(f"Image Shape: {sample['image'].shape}")
        print(f"Label Shape: {sample['label'].shape}")
        print(f"Distance Shape: {sample['distance'].shape}")
        print(f"Graph Nodes: {len(txt_to_graph(sample['graph']).nodes())}")
        print(f"Graph Edges: {len(txt_to_graph(sample['graph']).edges())}")
        print(f"Skeleton Shape: {sample['skeleton'].shape}")

        # Visualize Image, Skeleton, and Graph
        # plot_image(sample["image"], title="Image")
        plot_image(sample["label"], title="Label (Ground Truth)")
        # plot_image(sample["distance"], title="Distance Map")
        # plot_image(sample["skeleton"], title="Skeleton")
        # plot_graph(txt_to_graph(sample['graph']), title="Graph Representation")

        # plot_image_graph(sample["image"], txt_to_graph(sample['graph']))

        print("-" * 50)


if __name__ == "__main__":
    root_dir = "/home/ri/Desktop/Projects/server_datasets/" 
    dataset_name = "DRIVE" 

    train_dataset = GeneralDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        fold=0,
        num_folds=3,
        split="val",
        prob_augment=1,  
        crop_size=[512, 512],
        angle_range=(-180, 180),
        fixed_test_size=0,
        margin_size=[100,100],
        save_inds_path='logs',
        multiplier_size=8
    )
    # test_dataset(train_dataset, num_samples=3)
    test_dataset(train_dataset)

    print('fofofofofofo')

    train_dataset = GeneralDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        fold=1,
        num_folds=3,
        split="val",
        prob_augment=1,  
        crop_size=[512, 512],
        angle_range=(-180, 180),
        fixed_test_size=0,
        margin_size=[100,100],
        save_inds_path='logs',
        multiplier_size=8
    )
    test_dataset(train_dataset)

    print('fofofofofofo')

    train_dataset = GeneralDataset(
        root_dir=root_dir,
        dataset_name=dataset_name,
        fold=2,
        num_folds=3,
        split="val",
        prob_augment=1,  
        crop_size=[512, 512],
        angle_range=(-180, 180),
        fixed_test_size=0,
        margin_size=[100,100],
        save_inds_path='logs',
        multiplier_size=8
    )
    test_dataset(train_dataset)
