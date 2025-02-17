from collections import namedtuple
import os
import numpy as np
import imageio
import time
import tifffile
from scipy.ndimage.morphology import distance_transform_edt as dist
from .. import utils

# ===================================================================================
base = "./massachusetts_data/"
path_images={"train":os.path.join(base, 'training/new_ims'),
             "test" :os.path.join(base, 'training/new_ims')}
path_labels={"train":os.path.join(base, 'training/new_lbls'),
             "test" :os.path.join(base, 'training/new_lbls')}
path_labels_dist={"train":os.path.join(base, 'training/new_distlbls'),
                  "test" :os.path.join(base, 'training/new_distlbls')}

# train_names = np.arange(1,739)
# test_names = np.arange(739,1108)
# train_names = np.arange(370,1108)
# test_names = np.arange(1,370)
#train_names = np.arange(1,1108)
#test_names = np.arange(370,739)

file_list = os.listdir(path_images["train"])
indices = sorted([int(f.split('-')[-1].split('.')[0]) for f in file_list])[:5]
split_idx = int(0.7 * len(indices))  # 70% train, 30% test
train_names = np.array(indices[:split_idx])
test_names = np.array(indices[split_idx:])


train_names = np.setdiff1d(train_names, test_names)
sequences = {"training": train_names[:],
             "trial":train_names[:20],
             "testing":  test_names[:],
             "all":      np.arange(1,1108)}
s = time.time()
# ===================================================================================
DataPoint = namedtuple("DataPoint", ["image", "label", "distlbl"])

def _data_point(fid, size="train", dist_thresh=20):
    s = time.time()
    basename = "img-{}.npy".format(fid)
    filename = os.path.join(path_images[size],basename)
    image = (np.load(filename)/255).astype(np.float32)
    
    filename = os.path.join(path_labels[size],basename)
    label = np.load(filename)//255
    
    filename = os.path.join(path_labels_dist[size],basename)
    label_dist = np.load(filename)
    label_dist[label_dist > dist_thresh] = dist_thresh
    print(basename)
    print(time.time() - s)
    return DataPoint(image, label, label_dist)

def load_dataset(sequence='training', size="train", each=1, dist_thresh=20):

    data_points = tuple(_data_point(fid, size, dist_thresh) for fid in sequences[sequence][::each])

    return data_points
