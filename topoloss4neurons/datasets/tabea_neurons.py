
from collections import namedtuple
import os
import numpy as np
from skimage.external import tifffile

# ===================================================================================
image_height = -1
scales = {"orig":1} 
base = "/cvlabsrc1/cvlab/datasets_leo/neurons_tabea/orig"
path_images={"orig":os.path.join(base, 'images_gray')}
path_labels={"orig":os.path.join(base, 'labels')}
path_labels_thin={"orig":os.path.join(base, 'labels')}
sequences = {"training": ["2"],
             "testing":  ["3"],
             "unlabeled":[],
             "all":      ["2","3"]}
# ===================================================================================
DataPoint = namedtuple("DataPoint", ["image", "label", "label_thin", "basename", "filename", "node_coords", "edges"])

def _data_point(fid, size="orig", labels="all", graph=False):
    
    basename = 'acq_{}.tif'.format(fid)
    filename = os.path.join(path_images[size], basename)
    image = tifffile.imread(filename)
    
    filename = os.path.join(path_labels[size], basename)
    _label = tifffile.imread(filename)
    _label = np.uint8(_label)    
    
    if labels=="orig" or labels=="all":
        label = _label
    else:
        label = None
        
    if labels=="thin" or labels=="all":
        label_thin = _label
    else:
        label_thin = None
        
    if graph:
        node_coords = None
        edges = None
    else:
        node_coords = None
        edges = None

    return DataPoint(image, label, label_thin, basename, filename, node_coords, edges)
        
def load_dataset(sequence='training', size="orig", labels="all", each=1, graph=False):
    
    data_points = tuple(_data_point(fid, size, labels, graph) for fid in sequences[sequence][::each])
        
    return data_points
