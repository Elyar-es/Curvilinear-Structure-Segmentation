
from collections import namedtuple
import os
import numpy as np
from skimage.external import tifffile
from scipy.ndimage.morphology import distance_transform_edt as dist

# ===================================================================================
image_height = -1
scales = {"orig":1} 
base = "/cvlabdata2/home/oner/snakesRegression/"
path_images={"orig":os.path.join(base, 'images')}
path_labels={"orig":os.path.join(base, 'labels')}
graph_labels={"orig":os.path.join(base, 'graph_lbl')}
path_labels_thin={"orig":os.path.join(base, 'labels')}
sequences = {"training": ['6.t7.npy','14.t7.npy',
                         '17.t7.npy','3.t7.npy',
                         '5.t7.npy','0.t7.npy',
                         '12.t7.npy','13.t7.npy',
                         '1.t7.npy','8.t7.npy'],
             "testing":  ['11.t7.npy', '4.t7.npy', 
                          '10.t7.npy', '16.t7.npy'],
             "all":      ['6.t7.npy','14.t7.npy',
                         '17.t7.npy','3.t7.npy',
                         '5.t7.npy','0.t7.npy',
                         '12.t7.npy','13.t7.npy',
                         '1.t7.npy','8.t7.npy',
                          '11.t7.npy', '4.t7.npy', 
                          '10.t7.npy', '16.t7.npy']}
# ===================================================================================
DataPoint = namedtuple("DataPoint", ["image", "label", "dist_labels", "basename", "filename", "node_coords", "edges"])

def _data_point(fid, size="orig", labels="all", graph=False):
    
    basename = '{}'.format(fid)
    filename = os.path.join(path_images[size], basename)
    image = np.load(filename)[0,:,:,:]
    
    filename = os.path.join(path_labels[size], basename)
    _label = np.load(filename)
    
    if labels=="orig" or labels=="all":
        label = _label
    else:
        label = None
        
    if labels=="thin" or labels=="all":
        dist_labels = dist(_label!=2)
    else:
        dist_labels = None
        
    if graph:
        filename = os.path.join(base_graphs, 'slice_{:02d}.pickle'.format(fid))
        data = utils.pickle_read(filename)
        node_coords = data['node_coordinates']
        edges = data['edges']
    else:
        node_coords = None
        edges = None

    return DataPoint(image, label, dist_labels, basename, filename, node_coords, edges)
        
def load_dataset(sequence='training', size="orig", labels="all", each=1, graph=False):
    
    data_points = tuple(_data_point(fid, size, labels, graph) for fid in sequences[sequence][::each])
        
    return data_points

