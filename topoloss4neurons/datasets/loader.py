# from . import isbi12
# from . import tabea_neurons
# from . import neurons
# from . import roads
# from . import deepglobe
# from . import spacenet
from . import mass
# from . import canal
import numpy as np

def load_dataset(dataset_name, sequence='training', size="orig", labels="all", each=1, dist_lbl=True, graph=False, threshold=20):

    if dataset_name == 'isbi12':
        # data_points = isbi12.load_dataset(sequence, size, labels, each, dist_lbl, graph, threshold)
        pass   
    elif dataset_name == 'tabea':
        # data_points = tabea_neurons.load_dataset(sequence, size, labels, each, graph)
        pass   
    elif dataset_name == 'neuron':
        # data_points = neurons.load_dataset(sequence, size, labels, each, dist_lbl, graph)
        pass   
    elif dataset_name == 'roads':
        # data_points = roads.load_dataset(sequence, size, labels, each, dist_lbl, graph, threshold)
        pass   
    elif dataset_name == 'deepglobe':
        # data_points = deepglobe.load_dataset(sequence, size, labels, each, dist_lbl, graph, threshold)
        pass   
    elif dataset_name == 'spacenet':
        # data_points = spacenet.load_dataset(sequence, size, labels, each, dist_lbl, graph, threshold)
        pass   
    elif dataset_name == 'mass':
        data_points = mass.load_dataset(sequence, size, each, threshold)
    else:
        raise ValueError("unknown dataset '{}'".format(dataset_name))

    return data_points
