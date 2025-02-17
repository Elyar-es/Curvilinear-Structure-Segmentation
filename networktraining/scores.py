import numpy as np

__all__ = ["dice_score", "confusion_matrix", 
           "precision_recall", "f1", "accuracy"]

def dice_score(pred, mask, eps=1e-6):
    """ Computes Dice score
    
    Parameters
    ----------
    pred : numpy.bool_
        predicted mask
    truth : numpy.bool_
        true mask    
    """  

    union = pred.sum() + mask.sum()
    intersection = (pred*mask).sum()

    return 2*intersection/(union + eps)

def confusion_matrix(pred, truth):
    """ Computes confusione matrix
    
    Parameters
    ----------
    pred : numpy.bool_
        predicted mask
    truth : numpy.bool_
        true mask    
        
    Return
    ------
    true-positives, true-negatives
    false-positives, false-negatives
    """
    
    mask_P = truth==True
    mask_N = truth==False
    TP = np.sum(pred[mask_P]==True)
    TN = np.sum(pred[mask_N]==False)
    FN = np.sum(pred[mask_P]==False)
    FP = np.sum(pred[mask_N]==True) 
    
    return TP, TN, FP, FN

def _precision(TP, FP, eps=1e-12):
    return TP/(TP + FP + eps)

def _recall(TP, FN, eps=1e-12):
    return TP/(TP + FN + eps)

def _f1(precision, recall, eps=1e-12):
    return 2.0/(1.0/(precision+eps) + 1.0/(recall+eps))
    
def _accuracy(TP, TN, FP, FN, eps=1e-12):
    return (TP + TN)/(TP + TN + FP + FN + eps)

def precision_recall(pred, truth, eps=1e-12):
    TP, TN, FP, FN = confusion_matrix(pred, truth)
    return _precision(TP, FP, eps), _recall(TP, FN, eps)

def f1(pred, truth, eps=1e-12):
    p,r = precision_recall(pred, truth, eps)
    return _f1(p, r, eps)
    
def accuracy(pred, truth, eps=1e-12):
    TP, TN, FP, FN = confusion_matrix(pred, truth)
    return _accuracy(TP, TN, FP, FN, eps)