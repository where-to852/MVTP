"""
Utility functions for CLIP encoder.

This module contains standalone utility functions used by the CLIP encoder,
including token selection algorithms and analysis tools.
"""

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.neighbors import LocalOutlierFactor


def complement_idx(idx, dim):
    """
    Compute the complement of given indices.
    
    Args:
        idx: Selected indices tensor
        dim: Total dimension size
        
    Returns:
        Tensor containing indices not in idx
    """
    a = torch.arange(dim, device=idx.device)
    ndim = idx.ndim
    dims = idx.shape
    n_idx = dims[-1]
    dims = dims[:-1] + (-1,)
    for i in range(1, ndim):
        a = a.unsqueeze(0)
    a = a.expand(*dims)
    masked = torch.scatter(a, -1, idx, 0)
    compl, _ = torch.sort(masked, dim=-1, descending=False)
    compl = compl.permute(-1, *tuple(range(ndim - 1)))
    compl = compl[n_idx:].permute(*(tuple(range(1, ndim)) + (0,)))
    return compl


def find_max_derivative_position(data, k=10, contamination='auto'):
    """
    Find the position of maximum derivative using Local Outlier Factor.
    
    This function uses LOF to detect outliers in the data distribution,
    which helps determine an optimal threshold for token selection.
    
    Args:
        data: Input tensor
        k: Number of neighbors for LOF
        contamination: Contamination parameter for LOF
        
    Returns:
        float: Outlier ratio (used as selection ratio)
    """
    data = data.to(dtype=torch.float32).cpu().numpy().flatten()  
    
    # Guard against empty input
    if len(data) == 0:
        return 0.0  # No data; select no tokens
    
    # Too few points for LOF analysis
    if len(data) <= k:
        return 1.0  # Retain all tokens
    
    data = [[data[i]] for i in range(len(data))]
    
    lof = LocalOutlierFactor(n_neighbors=k, contamination=contamination)  
    y_pred = lof.fit_predict(data)  
    
    outlier_count = np.sum(y_pred == -1)  
    outlier_ratio = outlier_count / len(y_pred)  
      
    return outlier_ratio


