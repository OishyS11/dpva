import torch

def concordance_correlation_coefficient(labels, pred):

    mean_pred = torch.mean(pred)
    mean_labels = torch.mean(labels)
    
    covariance = torch.mean((pred - mean_pred) * (labels - mean_labels))

    variance_pred = torch.var(pred)
    variance_labels = torch.var(labels)

    ccc = (2 * covariance) / (variance_pred + variance_labels + (mean_pred - mean_labels) ** 2)
    return ccc  

def ccc_loss(labels, pred):
    return 1 - concordance_correlation_coefficient(labels,pred)