import torch
def knn_points(a, b, la=None, lb=None, K=1):
    "Exact K nearest neighbours, squared distances, like pytorch3d's."
    out = [torch.cdist(c, b[0]).topk(K, largest=False) for c in a[0].split(65536)]
    return torch.cat([o[0] for o in out])[None] ** 2, torch.cat([o[1] for o in out])[None], None
