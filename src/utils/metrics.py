import torch


def MAE_torch(pred, true, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(true, mask_value)
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return torch.mean(torch.abs(true - pred))


def RMSE_torch(pred, true, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(true, mask_value)
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return torch.sqrt(torch.mean((pred - true) ** 2))


def MAPE_torch(pred, true, mask_value=1e-6):
    if mask_value is not None:
        mask = torch.gt(true, mask_value)
        pred = torch.masked_select(pred, mask)
        true = torch.masked_select(true, mask)
    return torch.mean(torch.abs(torch.div((true - pred), true)))


def cal_metrics(predicts, targets, eval_mask):
    F = targets.shape[-1]

    def _per_feature(metric_fn, threshold=None):
        results = []
        for f in range(F):
            mask = eval_mask[..., f]
            if threshold is not None:
                mask = mask & (targets[..., 0] >= threshold)
            results.append(metric_fn(pred=predicts[..., f][mask], true=targets[..., f][mask]).item())
        return results

    mae = _per_feature(MAE_torch)
    rmse = _per_feature(RMSE_torch)
    mape = _per_feature(MAPE_torch)
    mape_10 = _per_feature(MAPE_torch, threshold=10)
    mape_20 = _per_feature(MAPE_torch, threshold=20)

    return mae, rmse, mape, mape_10, mape_20
