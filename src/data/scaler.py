import torch


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        dim = data.shape[-1]
        return torch.concat(
            [(data[..., i:i + 1] - self.mean[i]) / self.std[i] for i in range(dim)],
            dim=-1,
        )

    def inverse_transform(self, data):
        dim = data.shape[-1]
        return torch.concat(
            [data[..., i:i + 1] * self.std[i] + self.mean[i] for i in range(dim)],
            dim=-1,
        )
