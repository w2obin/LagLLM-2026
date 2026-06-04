import torch
import numpy as np
import torch.utils.data
from utils.utils import get_adjacency_matrix, get_randmask, get_block_mask
import pandas as pd
from data.scaler import StandardScaler
import os


def generate_sample_by_sliding_window(data, sample_len, step=1):
    sample = []
    for i in range(0, data.shape[0] - sample_len, step):
        sample.append(torch.unsqueeze(data[i:i + sample_len], 0))
    if (data.shape[0] - sample_len) % step != 0:
        sample.append(torch.unsqueeze(data[-sample_len:], 0))
    return torch.cat(sample, 0)


class BasicDataset(torch.utils.data.Dataset):
    history: torch.Tensor       # (B, sample_len, node_num, features)
    target: torch.Tensor        # (B, sample_len + predict_len, node_num, features)
    timestamp: torch.Tensor     # (B, sample_len * 2, 5)  month, day, week, hour, minute
    cond_mask: torch.Tensor
    ob_mask: torch.Tensor

    def __init__(self, history, target, timestamp, cond_mask, ob_mask, training=False) -> None:
        self.history = history
        self.target = target
        self.timestamp = timestamp
        self.cond_mask = cond_mask
        self.ob_mask = ob_mask
        self.training = training

    def __len__(self):
        return self.history.shape[0]

    def __getitem__(self, index):
        return (self.history[index], self.target[index], self.timestamp[index],
                self.cond_mask[index], self.ob_mask[index])


class DataProvider:
    node_num: int
    features: int
    data: torch.Tensor
    timestamp: torch.Tensor
    mask: torch.Tensor
    mask_eval: torch.Tensor

    def __init__(self, data_path, adj_path, dataset, node_shuffle_seed=None) -> None:
        self.dataset = dataset

        self.data, self.node_num, self.features, \
            self.adj_mx, self.distance_mx, \
            self.timestamp, self.mask, self.mask_eval = self.read_data(data_path, adj_path)

        if node_shuffle_seed is not None:
            rdm = np.random.RandomState(node_shuffle_seed)
            idx = np.arange(self.node_num)
            rdm.shuffle(idx)
            idx = torch.from_numpy(idx)
            self.data = self.data[:, idx, :]
            self.adj_mx = self.adj_mx[idx, :][:, idx]

    def getdataset(self, sample_len, output_len, window_size,
                   input_dim, output_dim,
                   train_ratio, val_ratio, target_strategy, few_shot=1, device=None):
        import torch as _torch
        if device is None:
            device = _torch.device('cuda' if _torch.cuda.is_available() else 'cpu')
        self.data = self.data.float().to(device)
        self.timestamp = self.timestamp.to(device)
        self.mask = self.mask.float().to(device)
        self.mask_eval = self.mask_eval.float().to(device)

        all_len = self.data.shape[0]
        train_len = int(all_len * train_ratio)
        val_len = int(all_len * val_ratio)

        train_range = [0, int(train_len * few_shot)]
        val_range = [train_len, train_len + val_len]
        test_range = [train_len + val_len, all_len]

        scaler_mask = self.mask[train_range[0]:train_range[1]] != 0
        scaler_data = self.data[train_range[0]:train_range[1]]
        dim = scaler_data.shape[-1]
        mean = [scaler_data[..., i:i + 1][scaler_mask[..., i:i + 1]].mean() for i in range(dim)]
        std = [scaler_data[..., i:i + 1][scaler_mask[..., i:i + 1]].std() for i in range(dim)]
        self.scaler = self.getscalerclass()(mean, std)

        # ---- train ----
        train_data = self.data[train_range[0]:train_range[1]]
        train_te = self.timestamp[train_range[0]:train_range[1]]
        train_mask = self.mask[train_range[0]:train_range[1]]
        train_sample = generate_sample_by_sliding_window(train_data, sample_len=window_size)

        train_x = self.scaler.transform(train_sample[:, :sample_len, ...][..., :input_dim])
        train_y = train_sample[:, -output_len:, ...][..., :output_dim]
        train_te = generate_sample_by_sliding_window(train_te, sample_len=window_size)
        train_ob_mask = generate_sample_by_sliding_window(train_mask, sample_len=window_size)[..., :input_dim]
        if target_strategy == 'random':
            train_cond_mask = get_randmask(train_ob_mask[:, :sample_len], 0, 1).to(device)[..., :input_dim]
        else:
            tl = train_ob_mask.shape[0]
            train_cond_mask = torch.concat([
                get_block_mask(train_ob_mask[i, :sample_len].cpu(), target_strategy='hybrid',
                               min_seq=3, max_seq=12).to(device).unsqueeze(0)
                for i in range(tl)
            ])[..., :input_dim]
        train_dataset = BasicDataset(history=train_x, target=train_y, timestamp=train_te,
                                     cond_mask=train_cond_mask, ob_mask=train_ob_mask, training=True)

        # ---- val ----
        val_data = self.data[val_range[0]:val_range[1]]
        val_te = self.timestamp[val_range[0]:val_range[1]]
        val_mask = self.mask[val_range[0]:val_range[1]]
        val_mask_eval = self.mask_eval[val_range[0]:val_range[1]]
        val_sample = generate_sample_by_sliding_window(val_data, sample_len=window_size)
        val_x = self.scaler.transform(val_sample[:, :sample_len, ...][..., :input_dim])
        val_y = val_sample[:, -output_len:, ...][..., :output_dim]
        val_te = generate_sample_by_sliding_window(val_te, sample_len=window_size)
        val_ob_mask = generate_sample_by_sliding_window(val_mask_eval, sample_len=window_size)[..., :input_dim]
        val_cond_mask = generate_sample_by_sliding_window(val_mask, sample_len=window_size)[:, :sample_len][..., :input_dim]
        val_dataset = BasicDataset(history=val_x, target=val_y, timestamp=val_te,
                                   cond_mask=val_cond_mask, ob_mask=val_ob_mask)

        # ---- test ----
        test_data = self.data[test_range[0]:test_range[1]]
        test_te = self.timestamp[test_range[0]:test_range[1]]
        test_mask = self.mask[test_range[0]:test_range[1]]
        test_mask_eval = self.mask_eval[test_range[0]:test_range[1]]
        test_sample = generate_sample_by_sliding_window(test_data, sample_len=window_size)
        test_x = self.scaler.transform(test_sample[:, :sample_len, ...][..., :input_dim])
        test_y = test_sample[:, -output_len:, ...][..., :output_dim]
        test_te = generate_sample_by_sliding_window(test_te, sample_len=window_size)
        test_ob_mask = generate_sample_by_sliding_window(test_mask_eval, sample_len=window_size)[..., :input_dim]
        test_cond_mask = generate_sample_by_sliding_window(test_mask, sample_len=window_size)[:, :sample_len][..., :input_dim]
        test_dataset = BasicDataset(history=test_x, target=test_y, timestamp=test_te,
                                    cond_mask=test_cond_mask, ob_mask=test_ob_mask)

        return train_dataset, val_dataset, test_dataset

    def getadj(self):
        return self.adj_mx, self.distance_mx

    def getscalerclass(self):
        return StandardScaler


def generatetimestamp(start, periods, freq):
    time = pd.date_range(start=start, periods=periods, freq=freq)
    month = np.reshape(time.month, (-1, 1))
    dayofmonth = np.reshape(time.day, (-1, 1))
    dayofweek = np.reshape(time.weekday, (-1, 1))
    hour = np.reshape(time.hour, (-1, 1))
    minute = np.reshape(time.minute, (-1, 1))
    timestamp = np.concatenate((month, dayofmonth, dayofweek, hour, minute), -1)
    return torch.tensor(timestamp)


timestampfun = {
    'PEMS08': lambda T: generatetimestamp(start='20160701 00:00:00', periods=T, freq='5min'),
}


class PEMSFLOWProvider(DataProvider):
    def read_data(self, data_path, adj_path=None) -> None:
        data = torch.from_numpy(np.load(data_path)['data'][..., :])
        T, node_num, features = data.shape

        id_filename = adj_path.replace('csv', 'txt') if 'PEMS03' in self.dataset else None
        adj_mx, distance_mx = get_adjacency_matrix(adj_path, node_num, id_filename)
        adj_mx = np.where(np.eye(node_num).astype('bool'), 1, adj_mx)

        timestamp = timestampfun[self.dataset[:6]](T)

        return data, node_num, features, \
            adj_mx, distance_mx, \
            timestamp, torch.ones_like(data), torch.ones_like(data)


class PEMSMISSINGProvider(DataProvider):
    def read_data(self, data_path, adj_path=None) -> None:
        dir_name = os.path.dirname(data_path)
        fileName = os.path.basename(data_path)

        true_datapath = os.path.join(dir_name, fileName.replace('miss', 'true'))
        miss_datapath = os.path.join(dir_name, fileName.replace('true', 'miss'))

        miss_data = np.load(miss_datapath)
        mask = torch.from_numpy(miss_data['mask'][:, :, :].astype('long'))
        data = np.load(true_datapath)['data'].astype(np.float32)[:, :, :]
        data[np.isnan(data)] = 0
        data = torch.from_numpy(data)

        T, node_num, features = data.shape

        adj_mx, distance_mx = get_adjacency_matrix(adj_path, node_num)
        adj_mx = np.where(np.eye(node_num).astype('bool'), 1, adj_mx)

        timestamp = timestampfun[self.dataset[:6]](T)

        return data, node_num, features, \
            adj_mx, distance_mx, \
            timestamp, mask, torch.ones_like(data)
