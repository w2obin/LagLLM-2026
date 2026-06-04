import numpy as np
import torch
import os
import time
from typing import Dict, Optional
import logging
from matplotlib import pyplot as plt
import networkx as nx


def draw_loss_line(train_loss_line, val_loss_line, save_path):
    plt.figure()
    plt.plot(train_loss_line['x'], train_loss_line['y'], label='train loss')
    plt.plot(val_loss_line['x'], val_loss_line['y'], label='val loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend()
    plt.savefig(save_path)
    plt.close()


def check_dir(path: str, mkdir=False):
    if os.path.exists(path):
        return True
    if mkdir:
        os.mkdir(path)
        return True
    return False


def print_conf(config: Dict, logger: Optional[logging.Logger] = None):
    output = logger.info if logger is not None else print
    output('*' * 10 + 'config' + '*' * 10)
    for section in config.keys():
        output(f'[{section}]')
        for key in config[section]:
            output(f'{key} = {config[section][key]}\n')
    output('*' * 26)


def get_time_str():
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))


def lap_eig(adj_matrix):
    N, _ = adj_matrix.shape
    D = np.sum(adj_matrix, axis=1)
    D = np.divide(1, np.sqrt(D), out=np.zeros_like(D))
    D = np.nan_to_num(D, nan=0)
    D = np.diag(D)
    L = np.eye(N) - D @ adj_matrix @ D

    eigval, eigvec = np.linalg.eig(L)
    return np.real(eigvec), np.real(eigval)


def topological_sort(adj_mx):
    N = adj_mx.shape[0]
    A = adj_mx * (1 - np.eye(N)).astype(np.int32)
    d_in = adj_mx.sum(axis=0).astype(np.float64)

    node_order_list = []
    while len(node_order_list) != N:
        idx = int(np.argmin(d_in))
        node_order_list.append(idx)
        d_in -= A[idx, :]
        d_in[idx] = np.inf

    return node_order_list, list(np.argsort(node_order_list))


def get_adjacency_matrix(distance_df_filename, num_of_vertices, id_filename=None):
    if 'npy' in distance_df_filename:
        adj_mx = np.load(distance_df_filename)
        return adj_mx, adj_mx

    import csv
    A = np.zeros((int(num_of_vertices), int(num_of_vertices)), dtype=np.float32)
    distance_A = np.zeros_like(A)

    if id_filename:
        with open(id_filename, 'r') as f:
            id_dict = {str(i): idx for idx, i in enumerate(f.read().strip().split('\n'))}
        with open(distance_df_filename, 'r') as f:
            f.readline()
            reader = csv.reader(f)
            for row in reader:
                if len(row) != 3:
                    continue
                i, j, distance = str(row[0]), str(row[1]), float(row[2])
                A[id_dict[i], id_dict[j]] = 1
                distance_A[id_dict[i], id_dict[j]] = distance
        return A, distance_A

    with open(distance_df_filename, 'r') as f:
        f.readline()
        reader = csv.reader(f)
        for row in reader:
            if len(row) != 3:
                continue
            i, j, distance = int(row[0]), int(row[1]), float(row[2])
            A[i, j] = 1
            distance_A[i, j] = distance
    return A, distance_A


# ----------------------------------------------------------------------
# Mask 生成
# ----------------------------------------------------------------------

def get_randmask(observed_mask, min_miss_ratio=0., max_miss_ratio=1.):
    rand_for_mask = torch.rand_like(observed_mask) * observed_mask
    rand_for_mask = rand_for_mask.reshape(-1)
    sample_ratio = np.random.rand() * (max_miss_ratio - min_miss_ratio) + min_miss_ratio
    num_observed = observed_mask.sum().item()
    num_masked = round(num_observed * sample_ratio)
    rand_for_mask[rand_for_mask.topk(num_masked).indices] = -1
    cond_mask = (rand_for_mask > 0).reshape(observed_mask.shape).float()
    return cond_mask


def get_block_mask(observed_mask, target_strategy='hybrid', min_seq=3, max_seq=12):
    rand_sensor_mask = torch.rand_like(observed_mask)
    sample_ratio = np.random.rand() * 0.15
    mask = rand_sensor_mask < sample_ratio

    randint = np.random.randint
    for col in range(observed_mask.shape[1]):
        idxs = np.flatnonzero(mask[:, col])
        if not len(idxs):
            continue
        fault_len = min_seq
        if max_seq > min_seq:
            fault_len += int(randint(max_seq - min_seq))
        idxs_ext = np.concatenate([np.arange(i, i + fault_len) for i in idxs])
        idxs = np.unique(idxs_ext)
        idxs = np.clip(idxs, 0, observed_mask.shape[0] - 1)
        mask[idxs, col] = True

    rand_base_mask = torch.rand_like(observed_mask) < 0.05
    block_mask = 1 - (mask | rand_base_mask).to(torch.float32)

    cond_mask = observed_mask.clone()
    if target_strategy == "hybrid" and np.random.rand() > 0.7:
        cond_mask = get_randmask(observed_mask, 0., 1.)
    else:
        cond_mask = block_mask * cond_mask
    return cond_mask
