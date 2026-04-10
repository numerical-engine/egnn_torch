import torch
import torch_geometric
from torch_geometric.data import Data
import sys

import egnn_torch

###データセットの作成###
node_num = 5

node_feature_dim = 16
edge_feature_dim = 8
# ノード特徴量の作成
node_features = torch.randn(node_num, node_feature_dim)
node_coordinates = torch.randn(node_num, 2)  # ノードの座標

adj_matrix = torch.randint(0, 2, (node_num, node_num))  # 隣接行列
adj_matrix = adj_matrix + adj_matrix.T  # 対称行列にする
adj_matrix = (adj_matrix > 0).int()  # 二値化
# 自己ループの除去
adj_matrix = adj_matrix - torch.diag_embed(torch.diagonal(adj_matrix))
# COO形式に変換
adj_matrix = torch.nonzero(adj_matrix, as_tuple=False).t()
# エッジ特徴量の作成
edge_features = torch.randn(adj_matrix.size(1), edge_feature_dim)

data = [Data(x = node_features, edge_index = adj_matrix, edge_attr = edge_features, pos = node_coordinates)]
dataloader = torch_geometric.loader.DataLoader(data, batch_size = 1)

edge_mlp = torch.nn.Linear(node_feature_dim * 2 + edge_feature_dim + 1, node_feature_dim)
node_mlp = torch.nn.Linear(2*node_feature_dim, node_feature_dim)
coord_mlp = torch.nn.Linear(node_feature_dim, 1)
layer = egnn_torch.EGNN(edge_mlp = edge_mlp, node_mlp = node_mlp, coord_mlp = coord_mlp)

for batch in dataloader:
    h, x, edge_index, edge_attr = batch.x, batch.pos, batch.edge_index, batch.edge_attr
    y_original, x_original = layer(h, x, edge_index, batch.batch, edge_attr)

    x_rotated = torch.matmul(x, torch.tensor([[0., -1.], [1., 0.]]))  # 90度回転
    y_rotated, x_rotated = layer(h, x_rotated, edge_index, batch.batch, edge_attr)
    
    # # y_original = torch.matmul(y_original, torch.tensor([[0., -1.], [1., 0.]]))

    print(y_rotated - y_original)
    print(x_rotated - torch.matmul(x_original, torch.tensor([[0., -1.], [1., 0.]])))
    sys.exit()