import torch
from torch import nn

import sys


class EGNN(nn.Module):
    def __init__(self,
        edge_mlp:nn.Module,
        node_mlp:nn.Module,
        coord_mlp:nn.Module)->None:
        super().__init__()
        self.edge_mlp = edge_mlp
        self.node_mlp = node_mlp
        self.coord_mlp = coord_mlp
    
    def forward(self,
            h:torch.Tensor,
            x:torch.Tensor,
            edge_index:torch.Tensor,
            batch_index:torch.Tensor,
            edge_attr:torch.Tensor = None)->tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: ノード特徴量 (num_nodes, node_feature_dim)
            x: ノード座標 (num_nodes, coord_dim)
            edge_index: エッジのインデックス (2, num_edges)
            edge_attr: エッジ特徴量 (num_edges, edge_feature_dim)
        Returns:
            h_out: 更新されたノード特徴量 (num_nodes, node_feature_dim)
            x_out: 更新されたノード座標 (num_nodes, coord_dim)
        """
        x_diff = x[edge_index[1]] - x[edge_index[0]]
        edge_input = torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr, torch.sum(x_diff**2, dim=-1, keepdim=True)], dim=-1)

        m_ij = self.edge_mlp(edge_input)
        w_ij = self.coord_mlp(m_ij)
        x_message = w_ij * x_diff

        x_sum = torch.zeros_like(x).scatter_add_(0, edge_index[0].unsqueeze(-1).expand_as(x_message), x_message)
        num_nodes_per_graph = torch.bincount(batch_index)
        x_out = x + x_sum / num_nodes_per_graph[batch_index].unsqueeze(-1)

        m_i = torch.zeros_like(h).scatter_add_(0, edge_index[0].unsqueeze(-1).expand_as(m_ij), m_ij)
        node_input = torch.cat([h, m_i], dim=-1)
        h_out = self.node_mlp(node_input)

        return h_out, x_out


class EGNN_velocity(EGNN):
    def __init__(self,
        edge_mlp:nn.Module,
        node_mlp:nn.Module,
        coord_mlp:nn.Module,
        velocity_mlp:nn.Module)->None:
        super().__init__(edge_mlp, node_mlp, coord_mlp)
        self.velocity_mlp = velocity_mlp

    def forward(self,
            h:torch.Tensor,
            x:torch.Tensor,
            v:torch.Tensor,
            edge_index:torch.Tensor,
            batch_index:torch.Tensor,
            edge_attr:torch.Tensor = None)->tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        
        x_diff = x[edge_index[1]] - x[edge_index[0]]
        edge_input = torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr, torch.sum(x_diff**2, dim=-1, keepdim=True)], dim=-1)

        m_ij = self.edge_mlp(edge_input)
        w_ij = self.coord_mlp(m_ij)
        x_message = w_ij * x_diff

        v_sum = torch.zeros_like(x).scatter_add_(0, edge_index[0].unsqueeze(-1).expand_as(x_message), x_message)
        num_nodes_per_graph = torch.bincount(batch_index)
        v_out = self.velocity_mlp(v) + v_sum / num_nodes_per_graph[batch_index].unsqueeze(-1)

        x_out = x + v_out

        m_i = torch.zeros_like(h).scatter_add_(0, edge_index[0].unsqueeze(-1).expand_as(m_ij), m_ij)
        node_input = torch.cat([h, m_i], dim=-1)
        h_out = self.node_mlp(node_input)

        return h_out, x_out, v_out