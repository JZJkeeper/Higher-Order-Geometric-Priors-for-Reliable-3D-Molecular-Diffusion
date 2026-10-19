from torch import Tensor, nn
import torch
import math
import time as tt
from egnn.encoders import AngleEncoder,  BondEncoder
from egnn.functions import (
    MLP,
    GatedMLP,
    aggregate,
    aggregate_optimized,
    aggregate_optim,
    find_activation,
    find_normalization,
    segment_sum,
    segment_softmax,
)


"""
EGNN 的 bond_graph 版本 V2:
相较于 V1 的改变：
SwishLayer --> bond,angle

"""



class SwishLayer(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        bias=True,
    ):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)
        self.sigmoid = nn.Sigmoid()

    def forward(self, feas):
        feas = self.linear(feas)
        return feas * self.sigmoid(feas)
    

class GCL_atom(nn.Module):
    def __init__(self, input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=0, nodes_att_dim=0, act_fn=nn.SiLU(), attention=False):
        super(GCL_atom, self).__init__()
        input_edge = input_nf * 2
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.attention = attention

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + input_nf, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn)

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf + nodes_att_dim, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, output_nf))

        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid())

        self.w_res_atom = torch.nn.Parameter(torch.ones(1, hidden_nf), requires_grad=True)

    def edge_model(self, source, target, edge_attr):
        
        if edge_attr is None:  # Unused.
            out = torch.cat([source, target], dim=1)
        else:
            out = torch.cat([source, target, edge_attr], dim=1)
        mij = self.edge_mlp(out)

        if self.attention:
            att_val = self.att_mlp(mij)
            out = mij * att_val
        else:
            out = mij

        # if edge_mask is not None:
        #     out = out * edge_mask
        return out, mij

    def node_model(self, x, edge_index, edge_attr, node_attr):
        
        row, col, _ = edge_index
        agg = unsorted_segment_sum(edge_attr, row, num_segments=x.size(0),
                                   normalization_factor=self.normalization_factor,
                                   aggregation_method=self.aggregation_method)
        if node_attr is not None:
            agg = torch.cat([x, agg, node_attr], dim=1)
        else:
            agg = torch.cat([x, agg], dim=1)
        out = self.w_res_atom * x + self.node_mlp(agg)
        return out, agg

    def forward(self, h, bond_feas, edge_index, edge_attr=None, node_attr=None):
        
        row, col, _ = edge_index
        edge_feat, mij = self.edge_model(h[row], h[col], edge_attr)
        h, agg = self.node_model(h, edge_index, edge_feat, node_attr)
        # if node_mask is not None:
        #     h = h * node_mask
        return h, mij


class EquivariantUpdate_atom(nn.Module):
    def __init__(self, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=1, act_fn=nn.SiLU(), tanh=False, coords_range=10.0):
        super(EquivariantUpdate_atom, self).__init__()
        self.tanh = tanh
        self.coords_range = coords_range
        input_edge = hidden_nf * 3
        layer = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)
        self.coord_mlp = nn.Sequential(
            nn.Linear(input_edge, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn,
            layer)
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

        self.w_res_bond = torch.nn.Parameter(torch.ones(1, hidden_nf), requires_grad=True)

    def coord_model(self, h, coord, edge_index, bond_graph, directed2undirected, edge_attr):
        row, col, _ = edge_index
        input_tensor = torch.cat([h[row], h[col], edge_attr], dim=1)
        send_bond_list = bond_graph[:, 1].to(torch.int64)
        if self.tanh:
            trans = torch.tanh(self.coord_mlp(input_tensor)) * self.coords_range
        else:
            trans = self.coord_mlp(input_tensor)
        
        trans = segment_sum(trans, directed2undirected.to(dtype=torch.int64), None)/2
        # if edge_mask is not None:
        #     trans = trans * edge_mask
        # agg = unsorted_segment_sum(trans, send_bond_list, num_segments=coord.size(0),
        #                            normalization_factor=self.normalization_factor,
        #                            aggregation_method=self.aggregation_method)
        coord = self.w_res_bond * coord + trans
        return coord

    def forward(self, h, coord, edge_index, batched_bond_graph, directed2undirected, edge_attr=None):
        coord = self.coord_model(h, coord, edge_index, batched_bond_graph, directed2undirected, edge_attr)
        # if node_mask is not None:
        #     coord = coord * node_mask
        return coord



class GCL_bond(nn.Module):
    def __init__(self, input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=0, nodes_att_dim=0, act_fn=nn.SiLU(), attention=False):
        super(GCL_bond, self).__init__()
        input_edge = input_nf * 2
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.attention = attention

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + input_nf, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn)

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf + nodes_att_dim, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, output_nf))

        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid())

        self.w_res_angle = torch.nn.Parameter(torch.ones(1, hidden_nf), requires_grad=True)


    def edge_model(self, source, target, edge_attr):
        
        if edge_attr is None:  # Unused.
            out = torch.cat([source, target], dim=1)
        else:
            out = torch.cat([source, target, edge_attr], dim=1)
        mij = self.edge_mlp(out)

        if self.attention:
            att_val = self.att_mlp(mij)
            out = mij * att_val
        else:
            out = mij

        # if edge_mask is not None:
        #     out = out * edge_mask
        return out, mij

    def node_model(self, x, send_bond_list, edge_feat, node_attr):
        
        # row, col , _ = edge_index
        # agg = unsorted_segment_sum(edge_attr, send_bond_list, num_segments=x.size(0),
        #                            normalization_factor=self.normalization_factor,
        #                            aggregation_method=self.aggregation_method)
        agg = edge_feat
        if node_attr is not None:
            agg = torch.cat([x, agg, node_attr], dim=1)
        else:
            agg = torch.cat([x, agg], dim=1)
        out = self.w_res_angle * x + self.node_mlp(agg)
        return out, agg

    def forward(self, bond_feas, angle_feas, edge_index, bond_graph, edge_attr=None, node_attr=None):
        
        # row, col,_ = edge_index
        send_bond_list = bond_graph[:, 1].to(torch.int64)
        receive_bond_list = bond_graph[:, 2].to(torch.int64)
        send_bond_feas = torch.index_select(bond_feas, 0, send_bond_list)
        receive_bond_feas = torch.index_select(bond_feas, 0, receive_bond_list)
        edge_feat, mij = self.edge_model(send_bond_feas, receive_bond_feas, edge_attr=angle_feas)
        angle_feas, agg = self.node_model(angle_feas, send_bond_list, edge_feat, node_attr)
        # if node_mask is not None:
        #     h = h * node_mask
        return angle_feas, mij


class EquivariantUpdate_bond(nn.Module):
    def __init__(self, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=1, act_fn=nn.SiLU(), tanh=False, coords_range=10.0):
        super(EquivariantUpdate_bond, self).__init__()
        self.tanh = tanh
        self.coords_range = coords_range
        input_edge = hidden_nf * 3
        # layer = nn.Linear(hidden_nf, 1, bias=False)
        layer = nn.Linear(hidden_nf, hidden_nf, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)
        self.coord_mlp = nn.Sequential(
            nn.Linear(input_edge, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn,
            layer)
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

        self.send_atten_layer = nn.Linear(
            in_features = hidden_nf, out_features = hidden_nf, bias = False
        )
        self.receive_atten_layer = nn.Linear(
            in_features = hidden_nf, out_features = hidden_nf, bias = False
        )
        self.w_res_bond = torch.nn.Parameter(torch.ones(1, hidden_nf), requires_grad=True)


    def coord_model(self, bond_feas, angle_feas, edge_index, bond_graph, edge_attr):
        row, col,_ = edge_index
        send_bond_list = bond_graph[:, 1].to(torch.int64)
        receive_bond_list = bond_graph[:, 2].to(torch.int64)

        send_attn = self.send_atten_layer(angle_feas)
        receive_attn = self.receive_atten_layer(angle_feas)

        bincount_send_bond = torch.bincount( bond_graph[:, 1].to(torch.int64) )                          # 统计每个原子作为 发送端 的次数
        bincount_send_bond = bincount_send_bond.where(bincount_send_bond != 0, bincount_send_bond.new_ones(1))     # 有原子作为发送端次数是0，则修改为1
        bincount_receive_bond = torch.bincount( bond_graph[:, 2].to(torch.int64) )                       # 统计每个原子作为 接收端 的次数
        bincount_receive_bond = bincount_receive_bond.where(bincount_receive_bond != 0, bincount_receive_bond.new_ones(1))

        num_segment = None
        send_weight = segment_softmax(send_attn, send_bond_list, num_segment)
        receive_weight = segment_softmax(receive_attn, receive_bond_list, num_segment)

        send_message = send_weight * angle_feas
        receive_message = receive_weight * angle_feas

        send_bond_feas = aggregate_optim(send_message, send_bond_list, bincount_send_bond, average=False, num_owner=len(bond_feas))
        receive_bond_feas = aggregate_optim(receive_message, receive_bond_list, bincount_receive_bond, average=False, num_owner=len(bond_feas))
        

        input_tensor = torch.cat([bond_feas, send_bond_feas, receive_bond_feas], dim=1)

        if self.tanh:
            trans = torch.tanh(self.coord_mlp(input_tensor)) * self.coords_range
        else:
            trans = self.coord_mlp(input_tensor)

        # if self.tanh:
        #     trans = coord_diff * torch.tanh(self.coord_mlp(input_tensor)) * self.coords_range
        # else:
        #     trans = coord_diff * self.coord_mlp(input_tensor)
        # if edge_mask is not None:
        #     trans = trans * edge_mask
        # agg = unsorted_segment_sum(trans, send_bond_list, num_segments=bond_feas.size(0),
        #                            normalization_factor=self.normalization_factor,
        #                            aggregation_method=self.aggregation_method)
        bond_feas = self.w_res_bond * bond_feas + trans
        return bond_feas

    def forward(self, bond_feas, angle_feas, edge_index, bond_graph, edge_attr=None, ):
        bond_feas = self.coord_model(bond_feas, angle_feas, edge_index, bond_graph, edge_attr)
        # if node_mask is not None:
        #     coord = coord * node_mask
        return bond_feas


class EquivariantBlock(nn.Module):
    def __init__(self, hidden_nf, edge_feat_nf=2, device='cpu', act_fn=nn.SiLU(), n_layers=2, attention=True,
                 norm_diff=True, tanh=False, coords_range=15, norm_constant=1, sin_embedding=None,
                 normalization_factor=100, aggregation_method='sum'):
        super(EquivariantBlock, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range)
        self.norm_diff = norm_diff
        self.norm_constant = norm_constant
        self.sin_embedding = sin_embedding
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

        for i in range(0, n_layers):
            self.add_module("gcl_a_%d" % i, GCL_atom(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=edge_feat_nf,
                                              act_fn=act_fn, attention=attention,
                                              normalization_factor=self.normalization_factor,
                                              aggregation_method=self.aggregation_method))
        self.add_module("gcl_a_equiv", EquivariantUpdate_atom(hidden_nf, edges_in_d=edge_feat_nf, act_fn=nn.SiLU(), tanh=tanh,
                                                       coords_range=self.coords_range_layer,
                                                       normalization_factor=self.normalization_factor,
                                                       aggregation_method=self.aggregation_method))
        
        for i in range(0, n_layers):
            self.add_module("gcl_b_%d" % i, GCL_bond(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=edge_feat_nf,
                                              act_fn=act_fn, attention=attention,
                                              normalization_factor=self.normalization_factor,
                                              aggregation_method=self.aggregation_method))
        self.add_module("gcl_b_equiv", EquivariantUpdate_bond(hidden_nf, edges_in_d=edge_feat_nf, act_fn=nn.SiLU(), tanh=tanh,
                                                       coords_range=self.coords_range_layer,
                                                       normalization_factor=self.normalization_factor,
                                                       aggregation_method=self.aggregation_method))

        self.to(self.device)

    def forward(self, h, bond_feas, edge_index, bond_vectors, batched_bond_graph, directed2undirected, undirected2directed, angle_feas, edge_attr=None):
        # # Edit Emiel: Remove velocity as input
        # distances, coord_diff = coord2diff(bond_feas, edge_index, self.norm_constant)
        # if self.sin_embedding is not None:
        #     distances = self.sin_embedding(distances)
        

        for i in range(0, self.n_layers):
            angle_feas, _ = self._modules["gcl_b_%d" % i](bond_feas, angle_feas, edge_index, batched_bond_graph, edge_attr=edge_attr)
        bond_feas = self._modules["gcl_b_equiv"](bond_feas, angle_feas, edge_index, batched_bond_graph, edge_attr)

        edge_attr = torch.index_select(bond_feas, 0, directed2undirected)

        for i in range(0, self.n_layers):
            h, _ = self._modules["gcl_a_%d" % i](h, bond_feas, edge_index, edge_attr=edge_attr)
        bond_feas = self._modules["gcl_a_equiv"](h, bond_feas, edge_index, batched_bond_graph, directed2undirected, edge_attr)



        # Important, the bias of the last linear might be non-zero
        # if node_mask is not None:
        #     h = h * node_mask
        return h, bond_feas




class EGNN(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu', act_fn=nn.SiLU(), n_layers=3, attention=False,
                 norm_diff=True, out_node_nf=None, tanh=False, coords_range=15, norm_constant=1, inv_sublayers=2,
                 sin_embedding=False, normalization_factor=100, aggregation_method='sum'):
        super(EGNN, self).__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range/n_layers)
        self.norm_diff = norm_diff
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method


        if sin_embedding:
            self.sin_embedding = SinusoidsEmbeddingNew()
            edge_feat_nf = self.sin_embedding.dim * 2
        else:
            self.sin_embedding = None
            edge_feat_nf = 2

        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)

        atom_fea_dim = hidden_nf
        bond_fea_dim = hidden_nf
        angle_fea_dim = hidden_nf
        num_radial: int = hidden_nf // 2 -1
        num_angular: int = hidden_nf // 2 -1
        atom_graph_cutoff: float = 6
        bond_graph_cutoff: float = 3
        cutoff_coeff: int = 8
        learnable_rbf: bool = True
        mlp_dropout: float = 0
        non_linearity = "silu"


        self.bond_basis_expansion = BondEncoder(
            atom_graph_cutoff=atom_graph_cutoff,
            bond_graph_cutoff=bond_graph_cutoff,  
            num_radial=num_radial,      # 31
            cutoff_coeff=cutoff_coeff,  # 8
            learnable=True,   # True
        )

        self.angle_basis_expansion = AngleEncoder(
            num_angular=num_angular, learnable=learnable_rbf
        )

        self.bond_embedding = nn.Linear(
            in_features=num_radial, out_features=bond_fea_dim, bias=False
        )

        self.angle_embedding = nn.Linear(
            in_features=num_angular, out_features=angle_fea_dim, bias=False
        )

        self.bond_weights_ag = nn.Linear(
            in_features=num_radial, out_features=atom_fea_dim, bias=False
        )
        self.bond_weights_bg = nn.Linear(
            in_features=num_radial, out_features=bond_fea_dim, bias=False
        )

        # predict atom coord 
        self.edge_head = MLP(
            input_dim=bond_fea_dim,
            hidden_dim=bond_fea_dim,
            output_dim=3,
            dropout=mlp_dropout,
            activation=non_linearity,
        )

        self.bond_swish_layer = SwishLayer(in_dim = bond_fea_dim,
                                           out_dim = bond_fea_dim,
                                           bias=False)
        
        self.angle_swish_layer = SwishLayer(in_dim = angle_fea_dim,
                                           out_dim = angle_fea_dim,
                                           bias=False)


        for i in range(0, n_layers):
            self.add_module("e_block_%d" % i, EquivariantBlock(hidden_nf, edge_feat_nf=edge_feat_nf, device=device,
                                                               act_fn=act_fn, n_layers=inv_sublayers,
                                                               attention=attention, norm_diff=norm_diff, tanh=tanh,
                                                               coords_range=coords_range, norm_constant=norm_constant,
                                                               sin_embedding=self.sin_embedding,
                                                               normalization_factor=self.normalization_factor,
                                                               aggregation_method=self.aggregation_method))
        self.to(self.device)

    def forward(self, h, x, edge_index, bs, n_nodes, node_mask=None, edge_mask=None):

        node_mask = node_mask.view(bs, n_nodes)

        # 注意，这里的get_adj_matrix和带cutoff的get_adj_matrix_cutoff的替换后，coord2diff 里面也需要修改
        # edge_index_1, num_now = get_adj_matrix(node_mask, self.device)
        edge_index_1 = get_adj_matrix_cutoff(node_mask, x, 6, self.device)
        row,col,_ = edge_index_1

        # Edit Emiel: Remove velocity as input
        distances, _ = coord2diff(x, edge_index_1)
        if self.sin_embedding is not None:
            distances = self.sin_embedding(distances)
        h = self.embedding(h)
        mask = node_mask.view(bs*n_nodes,).squeeze(-1).bool().view(bs*n_nodes,) 
        h = h[mask]    # (num_real_atoms, hidden_nf)
        x = x[mask]    # (num_real_atoms, 3)

        row = row.to(dtype=torch.int64, device=self.device)
        col = col.to(dtype=torch.int64, device=self.device)

        row, col, distence = edge_index_1

        directed2undirected, undirected2directed = build_directed2undirected_gpu(row, col)
        batched_bond_graph = build_bond_graph_gpu(row, col, directed2undirected, distence)

        bond_bases_ag, bond_bases_bg, bond_vectors = self.bond_basis_expansion(
            center = x[row],
            neighbor = x[col],
            undirected2directed = undirected2directed,
        )              # [n_bond/2, num_radial]    #[n_bond, 3]

        if len(batched_bond_graph) != 0:
            batch_bond_vecs_i = torch.index_select(
                bond_vectors, 0, batched_bond_graph[:, 2]
            )
            batch_bond_vecs_j = torch.index_select(
                bond_vectors, 0, batched_bond_graph[:, 4]
            )
            #==========Fourier========
            angle_bases = self.angle_basis_expansion(batch_bond_vecs_i, batch_bond_vecs_j)

            batch_bond_graph = batched_bond_graph.new_zeros([batched_bond_graph.shape[0], 3])
            batch_bond_graph[:, 0] = batched_bond_graph[:, 0]
            batch_bond_graph[:, 1] = batched_bond_graph[:, 1]
            batch_bond_graph[:, 2] = batched_bond_graph[:, 3]
            batched_bond_graph = batch_bond_graph


        # Embed Bonds and Angles
        # bond_feas = self.bond_embedding(bond_bases_ag)
        bond_feas = self.bond_embedding(bond_bases_ag)   # linear: 31 -> 64
        bond_feas = self.bond_swish_layer(bond_feas)
        # bond_weights_ag = self.bond_weights_ag(bond_bases_ag)     # g.bond_bases_ag: torch.Size([10, 64])
        # bond_weights_bg = self.bond_weights_bg(bond_bases_bg)

        if len(angle_bases) != 0:
            angle_feas = self.angle_embedding(angle_bases)
            angle_feas = self.angle_swish_layer(angle_feas)

        start_epoch = tt.time()
        for i in range(0, self.n_layers):
            h, bond_feas = self._modules["e_block_%d" % i](h, bond_feas, edge_index_1, bond_vectors, batched_bond_graph, directed2undirected, undirected2directed, angle_feas, edge_attr=None)

        print(f"(forward_tttime)Epoch took {tt.time() - start_epoch:.4f} seconds.", flush=True)
        # Important, the bias of the last linear might be non-zero

        direct_bond_feas = torch.index_select(bond_feas, 0, directed2undirected)
        direct_bond_feas = self.edge_head(direct_bond_feas)
        direct_bond_feas *= bond_vectors
        x = aggregate(
            direct_bond_feas, row, average=True, num_owner=len(h)
        )

        # h = self.embedding_out(h)

        n_mask = node_mask.view(bs*n_nodes,)
        vel = torch.zeros(bs*n_nodes, 3, device=self.device, dtype=torch.float32)
        vel[n_mask.squeeze(-1) > 0] = x


        h_final = torch.zeros(bs*n_nodes, self.hidden_nf, device=self.device, dtype=torch.float32)
        h_final[n_mask.squeeze(-1) > 0] = h

        h = self.embedding_out(h_final)
        node_mask = node_mask.view(bs*n_nodes, 1)

        if n_mask is not None:
            h = h * node_mask
        return h, vel


class GNN(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, aggregation_method='sum', device='cpu',
                 act_fn=nn.SiLU(), n_layers=4, attention=False,
                 normalization_factor=1, out_node_nf=None):
        super(GNN, self).__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        ### Encoder
        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)
        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, GCL(
                self.hidden_nf, self.hidden_nf, self.hidden_nf,
                normalization_factor=normalization_factor,
                aggregation_method=aggregation_method,
                edges_in_d=in_edge_nf, act_fn=act_fn,
                attention=attention))
        self.to(self.device)

    def forward(self, h, edges, edge_attr=None, node_mask=None, edge_mask=None):
        # Edit Emiel: Remove velocity as input
        h = self.embedding(h)
        for i in range(0, self.n_layers):
            h, _ = self._modules["gcl_%d" % i](h, edges, edge_attr=edge_attr, node_mask=node_mask, edge_mask=edge_mask)
        h = self.embedding_out(h)

        # Important, the bias of the last linear might be non-zero
        if node_mask is not None:
            h = h * node_mask
        return h


class SinusoidsEmbeddingNew(nn.Module):
    def __init__(self, max_res=15., min_res=15. / 2000., div_factor=4):
        super().__init__()
        self.n_frequencies = int(math.log(max_res / min_res, div_factor)) + 1
        self.frequencies = 2 * math.pi * div_factor ** torch.arange(self.n_frequencies)/max_res
        self.dim = len(self.frequencies) * 2

    def forward(self, x):
        x = torch.sqrt(x + 1e-8)
        emb = x * self.frequencies[None, :].to(x.device)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb.detach()


def coord2diff(x, edge_index, norm_constant=1):
    row, col,_ = edge_index
    coord_diff = x[row] - x[col]
    radial = torch.sum((coord_diff) ** 2, 1).unsqueeze(1)
    norm = torch.sqrt(radial + 1e-8)
    coord_diff = coord_diff/(norm + norm_constant)
    return radial, coord_diff


def unsorted_segment_sum(data, segment_ids, num_segments, normalization_factor, aggregation_method: str):
    """Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`.
        Normalization: 'sum' or 'mean'.
    """
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)  # Init empty result tensor.
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, segment_ids, data)
    if aggregation_method == 'sum':
        result = result / normalization_factor

    if aggregation_method == 'mean':
        norm = data.new_zeros(result.shape)
        norm.scatter_add_(0, segment_ids, data.new_ones(data.shape))
        norm[norm == 0] = 1
        result = result / norm
    return result



def get_adj_matrix_cutoff(node_mask, x, cutoff, device):
    """
    高效版本：利用向量化运算计算所有 pairwise 距离，
    并筛选出小于 cutoff 的边，并返回对应的距离。
    
    Args:
        node_mask: [bs, n_nodes] 0/1 mask, 表示哪些节点有效
        x: [bs, n_nodes, 3] 节点坐标
        cutoff: float, 距离阈值
        device: torch.device

    Returns:
        rows: [n_edges] 边的起点索引
        cols: [n_edges] 边的终点索引
        dists: [n_edges] 对应的欧几里得距离
    """
    batch_size, n_nodes = node_mask.shape
    x = x.view(batch_size, n_nodes,3)
    rows, cols, dists = [], [], []
    num_now = 0

    for batch_idx in range(batch_size):
        # 有效节点
        real_nodes = torch.nonzero(node_mask[batch_idx], as_tuple=False).view(-1)  # [num_real]
        pos = x[batch_idx, real_nodes]  # [num_real, 3]
        num_real = pos.size(0)

        if num_real <= 1:
            num_now += num_real
            continue

        # -------- 向量化计算 pairwise 距离 -------- #
        diff = pos[:, None, :] - pos[None, :, :]     # [num_real, num_real, 3]
        dist = torch.norm(diff, dim=-1)              # [num_real, num_real]

        # 去掉对角线 (i==j)，再应用 cutoff
        mask = (dist < cutoff) & (~torch.eye(num_real, dtype=torch.bool, device=pos.device))

        # 拿到边索引
        src, dst = mask.nonzero(as_tuple=True)  # [n_edges]
        rows.append(src + num_now)
        cols.append(dst + num_now)
        dists.append(dist[src, dst])  # 对应距离

        # 累积偏移量
        num_now += num_real

    if rows:
        rows = torch.cat(rows).to(device)
        cols = torch.cat(cols).to(device)
        dists = torch.cat(dists).to(device)
    else:
        rows = torch.tensor([], dtype=torch.long, device=device)
        cols = torch.tensor([], dtype=torch.long, device=device)
        dists = torch.tensor([], dtype=torch.float, device=device)

    return [rows, cols, dists]



def build_directed2undirected_gpu(row, col):
    device = row.device
    # 保证 i <= j
    i, j = torch.min(row, col), torch.max(row, col)
    N_max = (row.max() + 1).item()
    edge_keys = i * N_max + j
    unique_keys, inverse_idx = torch.unique(edge_keys, return_inverse=True)
    directed2undirected = inverse_idx.to(dtype=torch.int64)  # (num_edges,)

    # === 优化部分 ===
    # 先按 undirected idx 排序
    sorted_idx = torch.argsort(directed2undirected)
    undirected2directed_tensor = sorted_idx.view(-1, 2)  # [num_undirected, 2]

    # 每组取最小值
    min_values_tensor = torch.min(undirected2directed_tensor, dim=1).values  # [num_undirected]

    return directed2undirected, min_values_tensor









def build_bond_graph_gpu(row, col, directed2undirected, dist):
    """
    构造 bond graph: [center, U1, E1, U2, E2]
    保持 row 的原始输入顺序，同时过滤掉 dist < 3 的边。

    Args:
        row: [n_edges] 有向边起点
        col: [n_edges] 有向边终点
        directed2undirected: [n_edges] 每条有向边对应的无向边 ID
        dist: [n_edges] 每条有向边的距离

    Returns:
        bond_graph: [Nb, 5], 每一行是 [center, U1, E1, U2, E2]
    """
    device = row.device
    Ne = row.size(0)

    # -------- Step 1: 过滤掉 dist < 3 的边 -------- #
    valid_mask = dist <= 3
    if valid_mask.sum() == 0:
        return torch.empty((0, 5), dtype=row.dtype, device=device)

    row = row[valid_mask]
    directed2undirected = directed2undirected[valid_mask]
    # 所有有效边在原始边列表中的索引取出来
    edge_id = torch.arange(len(valid_mask), device=device)[valid_mask]

    # 统计每个中心的边数
    unique_row, inverse_idx, counts = torch.unique_consecutive(row, return_inverse=True, return_counts=True)
    # offsets = torch.cumsum(torch.cat([torch.tensor([0], device=device), counts[:-1]]), dim=0)

    # -------- Step 1: 去掉 count < 2 的组 --------
    mask = counts >= 2
    valid_counts = counts[mask]
    valid_rows = unique_row[mask]

    # -------- Step 2: 构造每条边所属的 group 索引 --------
    group_idx = torch.repeat_interleave(torch.arange(len(valid_counts), device='cuda:0'), valid_counts)

    # -------- Step 3: 拼接所有有效边 --------
    edges_split = torch.split(edge_id, counts.tolist())
    u_split = torch.split(directed2undirected, counts.tolist())
    edges_split = [edges_split[i] for i in range(len(edges_split)) if mask[i]]
    u_split = [u_split[i] for i in range(len(u_split)) if mask[i]]
    edges_all = torch.cat(edges_split)
    u_all = torch.cat(u_split)

    # -------- Step 4: 构造笛卡尔积 --------
    E1 = edges_all.unsqueeze(1).expand(-1, edges_all.numel())  # [N,N]
    E2 = edges_all.unsqueeze(0).expand(edges_all.numel(), -1) # [N,N]
    U1 = u_all.unsqueeze(1).expand(-1, u_all.numel())
    U2 = u_all.unsqueeze(0).expand(u_all.numel(), -1)
    G1 = group_idx.unsqueeze(1).expand(-1, group_idx.numel())
    G2 = group_idx.unsqueeze(0).expand(group_idx.numel(), -1)

    # -------- Step 5: 同组 & 去掉对角线 --------
    mask_pair = (G1 == G2) & (E1 != E2)

    E1 = E1[mask_pair]
    E2 = E2[mask_pair]
    U1 = U1[mask_pair]
    U2 = U2[mask_pair]
    rows = valid_rows[G1[mask_pair]]

    # -------- Step 6: 拼接最终 UE --------
    UE = torch.stack([rows, U1, E1, U2, E2], dim=1)

    # -------- Step 7: 排序（可选） --------
    bond_graph = UE[torch.argsort(UE[:,1], stable=True)]

    return bond_graph


def aggregate(data: Tensor, owners: Tensor, average=True, num_owner=None) -> Tensor:
    """Aggregate rows in data by specifying the owners.

    Args:
        data (Tensor): data tensor to aggregate [n_row, feature_dim]
        owners (Tensor): specify the owner of each row [n_row, 1]
        average (bool): if True, average the rows, if False, sum the rows.
            Default = True
        num_owner (int, optional): the number of owners, this is needed if the
            max idx of owner is not presented in owners tensor
            Default = None

    Returns:
        output (Tensor): [num_owner, feature_dim]
    """
    bin_count = torch.bincount(owners)
    bin_count = bin_count.where(bin_count != 0, bin_count.new_ones(1))

    # If there exist 5 owners, but only the first 4 appear in the owners tensor,
    # we would like the output to have shape [5, fea_dim] with the last row = 0
    # So, we need to optionally add the fifth owner as a row with zero in the output
    if (num_owner is not None) and (bin_count.shape[0] != num_owner):
        difference = num_owner - bin_count.shape[0]
        bin_count = torch.cat([bin_count, bin_count.new_ones(difference)])

    # make sure this operation is done on the same device of data and owners
    output = data.new_zeros([bin_count.shape[0], data.shape[1]])
    output = output.index_add_(0, owners, data)
    if average:
        output = (output.T / bin_count).T
    return output

