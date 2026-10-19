# Rdkit import should be first, do not move it
try:
    from rdkit import Chem
except ModuleNotFoundError:
    pass
import utils
import argparse
from qm9 import dataset
from qm9.models import get_model
import os
from equivariant_diffusion.utils import assert_mean_zero_with_mask, remove_mean_with_mask,\
    assert_correctly_masked
import torch
import time
import pickle
from configs.datasets_config import get_dataset_info
from os.path import join
from qm9.sampling import sample
from qm9.analyze import analyze_stability_for_molecules, analyze_node_distribution
from qm9.utils import prepare_context, compute_mean_mad
from qm9 import visualizer as qm9_visualizer
import qm9.losses as losses

# === JSD 新增：数学和统计包 ===
import numpy as np
from scipy.spatial.distance import jensenshannon
# ==============================

try:
    from qm9 import rdkit_functions
except ModuleNotFoundError:
    print('Not importing rdkit functions.')


# === JSD 新增：提取和计算核心函数 ===
def get_angles_from_tensor(x, node_mask):
    """从批次坐标张量中提取所有合法的键角 (阈值 0.5 - 1.65 埃)"""
    batch_angles = []
    x_np = x.detach().cpu().numpy()
    mask_np = node_mask.detach().cpu().numpy()

    for i in range(x_np.shape[0]):
        n_atoms = int(mask_np[i].sum())
        if n_atoms < 3: continue
        
        pos = x_np[i][:n_atoms]
        # 计算距离矩阵并判定成键
        dist_matrix = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        adj = (dist_matrix < 1.65) & (dist_matrix > 0.5)
        np.fill_diagonal(adj, False)
        
        for i_center in range(n_atoms):
            neighbors = np.where(adj[i_center])[0]
            if len(neighbors) < 2: continue
            
            for idx_a in range(len(neighbors)):
                for idx_b in range(idx_a + 1, len(neighbors)):
                    j, k = neighbors[idx_a], neighbors[idx_b]
                    v1 = pos[j] - pos[i_center]
                    v2 = pos[k] - pos[i_center]
                    
                    cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
                    batch_angles.append(angle)
                    
    return batch_angles

def compute_jsd(real_angles, gen_angles):
    """计算真实角度和生成角度分布的 JS 散度"""
    if len(real_angles) == 0 or len(gen_angles) == 0:
        return float('nan')
    bins = np.linspace(0, 180, 101)
    p_real, _ = np.histogram(real_angles, bins=bins, density=True)
    p_gen, _ = np.histogram(gen_angles, bins=bins, density=True)
    
    # 增加微小偏移防止除零错误
    p_real = (p_real + 1e-10) / (p_real.sum() + 1e-10)
    p_gen = (p_gen + 1e-10) / (p_gen.sum() + 1e-10)
    
    return jensenshannon(p_real, p_gen) ** 2

def collect_real_angles(loader, device, dtype):
    """遍历测试集，收集真实的物理键角基准分布"""
    print("\nCollecting real angles from Test Set for JSD calculation...", flush=True)
    all_real_angles = []
    for data in loader:
        x = data['positions'].to(device, dtype)
        node_mask = data['atom_mask'].to(device, dtype).unsqueeze(2)
        x = remove_mean_with_mask(x, node_mask) # 必须去中心化，保持数据预处理一致
        angles = get_angles_from_tensor(x, node_mask)
        all_real_angles.extend(angles)
    print(f"Collected {len(all_real_angles)} real angles.", flush=True)
    return all_real_angles
# ==============================


def check_mask_correct(variables, node_mask):
    for variable in variables:
        assert_correctly_masked(variable, node_mask)


def analyze_and_save(args, eval_args, device, generative_model,
                     nodes_dist, prop_dist, dataset_info, n_samples=10,
                     batch_size=10, save_to_xyz=False):
    batch_size = min(batch_size, n_samples)
    assert n_samples % batch_size == 0
    molecules = {'one_hot': [], 'x': [], 'node_mask': []}
    start_time = time.time()
    
    # === JSD 新增：初始化生成角度的收集列表 ===
    all_gen_angles = []
    # ==========================================

    for i in range(int(n_samples/batch_size)):
        nodesxsample = nodes_dist.sample(batch_size)
        one_hot, charges, x, node_mask = sample(
            args, device, generative_model, dataset_info, prop_dist=prop_dist, nodesxsample=nodesxsample)

        # === JSD 新增：实时提取采样批次中的键角 ===
        batch_angles = get_angles_from_tensor(x, node_mask)
        all_gen_angles.extend(batch_angles)
        # ==========================================

        molecules['one_hot'].append(one_hot.detach().cpu())
        molecules['x'].append(x.detach().cpu())
        molecules['node_mask'].append(node_mask.detach().cpu())

        current_num_samples = (i+1) * batch_size
        secs_per_sample = (time.time() - start_time) / current_num_samples
        print('\t %d/%d Molecules generated at %.2f secs/sample' % (
            current_num_samples, n_samples, secs_per_sample), flush=True)

        if save_to_xyz:
            id_from = i * batch_size
            qm9_visualizer.save_xyz_file(
                join(eval_args.model_path, 'eval/analyzed_molecules/'),
                one_hot, charges, x, dataset_info, id_from, name='molecule',
                node_mask=node_mask)

    molecules = {key: torch.cat(molecules[key], dim=0) for key in molecules}
    stability_dict, rdkit_metrics = analyze_stability_for_molecules(
        molecules, dataset_info)

    # === JSD 修改：多返回一个 all_gen_angles ===
    return stability_dict, rdkit_metrics, all_gen_angles
    # ==========================================


def test(args, flow_dp, nodes_dist, device, dtype, loader, partition='Test', num_passes=1):
    flow_dp.eval()
    nll_epoch = 0
    n_samples = 0
    for pass_number in range(num_passes):
        with torch.no_grad():
            for i, data in enumerate(loader):
                # Get data
                x = data['positions'].to(device, dtype)
                node_mask = data['atom_mask'].to(device, dtype).unsqueeze(2)
                edge_mask = data['edge_mask'].to(device, dtype)
                one_hot = data['one_hot'].to(device, dtype)
                charges = (data['charges'] if args.include_charges else torch.zeros(0)).to(device, dtype)

                batch_size = x.size(0)

                x = remove_mean_with_mask(x, node_mask)
                check_mask_correct([x, one_hot], node_mask)
                assert_mean_zero_with_mask(x, node_mask)

                h = {'categorical': one_hot, 'integer': charges}

                if len(args.conditioning) > 0:
                    context = prepare_context(args.conditioning, data).to(device, dtype)
                    assert_correctly_masked(context, node_mask)
                else:
                    context = None

                # transform batch through flow
                nll, _, _ = losses.compute_loss_and_nll(args, flow_dp, nodes_dist, x, h, node_mask,
                                                        edge_mask, context)
                # standard nll from forward KL

                nll_epoch += nll.item() * batch_size
                n_samples += batch_size
                if i % args.n_report_steps == 0:
                    print(f"\r {partition} NLL \t, iter: {i}/{len(loader)}, "
                          f"NLL: {nll_epoch/n_samples:.2f}", flush=True)

    return nll_epoch/n_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default="outputs/edm_1",
                        help='Specify model path')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Specify model path')
    parser.add_argument('--batch_size_gen', type=int, default=100,
                        help='Specify model path')
    parser.add_argument('--save_to_xyz', type=eval, default=False,
                        help='Should save samples to xyz files.')

    eval_args, unparsed_args = parser.parse_known_args()

    assert eval_args.model_path is not None

    with open(join(eval_args.model_path, 'args.pickle'), 'rb') as f:
        args = pickle.load(f)

    # CAREFUL with this -->
    if not hasattr(args, 'normalization_factor'):
        args.normalization_factor = 1
    if not hasattr(args, 'aggregation_method'):
        args.aggregation_method = 'sum'

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if args.cuda else "cpu")
    args.device = device
    dtype = torch.float32
    utils.create_folders(args)
    print(args)

    # Retrieve QM9 dataloaders
    dataloaders, charge_scale = dataset.retrieve_dataloaders(args)

    dataset_info = get_dataset_info(args.dataset, args.remove_h)

    # Load model
    generative_model, nodes_dist, prop_dist = get_model(args, device, dataset_info, dataloaders['train'])
    if prop_dist is not None:
        property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset)
        prop_dist.set_normalizer(property_norms)
    generative_model.to(device)

    fn = 'generative_model_ema.npy' if args.ema_decay > 0 else 'generative_model.npy'
    flow_state_dict = torch.load(join(eval_args.model_path, fn), map_location=device)
    generative_model.load_state_dict(flow_state_dict)

    # Analyze stability, validity, uniqueness and novelty
    # === JSD 修改：接收生成的角度数组 gen_angles ===
    stability_dict, rdkit_metrics, gen_angles = analyze_and_save(
        args, eval_args, device, generative_model, nodes_dist,
        prop_dist, dataset_info, n_samples=eval_args.n_samples,
        batch_size=eval_args.batch_size_gen, save_to_xyz=eval_args.save_to_xyz)
    print(stability_dict)
    print(f"Collected {len(gen_angles)} generated angles from {eval_args.n_samples} samples.")

    # === JSD 新增：计算真实角度并输出散度 ===
    real_angles = collect_real_angles(dataloaders['test'], device, dtype)
    jsd_angle = compute_jsd(real_angles, gen_angles)
    print(f"\n=====================================")
    print(f" JSD (Bond Angle): {jsd_angle:.6f}")
    print(f"=====================================\n")
    # ==========================================

    if rdkit_metrics is not None:
        rdkit_metrics = rdkit_metrics[0]
        print("Validity %.4f, Uniqueness: %.4f, Novelty: %.4f" % (rdkit_metrics[0], rdkit_metrics[1], rdkit_metrics[2]), flush=True)
    else:
        print("Install rdkit roolkit to obtain Validity, Uniqueness, Novelty")

    # In GEOM-Drugs the validation partition is named 'val', not 'valid'.
    if args.dataset == 'geom':
        val_name = 'val'
        num_passes = 1
    else:
        val_name = 'valid'
        num_passes = 5

    # === 修改开始 ===
    # === 新增 1：在跑测试前，清理旧的临时文件，确保数据干净 ===
    if os.path.exists("decomp_metrics_temp.csv"):
        os.remove("decomp_metrics_temp.csv")
    # =======================================================

    # Evaluate negative log-likelihood for the validation and test partitions
    val_nll = test(args, generative_model, nodes_dist, device, dtype,
                   dataloaders[val_name],
                   partition='Val')
    print(f'Final val nll {val_nll}')
    test_nll = test(args, generative_model, nodes_dist, device, dtype,
                    dataloaders['test'],
                    partition='Test', num_passes=num_passes)
    print(f'Final test nll {test_nll}')

    print(f'Overview: val nll {val_nll} test nll {test_nll}', stability_dict)
    with open(join(eval_args.model_path, 'eval_log.txt'), 'w') as f:
        print(f'Overview: val nll {val_nll} test nll {test_nll}',
              stability_dict,
              file=f)

    # === 新增 2：测试结束后，自动计算并输出分解误差的平均值 ===
    if os.path.exists("decomp_metrics_temp.csv"):
        tots, rads, tans = [], [], []
        with open("decomp_metrics_temp.csv", "r") as f:
            for line in f:
                try:
                    t, r, a = map(float, line.strip().split(','))
                    tots.append(t)
                    rads.append(r)
                    tans.append(a)
                except Exception:
                    continue
                    
        if len(tots) > 0:
            mean_tot = sum(tots) / len(tots)
            mean_rad = sum(rads) / len(rads)
            mean_tan = sum(tans) / len(tans)
            
            # 在终端打印出漂亮的总结表格
            print("\n" + "="*50)
            print("  Score Error Decomposition (Averaged over Test Set)")
            print("="*50)
            print(f"  Mean Total MSE          : {mean_tot:.4f}")
            print(f"  Mean Radial (Bond) MSE  : {mean_rad:.4f}")
            print(f"  Mean Tangential (Angle) : {mean_tan:.4f}")
            print("="*50 + "\n")
            
            # 追加写入到你的模型评估日志文件中，方便以后查阅
            with open(join(eval_args.model_path, 'eval_log.txt'), 'a') as f:
                f.write("\n=== Score Error Decomposition ===\n")
                f.write(f"Mean Total MSE          : {mean_tot:.4f}\n")
                f.write(f"Mean Radial (Bond) MSE  : {mean_rad:.4f}\n")
                f.write(f"Mean Tangential (Angle) : {mean_tan:.4f}\n")
                
        # 阅后即焚：计算完毕后删除临时文件
        os.remove("decomp_metrics_temp.csv")
    # =======================================================

    # === JSD 修改：将散度结果追加记录到日志文件 ===
    print(f'Overview: val nll {val_nll} test nll {test_nll}', stability_dict)
    with open(join(eval_args.model_path, 'eval_log.txt'), 'w') as f:
        print(f'Overview: val nll {val_nll} test nll {test_nll}',
              stability_dict,
              file=f)
        print(f'JSD (Bond Angle): {jsd_angle:.6f}', file=f)
    # ==========================================


if __name__ == "__main__":
    main()



# # Rdkit import should be first, do not move it
# try:
#     from rdkit import Chem
# except ModuleNotFoundError:
#     pass
# import utils
# import argparse
# from qm9 import dataset
# from qm9.models import get_model
# import os
# from equivariant_diffusion.utils import assert_mean_zero_with_mask, remove_mean_with_mask,\
#     assert_correctly_masked
# import torch
# import time
# import pickle
# from configs.datasets_config import get_dataset_info
# from os.path import join
# from qm9.sampling import sample
# from qm9.analyze import analyze_stability_for_molecules, analyze_node_distribution
# from qm9.utils import prepare_context, compute_mean_mad
# from qm9 import visualizer as qm9_visualizer
# import qm9.losses as losses

# try:
#     from qm9 import rdkit_functions
# except ModuleNotFoundError:
#     print('Not importing rdkit functions.')


# def check_mask_correct(variables, node_mask):
#     for variable in variables:
#         assert_correctly_masked(variable, node_mask)

# import time
# import torch
# import numpy as np
# from rdkit import Chem
# from rdkit.Chem import AllChem, rdForceFieldHelpers

# def get_rdkit_mol(positions, atom_types, dataset_info):
#     """
#     修复后的分子转换函数：支持字符串符号和原子序数，并包含错误处理
#     """
#     n_atoms = positions.shape[0]
#     atom_decoder = dataset_info['atom_decoder']
    
#     mol = Chem.RWMol()
#     for i in range(n_atoms):
#         # 修复 'H' 报错：判断 decoder 里的内容
#         raw_atom = atom_decoder[atom_types[i].argmax().item()]
#         try:
#             # 如果是 'H', 'C' 这种字符串，直接传入
#             atom = Chem.Atom(raw_atom)
#         except:
#             # 如果是 1, 6 这种数字，转为 int 传入
#             atom = Chem.Atom(int(raw_atom))
#         mol.AddAtom(atom)
    
#     conf = Chem.Conformer(n_atoms)
#     for i in range(n_atoms):
#         conf.SetAtomPosition(i, positions[i].cpu().double().numpy())
#     mol.AddConformer(conf)
    
#     try:
#         # 尝试根据坐标建立化学键（计算能量必须先连键）
#         mol = mol.GetMol()
#         Chem.rdmolops.DetermineConnectivity(mol)
#         return mol
#     except Exception:
#         # 如果分子坐标太乱（比如全在0点），连键会失败，返回 None
#         return None

# def analyze_and_save(args, eval_args, device, generative_model,
#                      nodes_dist, prop_dist, dataset_info, n_samples=10,
#                      batch_size=10, save_to_xyz=False):
#     batch_size = min(batch_size, n_samples)
#     assert n_samples % batch_size == 0
    
#     # --- 1. 初始化存储字典（修复 UnboundLocalError 的关键） ---
#     molecules = {'one_hot': [], 'x': [], 'node_mask': []}
    
#     # 初始化物理指标统计
#     stats = {
#         'n_total': 0,
#         'no_clash_07': 0,
#         'no_clash_10': 0,
#         'no_clash_12': 0,
#         'energies': []
#     }
    
#     start_time = time.time()
#     n_iters = int(n_samples / batch_size)
#     for i in range(int(n_samples/batch_size)):
#         nodesxsample = nodes_dist.sample(batch_size)
#         one_hot, charges, x, node_mask = sample(
#             args, device, generative_model, dataset_info, prop_dist=prop_dist, nodesxsample=nodesxsample)
        
#         # # --- 形状确认代码 ---
#         # print(f"DEBUG - x shape: {x.shape}")              # 预期: (batch_size, n_nodes, 3)
#         # print(f"DEBUG - one_hot shape: {one_hot.shape}")  # 预期: (batch_size, n_nodes, n_types)
#         # print(f"DEBUG - node_mask shape: {node_mask.shape}") # 预期: (batch_size, n_nodes, 1)
#         # if charges is not None:
#         #     print(f"DEBUG - charges shape: {charges.shape}") # 预期: (batch_size, n_nodes, 1)
#         # raise RuntimeError("Shape confirmation complete. Remove this line to continue execution.")

#         # --- 2. 计算不同阈值的碰撞率 ---
#         dist = torch.cdist(x, x, p=2)
#         # 掩码逻辑：只看真实的原子，排除自己
#         adj_mask = node_mask @ node_mask.transpose(1, 2)
#         identity = torch.eye(x.size(1), device=x.device).unsqueeze(0)
#         valid_mask = adj_mask * (1 - identity)
#         # 将无效位置设为 10.0 埃
#         masked_dist = dist * valid_mask + (1 - valid_mask) * 10.0
        
#         stats['no_clash_07'] += (~(masked_dist < 0.7).any(dim=-1).any(dim=-1)).sum().item()
#         stats['no_clash_10'] += (~(masked_dist < 1.0).any(dim=-1).any(dim=-1)).sum().item()
#         stats['no_clash_12'] += (~(masked_dist < 1.2).any(dim=-1).any(dim=-1)).sum().item()
#         stats['n_total'] += batch_size

#         # --- 3. 计算 VdW 能量 (使用 RDKit) ---
#         for j in range(batch_size):
#             mask = node_mask[j].squeeze().bool()
#             # 只有原子数大于 1 的分子才计算能量
#             if mask.sum() > 1:
#                 mol = get_rdkit_mol(x[j][mask], one_hot[j][mask], dataset_info)
#                 if mol:
#                     try:
#                         # 使用 UFF 力场计算势能
#                         ff = rdForceFieldHelpers.UFFGetMoleculeForceField(mol)
#                         if ff:
#                             e = ff.CalcEnergy()
#                             # 过滤掉数值异常的超大能量值（通常是严重碰撞导致的）
#                             if e < 1e6:
#                                 stats['energies'].append(e)
#                     except:
#                         continue

#         # 保存结果用于后续稳定性分析
#         molecules['one_hot'].append(one_hot.detach().cpu())
#         molecules['x'].append(x.detach().cpu())
#         molecules['node_mask'].append(node_mask.detach().cpu())
        
#         print(f"Batch {i+1}/{n_iters} processed. "
#               f"Current Avg No-clash (1.0A): {stats['no_clash_10']/stats['n_total']:.2%}")

#         # # --------------------
#         # # --------------------

#         molecules['one_hot'].append(one_hot.detach().cpu())
#         molecules['x'].append(x.detach().cpu())
#         molecules['node_mask'].append(node_mask.detach().cpu())

#         current_num_samples = (i+1) * batch_size
#         secs_per_sample = (time.time() - start_time) / current_num_samples
#         print('\t %d/%d Molecules generated at %.2f secs/sample' % (
#             current_num_samples, n_samples, secs_per_sample))

#         if save_to_xyz:
#             id_from = i * batch_size
#             qm9_visualizer.save_xyz_file(
#                 join(eval_args.model_path, 'eval/analyzed_molecules/'),
#                 one_hot, charges, x, dataset_info, id_from, name='molecule',
#                 node_mask=node_mask)

#     # --- 4. 打印最终结果 ---
#     print("\n" + "="*40)
#     print(f"FINAL REBUTTAL METRICS ({stats['n_total']} samples)")
#     print(f"No-clash Rate (0.7A): {stats['no_clash_07']/stats['n_total']:.2%}")
#     print(f"No-clash Rate (1.0A): {stats['no_clash_10']/stats['n_total']:.2%}")
#     print(f"No-clash Rate (1.2A): {stats['no_clash_12']/stats['n_total']:.2%}")
    
#     if len(stats['energies']) > 0:
#         avg_e = np.mean(stats['energies'])
#         median_e = np.median(stats['energies'])
#         print(f"Avg VdW Energy (UFF): {avg_e:.2f} kcal/mol")
#         print(f"Median VdW Energy: {median_e:.2f} kcal/mol")
#     else:
#         print("VdW Energy: N/A (No valid molecules)")
#     print("="*40 + "\n")


#     molecules = {key: torch.cat(molecules[key], dim=0) for key in molecules}
#     stability_dict, rdkit_metrics = analyze_stability_for_molecules(
#         molecules, dataset_info)

#     return stability_dict, rdkit_metrics


# def test(args, flow_dp, nodes_dist, device, dtype, loader, partition='Test', num_passes=1):
#     flow_dp.eval()
#     nll_epoch = 0
#     n_samples = 0
#     for pass_number in range(num_passes):
#         with torch.no_grad():
#             for i, data in enumerate(loader):
#                 # Get data
#                 x = data['positions'].to(device, dtype)
#                 node_mask = data['atom_mask'].to(device, dtype).unsqueeze(2)
#                 edge_mask = data['edge_mask'].to(device, dtype)
#                 one_hot = data['one_hot'].to(device, dtype)
#                 charges = (data['charges'] if args.include_charges else torch.zeros(0)).to(device, dtype)

#                 batch_size = x.size(0)

#                 x = remove_mean_with_mask(x, node_mask)
#                 check_mask_correct([x, one_hot], node_mask)
#                 assert_mean_zero_with_mask(x, node_mask)

#                 h = {'categorical': one_hot, 'integer': charges}

#                 if len(args.conditioning) > 0:
#                     context = prepare_context(args.conditioning, data).to(device, dtype)
#                     assert_correctly_masked(context, node_mask)
#                 else:
#                     context = None

#                 # transform batch through flow
#                 nll, _, _ = losses.compute_loss_and_nll(args, flow_dp, nodes_dist, x, h, node_mask,
#                                                         edge_mask, context)
#                 # standard nll from forward KL

#                 nll_epoch += nll.item() * batch_size
#                 n_samples += batch_size
#                 if i % args.n_report_steps == 0:
#                     print(f"\r {partition} NLL \t, iter: {i}/{len(loader)}, "
#                           f"NLL: {nll_epoch/n_samples:.2f}")

#     return nll_epoch/n_samples


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--model_path', type=str, default="outputs/edm_1",
#                         help='Specify model path')
#     parser.add_argument('--n_samples', type=int, default=100,
#                         help='Specify model path')
#     parser.add_argument('--batch_size_gen', type=int, default=100,
#                         help='Specify model path')
#     parser.add_argument('--save_to_xyz', type=eval, default=False,
#                         help='Should save samples to xyz files.')

#     eval_args, unparsed_args = parser.parse_known_args()

#     assert eval_args.model_path is not None

#     with open(join(eval_args.model_path, 'args.pickle'), 'rb') as f:
#         args = pickle.load(f)

#     # CAREFUL with this -->
#     if not hasattr(args, 'normalization_factor'):
#         args.normalization_factor = 1
#     if not hasattr(args, 'aggregation_method'):
#         args.aggregation_method = 'sum'

#     args.cuda = not args.no_cuda and torch.cuda.is_available()
#     device = torch.device("cuda" if args.cuda else "cpu")
#     args.device = device
#     dtype = torch.float32
#     utils.create_folders(args)
#     print(args)

#     # Retrieve QM9 dataloaders
#     dataloaders, charge_scale = dataset.retrieve_dataloaders(args)

#     dataset_info = get_dataset_info(args.dataset, args.remove_h)

#     # Load model
#     generative_model, nodes_dist, prop_dist = get_model(args, device, dataset_info, dataloaders['train'])
#     if prop_dist is not None:
#         property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset)
#         prop_dist.set_normalizer(property_norms)
#     generative_model.to(device)

#     fn = 'generative_model_ema.npy' if args.ema_decay > 0 else 'generative_model.npy'
#     flow_state_dict = torch.load(join(eval_args.model_path, fn), map_location=device)
#     generative_model.load_state_dict(flow_state_dict)

#     # Analyze stability, validity, uniqueness and novelty
#     stability_dict, rdkit_metrics = analyze_and_save(
#         args, eval_args, device, generative_model, nodes_dist,
#         prop_dist, dataset_info, n_samples=eval_args.n_samples,
#         batch_size=eval_args.batch_size_gen, save_to_xyz=eval_args.save_to_xyz)
#     print(stability_dict)

#     if rdkit_metrics is not None:
#         rdkit_metrics = rdkit_metrics[0]
#         print("Validity %.4f, Uniqueness: %.4f, Novelty: %.4f" % (rdkit_metrics[0], rdkit_metrics[1], rdkit_metrics[2]))
#     else:
#         print("Install rdkit roolkit to obtain Validity, Uniqueness, Novelty")

#     # In GEOM-Drugs the validation partition is named 'val', not 'valid'.
#     if args.dataset == 'geom':
#         val_name = 'val'
#         num_passes = 1
#     else:
#         val_name = 'valid'
#         num_passes = 5

#     # Evaluate negative log-likelihood for the validation and test partitions
#     val_nll = test(args, generative_model, nodes_dist, device, dtype,
#                    dataloaders[val_name],
#                    partition='Val')
#     print(f'Final val nll {val_nll}')
#     test_nll = test(args, generative_model, nodes_dist, device, dtype,
#                     dataloaders['test'],
#                     partition='Test', num_passes=num_passes)
#     print(f'Final test nll {test_nll}')

#     print(f'Overview: val nll {val_nll} test nll {test_nll}', stability_dict)
#     with open(join(eval_args.model_path, 'eval_log.txt'), 'w') as f:
#         print(f'Overview: val nll {val_nll} test nll {test_nll}',
#               stability_dict,
#               file=f)


# if __name__ == "__main__":
#     main()
