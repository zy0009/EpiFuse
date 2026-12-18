"""Residue feature and graph builder retained from the training preprocessing.

The legacy 105D feature definition and quaternion ordering are preserved.
Use the repository-level prepare_data.py entry point for PLM-free processing.
"""
import math
import warnings
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch
import torch.nn.functional as F
from Bio.PDB import PDBParser
from scipy.spatial.transform import Rotation as R
from torch_geometric.data import Data

class ResidueGraphBuilder:
    """Builds multi-relational residue graphs from PDB structures with full RAAD features"""
    
    def __init__(
        self,
        k_nn=10,
        spatial_cutoff=8.0,
        sequential_cutoffs=[1, 2],
        include_local_frame=True,
        chain_aware_backbone_angles=False,
    ):
        self.k_nn = k_nn
        self.spatial_cutoff = spatial_cutoff
        self.sequential_cutoffs = sequential_cutoffs
        self.include_local_frame = bool(include_local_frame)
        self.chain_aware_backbone_angles = bool(chain_aware_backbone_angles)
        self.node_feature_dim = 105 if self.include_local_frame else 96
        self.parser = PDBParser(QUIET=True)
        
        # RBF parameters
        self.rbf_centers = torch.linspace(0, 20, 16)
        self.rbf_width = 1.0

    def extract_residues(self, pdb_path):
        """Extract residue information from PDB file"""
        structure = self.parser.get_structure("pdb", pdb_path)
        residues = []
        
        for model in structure:
            for chain in model:
                for residue in chain:
                    # Skip heterogens and water
                    if residue.id[0] != ' ':
                        continue
                    
                    # Get CA atom position
                    if 'CA' in residue:
                        ca_coord = residue['CA'].get_coord()
                    else:
                        # Skip residues without CA
                        continue
                    
                    residues.append({
                        'resname': residue.resname,
                        'chain_id': chain.id,
                        'res_id': residue.id[1],
                        'icode': str(residue.id[2]).strip(),
                        'residue_id': residue.id,
                        'ca_coord': ca_coord,
                        'residue_obj': residue
                    })
        
        return residues

    def compute_rbf(self, distances):
        """Compute radial basis function encoding"""
        if isinstance(distances, (int, float)):
            distances = torch.tensor([distances], dtype=torch.float)
        elif not isinstance(distances, torch.Tensor):
            distances = torch.tensor(distances, dtype=torch.float)
        
        # Expand distances to match RBF centers
        if distances.dim() == 0:
            distances = distances.unsqueeze(0)
        
        rbf = torch.exp(-0.5 * ((distances.unsqueeze(-1) - self.rbf_centers) / self.rbf_width) ** 2)
        return rbf.squeeze(0) if rbf.shape[0] == 1 else rbf

    def compute_positional_encoding(self, position, max_len=1000):
        """Compute sinusoidal positional encoding"""
        pe = torch.zeros(16)
        position = torch.tensor([position], dtype=torch.float)
        
        div_term = torch.exp(torch.arange(0, 16, 2).float() * 
                           -(math.log(10000.0) / 16))
        
        pe[0::2] = torch.sin(position * div_term)
        pe[1::2] = torch.cos(position * div_term)
        return pe

    def compute_local_coordinate_frame(self, ca_coord, c_coord, n_coord):
        """Compute local coordinate frame Q_i from CA, C, N atoms"""
        ca = torch.tensor(ca_coord, dtype=torch.float)
        c = torch.tensor(c_coord, dtype=torch.float)
        n = torch.tensor(n_coord, dtype=torch.float)
        
        # Create coordinate frame
        v1 = c - ca  # CA -> C
        v2 = n - ca  # CA -> N
        
        # Gram-Schmidt orthogonalization
        u1 = F.normalize(v1, dim=0)
        u2_temp = v2 - torch.dot(v2, u1) * u1
        u2 = F.normalize(u2_temp, dim=0)
        u3 = torch.cross(u1, u2)
        
        Q = torch.stack([u1, u2, u3], dim=1)  # 3x3 matrix
        return Q

    def compute_dihedral_angles(self, residue, prev_residue=None, next_residue=None):
        """Compute 6 backbone angles: phi, psi, omega, alpha, beta, gamma"""
        angles = torch.zeros(6)
        
        try:
            # Current residue atoms
            n_curr = torch.tensor(residue['N'], dtype=torch.float)
            ca_curr = torch.tensor(residue['CA'], dtype=torch.float)
            c_curr = torch.tensor(residue['C'], dtype=torch.float)
            
            # Phi angle (previous C - current N - current CA - current C)
            if prev_residue is not None and 'C' in prev_residue:
                c_prev = torch.tensor(prev_residue['C'], dtype=torch.float)
                phi = self.compute_dihedral(c_prev, n_curr, ca_curr, c_curr)
                angles[0] = phi
            
            # Psi angle (current N - current CA - current C - next N)
            if next_residue is not None and 'N' in next_residue:
                n_next = torch.tensor(next_residue['N'], dtype=torch.float)
                psi = self.compute_dihedral(n_curr, ca_curr, c_curr, n_next)
                angles[1] = psi
            
            # Omega angle (previous CA - previous C - current N - current CA)
            if prev_residue is not None and 'CA' in prev_residue and 'C' in prev_residue:
                ca_prev = torch.tensor(prev_residue['CA'], dtype=torch.float)
                c_prev = torch.tensor(prev_residue['C'], dtype=torch.float)
                omega = self.compute_dihedral(ca_prev, c_prev, n_curr, ca_curr)
                angles[2] = omega
            
            # Bond angles alpha, beta, gamma
            if 'O' in residue:
                o_curr = torch.tensor(residue['O'], dtype=torch.float)
                # Alpha: N-CA-C angle
                alpha = self.compute_bond_angle(n_curr, ca_curr, c_curr)
                angles[3] = alpha
                
                # Beta: CA-C-O angle  
                beta = self.compute_bond_angle(ca_curr, c_curr, o_curr)
                angles[4] = beta
                
                # Gamma: C-CA-N angle
                gamma = self.compute_bond_angle(c_curr, ca_curr, n_curr)
                angles[5] = gamma
                
        except Exception as e:
            print(f"Warning: Could not compute all angles: {e}")
        
        return angles

    def compute_dihedral(self, p1, p2, p3, p4):
        """Compute dihedral angle between 4 points"""
        v1 = p2 - p1
        v2 = p3 - p2  
        v3 = p4 - p3
        
        n1 = torch.cross(v1, v2)
        n2 = torch.cross(v2, v3)
        
        n1 = F.normalize(n1, dim=0)
        n2 = F.normalize(n2, dim=0)
        
        cos_angle = torch.clamp(torch.dot(n1, n2), -1, 1)
        angle = torch.acos(cos_angle)
        
        # Check sign
        if torch.dot(torch.cross(n1, n2), F.normalize(v2, dim=0)) < 0:
            angle = -angle
            
        return angle

    def compute_bond_angle(self, p1, p2, p3):
        """Compute bond angle at p2"""
        v1 = p1 - p2
        v2 = p3 - p2
        
        cos_angle = torch.dot(F.normalize(v1, dim=0), F.normalize(v2, dim=0))
        cos_angle = torch.clamp(cos_angle, -1, 1)
        return torch.acos(cos_angle)

    def _is_sequential_neighbor(self, current_residue, neighbor_residue, offset):
        """Return True only for same-chain, consecutive residues."""
        if neighbor_residue is None:
            return False
        if current_residue.get('chain_id') != neighbor_residue.get('chain_id'):
            return False
        try:
            return int(neighbor_residue.get('res_id')) - int(current_residue.get('res_id')) == int(offset)
        except Exception:
            return False

    def compute_residue_features(self, residues):
        """Compute node features for each residue.

        Default RAAD is 105D. When include_local_frame=False, the flattened
        3x3 local frame is omitted and the feature becomes 96D, which is
        rotation invariant with respect to global coordinate transforms.
        """
        aa_types = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 
                    'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 
                    'THR', 'TRP', 'TYR', 'VAL']
        
        features = []
        for idx, res in enumerate(residues):
            feature_parts = []
            
            # 1. Residue type embedding (20-D)
            res_type = res['resname'] if res['resname'] in aa_types else 'ALA'  # fallback
            res_idx = aa_types.index(res_type)
            res_onehot = torch.zeros(20)
            res_onehot[res_idx] = 1
            feature_parts.append(res_onehot)
            
            # 2. Positional encoding (16-D)
            pos_enc = self.compute_positional_encoding(idx)
            feature_parts.append(pos_enc)
            
            # Get atomic coordinates
            residue_atoms = res['residue_obj']
            coord_dict = {}
            for atom in residue_atoms:
                if atom.element != 'H':  # Skip hydrogens
                    coord_dict[atom.name] = atom.coord
            
            # 3. Bond/dihedral angles (12-D: 6 angles × 2 for sin/cos)
            prev_res = residues[idx-1] if idx > 0 else None
            next_res = residues[idx+1] if idx < len(residues)-1 else None
            if self.chain_aware_backbone_angles:
                prev_res = prev_res if self._is_sequential_neighbor(res, prev_res, -1) else None
                next_res = next_res if self._is_sequential_neighbor(res, next_res, 1) else None
            
            prev_coord = {}
            next_coord = {}
            if prev_res is not None:
                for atom in prev_res['residue_obj']:
                    if atom.element != 'H':
                        prev_coord[atom.name] = atom.coord
            if next_res is not None:
                for atom in next_res['residue_obj']:
                    if atom.element != 'H':
                        next_coord[atom.name] = atom.coord
            
            angles = self.compute_dihedral_angles(
                coord_dict,
                prev_coord if prev_res is not None else None,
                next_coord if next_res is not None else None,
            )
            angle_features = torch.stack([torch.sin(angles), torch.cos(angles)], dim=1).flatten()
            feature_parts.append(angle_features)
            
            # 4. RBF distances (48-D: 3 distances × 16 RBF each)
            if 'CA' in coord_dict:
                ca_pos = torch.tensor(coord_dict['CA'], dtype=torch.float)
                distance_features = []
                
                for atom_name in ['C', 'N', 'O']:
                    if atom_name in coord_dict:
                        atom_pos = torch.tensor(coord_dict[atom_name], dtype=torch.float)
                        dist = torch.norm(ca_pos - atom_pos)
                        rbf_dist = self.compute_rbf(dist)
                        distance_features.append(rbf_dist)
                    else:
                        # Use default distance if atom missing
                        default_dist = 1.5  # Typical bond length
                        rbf_dist = self.compute_rbf(default_dist)
                        distance_features.append(rbf_dist)
                
                feature_parts.append(torch.cat(distance_features))
            else:
                # Fallback if CA missing
                feature_parts.append(torch.zeros(48))
            
            # 5. Local coordinate frame directions (9-D).  This is retained for
            # legacy RAAD-105D only.  Feature-v2 omits it because the flattened
            # frame changes under a global SO(3) rotation.
            if self.include_local_frame:
                if all(atom in coord_dict for atom in ['CA', 'C', 'N']):
                    Q = self.compute_local_coordinate_frame(
                        coord_dict['CA'], coord_dict['C'], coord_dict['N']
                    )
                    frame_features = Q.flatten()
                    feature_parts.append(frame_features)
                else:
                    # Identity matrix as fallback
                    feature_parts.append(torch.eye(3).flatten())
            
            # Concatenate all features (legacy 105D, feature-v2 96D)
            full_feature = torch.cat(feature_parts)
            assert full_feature.shape[0] == self.node_feature_dim, (
                f"Feature dimension mismatch: {full_feature.shape[0]} != {self.node_feature_dim}"
            )
            features.append(full_feature)
        
        return torch.stack(features)

    def compute_edge_features(self, i, j, residues, ca_coords):
        """Compute 100-dimensional edge features between residues i and j"""
        feature_parts = []
        
        # Get residue objects
        res_i = residues[i]
        res_j = residues[j]
        
        # Get atomic coordinates
        coord_i = {}
        coord_j = {}
        for atom in res_i['residue_obj']:
            if atom.element != 'H':
                coord_i[atom.name] = torch.tensor(atom.coord, dtype=torch.float)
        for atom in res_j['residue_obj']:
            if atom.element != 'H':
                coord_j[atom.name] = torch.tensor(atom.coord, dtype=torch.float)
        
        # 1. Edge type encoding (4-D) - will be set by calling function
        # For now, create placeholder - this should be set based on relation type
        edge_type_onehot = torch.zeros(4)
        feature_parts.append(edge_type_onehot)
        
        # 2. Relative positional encoding (16-D)
        rel_pos = j - i if res_i['chain_id'] == res_j['chain_id'] else 0
        rel_pos_enc = self.compute_positional_encoding(rel_pos)
        feature_parts.append(rel_pos_enc)
        
        # 3. RBF distances to 4 backbone atoms (64-D: 4 × 16)
        ca_i = ca_coords[i]
        distance_features = []
        
        for atom_name in ['CA', 'C', 'N', 'O']:
            if atom_name in coord_j:
                atom_j = coord_j[atom_name]
                dist = torch.norm(ca_i - atom_j)
                rbf_dist = self.compute_rbf(dist)
                distance_features.append(rbf_dist)
            else:
                # Use CA-CA distance as fallback
                dist = torch.norm(ca_i - ca_coords[j])
                rbf_dist = self.compute_rbf(dist)
                distance_features.append(rbf_dist)
        
        feature_parts.append(torch.cat(distance_features))
        
        # 4. Direction vectors in local frame (12-D: 4 directions × 3D)
        if all(atom in coord_i for atom in ['CA', 'C', 'N']):
            Q_i = self.compute_local_coordinate_frame(
                coord_i['CA'], coord_i['C'], coord_i['N']
            )
            
            direction_features = []
            for atom_name in ['CA', 'C', 'N', 'O']:
                if atom_name in coord_j:
                    atom_j = coord_j[atom_name]
                    direction = atom_j - ca_i
                    direction_norm = torch.norm(direction)
                    if direction_norm > 1e-6:
                        direction = direction / direction_norm
                    else:
                        direction = torch.zeros(3)
                    
                    # Transform to local coordinate frame
                    local_direction = Q_i.T @ direction
                    direction_features.append(local_direction)
                else:
                    direction_features.append(torch.zeros(3))
            
            feature_parts.append(torch.cat(direction_features))
        else:
            # Fallback to zero directions
            feature_parts.append(torch.zeros(12))
        
        # 5. Quaternion orientation (4-D)
        if (all(atom in coord_i for atom in ['CA', 'C', 'N']) and 
            all(atom in coord_j for atom in ['CA', 'C', 'N'])):
            
            Q_i = self.compute_local_coordinate_frame(
                coord_i['CA'], coord_i['C'], coord_i['N']
            )
            Q_j = self.compute_local_coordinate_frame(
                coord_j['CA'], coord_j['C'], coord_j['N']
            )
            
            # Compute relative rotation Q_i^T @ Q_j
            rel_rotation = Q_i.T @ Q_j
            
            # Convert to quaternion
            quaternion = self.rotation_matrix_to_quaternion(rel_rotation)
            feature_parts.append(quaternion)
        else:
            # Identity quaternion as fallback
            feature_parts.append(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        
        # Concatenate all features (should sum to 100)
        full_feature = torch.cat(feature_parts)
        
        # Handle the edge type encoding separately since it depends on relation type
        return full_feature

    def rotation_matrix_to_quaternion(self, rotation_matrix):
        """Convert a relative rotation matrix to a [w, x, y, z] quaternion."""
        matrix_np = rotation_matrix.detach().cpu().numpy()
        try:
            rot = R.from_matrix(matrix_np)
            quat_xyzw = rot.as_quat()  # scipy returns [x, y, z, w]
            quat = np.array(
                [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
                dtype=np.float32,
            )
        except Exception:
            # Fallback to identity quaternion if the local frame is degenerate.
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        
        return torch.tensor(quat, dtype=torch.float)

    def build_multi_relational_graph(self, residues):
        """Build multi-relational residue graph with complete features"""
        n_residues = len(residues)
        ca_coords = torch.tensor([r['ca_coord'] for r in residues], dtype=torch.float)
        
        # Initialize edge lists for different relations
        edge_lists = {r: [] for r in range(4)}  # r0, r1, r2, r3
        
        # Sequential edges (r0: seq±1, r1: seq±2)  
        for i in range(n_residues):
            for j in range(n_residues):
                if i == j:
                    continue
                
                # Check if same chain
                if residues[i]['chain_id'] == residues[j]['chain_id']:
                    seq_dist = abs(residues[i]['res_id'] - residues[j]['res_id'])
                    
                    if seq_dist == 1:
                        edge_lists[0].append([i, j])  # r0
                    elif seq_dist == 2:
                        edge_lists[1].append([i, j])  # r1
        
        # Spatial edges
        dist_matrix = torch.cdist(ca_coords, ca_coords)
        
        # r2: k-NN edges
        for i in range(n_residues):
            distances = dist_matrix[i]
            # Exclude self and get k nearest
            _, indices = torch.topk(-distances, k=min(self.k_nn + 1, n_residues))
            for j in indices[1:self.k_nn + 1]:  # Skip self
                if j != i:
                    edge_lists[2].append([i, j.item()])
        
        # r3: spatial proximity (within cutoff, not already connected)
        spatial_edges = torch.nonzero((dist_matrix < self.spatial_cutoff) & (dist_matrix > 0)).tolist()
        for i, j in spatial_edges:
            # Check if not already connected by other relations
            already_connected = any([i, j] in edge_lists[r] for r in range(3))
            if not already_connected:
                edge_lists[3].append([i, j])

        
        # Compute edge features with relation types
        edge_features = {}
        relation_names = ['seq±1', 'seq±2', 'k-NN', 'spatial']

        for rel_type, edges in edge_lists.items():
            for src, dst in edges:
                edge_key = (src, dst, rel_type)
                edge_feat = self.compute_edge_features(src, dst, residues, ca_coords)
                
                # Set the edge type encoding (first 4 dimensions)
                edge_type_onehot = torch.zeros(4)
                edge_type_onehot[rel_type] = 1
                edge_feat[:4] = edge_type_onehot
                
                edge_features[edge_key] = edge_feat
        
        return edge_lists, ca_coords, edge_features

    def build_residue_graph(self, pdb_path):
        """Build complete residue graph from PDB file"""
        residues = self.extract_residues(pdb_path)
        node_features = self.compute_residue_features(residues)
        edge_lists, ca_coords, edge_features = self.build_multi_relational_graph(residues)
        
        # Convert to PyG format
        all_edges = []
        all_edge_attrs = []
        
        for rel_type, edges in edge_lists.items():
            for edge in edges:
                all_edges.append(edge)
                all_edge_attrs.append(edge_features[(edge[0], edge[1], rel_type)])
        
        if all_edges:
            edge_index = torch.tensor(all_edges).T
            edge_attr = torch.stack(all_edge_attrs)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 100))
        
        return Data(
            x=node_features,      # (n_residues, node_feature_dim)
            pos=ca_coords,        # (n_residues, 3)  
            edge_index=edge_index,  # (2, n_edges)
            edge_attr=edge_attr,   # (n_edges, 100)
            edge_lists=edge_lists,  # Dict of edge lists by relation type
            edge_features=edge_features  # Original edge features dict
        )
