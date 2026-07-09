import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from utils import *

from tqdm import tqdm
import json
import matplotlib.pyplot as plt
import argparse

from layers import MLP_Block

class MLPWithFeatureEmbeddings(nn.Module):

    """
    • cat_dims  : list with the vocabulary size of each categorical column
    • emb_dims  : list with embedding dim per column (or single int for all)
    • num_dense : number of numeric (already-float) features
    • layers    : list of hidden layer sizes (e.g., [64, 32] for two hidden layers)
    """
    def __init__(self, cat_dims, emb_dims=64, num_dense=0,
                 layers=(64, 64), out_dim=1,
                 dropout_p=0.5, clip_emb=None, use_id=True):
        super().__init__()
        #import pdb; pdb.set_trace()
        self.use_id = use_id
        self.layers = list(layers)  # Store layers configuration
        
        # Note: Feature filtering should be done in main.py, not here
        # The cat_dims passed to this constructor should already be filtered
        
        if isinstance(emb_dims, int):
            emb_dims = [emb_dims] * len(cat_dims)
        assert len(cat_dims) == len(emb_dims)

        in_features = sum(emb_dims) + num_dense  # concat later
        
        #import pdb; pdb.set_trace()

        # 1) Create one embedding per categorical field
        self.emb_layers = nn.ModuleList([
            nn.Embedding(n, d) for n, d in zip(cat_dims, emb_dims)
        ])

        self.clip_emb = clip_emb
        if self.clip_emb is not None:
            # Infer CLIP embedding dim from the first value in the dict
            try:
                first_vec = next(iter(self.clip_emb.values()))
                in_features += len(first_vec)
            except StopIteration:
                # Empty clip dict; disable clip usage
                self.clip_emb = None

        # 2) Downstream MLP - Now configurable like MLPrechorus
        self.mlp = MLP_Block(
            in_features, 
            self.layers, 
            hidden_activations="ReLU",
            batch_norm=False, 
            dropout_rates=dropout_p, 
            output_dim=out_dim
        )

        # Optional Kaiming init
        # for m in self.mlp.mlp:  # Access the Sequential module inside MLP_Block
        #     if isinstance(m, nn.Linear):
        #         nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
        #         nn.init.zeros_(m.bias)

    def forward(self, cat_inputs, dense_inputs=None):
        """
        cat_inputs  : LongTensor [B, C]
        dense_inputs: FloatTensor [B, D] or None
        """    
        # No need to slice cat_inputs anymore since cat_dims is already filtered
        # if not self.use_id:
        #     cat_inputs = cat_inputs[:, 2:]

        #import pdb; pdb.set_trace()
        emb_list = [emb(col) for emb, col in zip(self.emb_layers, cat_inputs.unbind(dim=1))]
        
        x = torch.cat(emb_list, dim=1)

        # Get the clip_emb corresponding to iids if clip_emb is provided
        if self.clip_emb is not None and cat_inputs.size(1) > 1:
            # Heuristic: assume column 1 corresponds to item_id when MLP is used.
            # Guard for missing keys in clip dict.
            iids = cat_inputs[:, 1]
            clip_rows = []
            for i in iids:
                key = int(i.item())
                if key in self.clip_emb:
                    clip_rows.append(torch.tensor(self.clip_emb[key], dtype=torch.float32, device=cat_inputs.device))
                else:
                    # If missing, use zeros of correct dim
                    dim = len(next(iter(self.clip_emb.values())))
                    clip_rows.append(torch.zeros(dim, dtype=torch.float32, device=cat_inputs.device))
            clip_embs = torch.stack(clip_rows, dim=0)
            x = torch.cat([x, clip_embs], dim=1)
        
        # import pdb; pdb.set_trace()
        if dense_inputs is not None:             # concatenate only if provided
            x = torch.cat([x, dense_inputs], dim=1)

        return self.mlp(x).squeeze(1)            # logit
    

class FM(nn.Module):
    """
    Standalone Factorization Machine (FM) model
    
    Reference:
    'Factorization Machines', Steffen Rendle, 2010 IEEE International conference on data mining.
    
    Args:
        context_features: List of feature names
        feature_max: Dict mapping feature names to their vocabulary sizes
        emb_size: Embedding size for 2nd order interactions
        use_id: Whether to use ID features (user_id, item_id)
    """
    
    def __init__(self, context_features, feature_max, emb_size=64, use_id=True):
        super().__init__()
        
        self.context_features = list(context_features)
        self.feature_max = dict(feature_max)
        self.vec_size = emb_size
        self.use_id = use_id
        
        # Embedding layers for 2nd order interactions (factorization)
        self.context_embedding = nn.ModuleDict()
        # Linear layers for 1st order terms
        self.linear_embedding = nn.ModuleDict()
        
        for f in self.context_features:
            # Skip ID features if use_id=False
            if not self.use_id and f.endswith('_id'):
                continue
                
            # Create embeddings based on feature type
            if f.endswith('_c') or f.endswith('_id'):
                # Categorical features
                self.context_embedding[f] = nn.Embedding(self.feature_max[f], self.vec_size)
                self.linear_embedding[f] = nn.Embedding(self.feature_max[f], 1)
            else:
                # Numeric features
                self.context_embedding[f] = nn.Linear(1, self.vec_size, bias=False)
                self.linear_embedding[f] = nn.Linear(1, 1, bias=False)
        
        # Global bias term
        self.overall_bias = nn.Parameter(torch.tensor([0.01]), requires_grad=True)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize model weights"""
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, feed_dict):
        """
        Forward pass for FM model
        
        Args:
            feed_dict: Dictionary containing feature tensors
                - Keys: feature names from self.context_features
                - Values: LongTensor [B, S] for categorical, FloatTensor [B, S] for numeric
        
        Returns:
            Dict with 'prediction' key containing logits [B, S]
        """
        item_ids = feed_dict['item_id']  # [B, S]
        B, S = item_ids.shape
        
        # Collect embeddings for 2nd order interactions
        fm_vectors = []
        linear_values = []
        
        for f in self.context_features:
            # Skip ID features if use_id=False
            if not self.use_id and f.endswith('_id'):
                continue
                
            feature_data = feed_dict[f]  # [B, S]
            
            # Get 2nd order embedding
            if f.endswith('_c') or f.endswith('_id'):
                # Categorical: direct embedding lookup
                fm_emb = self.context_embedding[f](feature_data)  # [B, S, emb_size]
                linear_val = self.linear_embedding[f](feature_data)  # [B, S, 1]
            else:
                # Numeric: linear transformation
                fm_emb = self.context_embedding[f](feature_data.float().unsqueeze(-1))  # [B, S, emb_size]
                linear_val = self.linear_embedding[f](feature_data.float().unsqueeze(-1))  # [B, S, 1]
            
            fm_vectors.append(fm_emb)
            linear_values.append(linear_val)
        
        # Stack embeddings: [B, S, num_features, emb_size]
        fm_vectors = torch.stack(fm_vectors, dim=-2)
        
        # Compute FM 2nd order interactions using the efficient formula:
        # 0.5 * (sum(x_i * v_i)^2 - sum((x_i * v_i)^2))
        sum_square = fm_vectors.sum(dim=-2).pow(2)  # [B, S, emb_size]
        square_sum = fm_vectors.pow(2).sum(dim=-2)  # [B, S, emb_size]
        fm_interaction = 0.5 * (sum_square - square_sum)  # [B, S, emb_size]
        fm_interaction = fm_interaction.sum(dim=-1)  # [B, S]
        
        # Compute linear terms (1st order)
        linear_values = torch.cat(linear_values, dim=-1)  # [B, S, num_features]
        linear_sum = linear_values.sum(dim=-1)  # [B, S]
        
        # Final prediction: bias + linear + interactions
        predictions = self.overall_bias + linear_sum + fm_interaction  # [B, S]
        
        return {'prediction': predictions}


"""
FENCR Standalone (minimal, framework-free)
-----------------------------------------
This is a distilled version of the FENCR model that removes all dependencies
on the original training framework (e.g., ContextModel, Reader/Runner).
It keeps the core modeling pieces:
  - Gumbel-Softmax-based feature selector
  - AND-like logic layer (AndOrLayer)
  - Optional CLIP-side blocks appended as features
  - Adaptive weighting on the logical factors (sum / voting / adaptive_*)
…extracted and adapted from the user's original file.  See the original for reference.
"""

from typing import Dict, List, Iterable, Optional, Tuple, Union
import torch
import torch.nn as nn


# --------------------------
# Helpers (Gumbel Softmax etc.)
# --------------------------

def hard_max(values: torch.Tensor) -> torch.Tensor:
    """Straight-through hardmax via one_hot with gradient trick."""
    _, index = values.max(dim=-1)
    hard = torch.nn.functional.one_hot(index, num_classes=values.size(-1)).to(values.dtype)
    return (hard - values).detach() + values


def hard_softmax_func(logits: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    return hard_max(torch.nn.functional.softmax(logits / tau, dim=-1))


def gumbel_softmax_func(
    logits: torch.Tensor,
    training: bool,
    random_r: float = 0.5,
    eps: float = 1e-20,
    tau: float = 1.0,
    hard_r: float = 1.0,
    hard: bool = True,
) -> torch.Tensor:
    if not training:
        return hard_softmax_func(logits, tau=tau) if hard else torch.nn.functional.softmax(logits / tau, dim=-1)

    u = torch.rand_like(logits)
    u = -torch.log(-torch.log(u + eps) + eps)
    r = torch.rand(logits.size()[:-1], device=logits.device).le(random_r).unsqueeze(dim=-1)
    logits = logits + u * r

    if hard_r >= 1.0:
        return hard_softmax_func(logits, tau=tau)
    if hard_r <= 0.0:
        return torch.nn.functional.softmax(logits / tau, dim=-1)

    hard_result = hard_softmax_func(logits, tau=tau)
    soft_result = torch.nn.functional.softmax(logits / tau, dim=-1)
    r = torch.rand(logits.size()[:-1], device=logits.device).le(hard_r).unsqueeze(dim=-1).float()
    return hard_result * r + soft_result * (-r + 1)


class GumbelSoftmax(nn.Module):
    def __init__(self, random_r: float = 0.5, eps: float = 1e-20, tau: float = 1.0, hard_r: float = 1.0, hard: bool = True):
        super().__init__()
        self.random_r = random_r
        self.eps = eps
        self.tau = tau
        self.hard = hard
        self.hard_r = hard_r

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return gumbel_softmax_func(
            logits=logits,
            training=self.training,
            random_r=self.random_r,
            eps=self.eps,
            tau=self.tau,
            hard_r=self.hard_r,
            hard=self.hard,
        )


class SelectLayer(nn.Module):
    """
    Selects a subset/combination of 'input_size' features to produce 'output_size' logical factors.
    Parameter `self.select` is [output_size, input_size]. Gumbel-softmax yields a soft/hard mask.
    """

    def __init__(self, input_size: int, output_size: int, gumbel_r: float, gumbel_tau: float, gumbel_hard: float):
        super().__init__()
        self.gumbel_softmax = GumbelSoftmax(random_r=gumbel_r, tau=gumbel_tau, hard_r=gumbel_hard, hard=True)
        self.select = nn.Parameter(torch.empty(output_size, input_size).uniform_(0, 1), requires_grad=True)

    def forward(self) -> torch.Tensor:
        # Gate each [out,in] with a per-entry {keep, drop}
        select_point = torch.stack((self.select, 1 - self.select), dim=-1)            # [out, in, 2]
        select_point = self.gumbel_softmax(select_point)[..., 0]                      # [out, in]
        # Global gate per [out,in] to (optionally) drop entire rows/cols
        select_all = self.gumbel_softmax(self.select)                                 # [out, in]
        select = 1 - (1 - select_point) * (1 - select_all)                            # [out, in]
        return select                                                                 # [L, F] in later notation


class AndOrLayer(nn.Module):
    """
    A differentiable "logical" aggregator over 'f' feature vectors per factor (L factors).
    Input: vectors [B, S, L, f, v], optional select mask [L, f].
    Output: [B, S, L, v] aggregated per factor.
    """

    def __init__(self, vec_size: int):
        super().__init__()
        self.vec_size = vec_size
        self.value_trans = nn.Sequential(
            nn.Linear(vec_size, vec_size),
            nn.LeakyReLU(),
            nn.Linear(vec_size, vec_size, bias=False),
        )
        self.final_trans = nn.Sequential(
            nn.Linear(vec_size, vec_size),
            nn.LeakyReLU(),
            nn.Linear(vec_size, vec_size, bias=False),
        )

    def forward(self, vectors: torch.Tensor, select: Optional[torch.Tensor] = None) -> torch.Tensor:
        # vectors: [B, S, L, f, v], select: [L, f]
        if select is None:
            L = vectors.shape[-3]
            f = vectors.shape[-2]
            select = torch.ones(L, f, device=vectors.device, dtype=vectors.dtype)

        vectors = self.value_trans(vectors)  # [B, S, L, f, v]

        # pairwise interaction-like term with a small additive bias on sum (following original impl)
        # cross = (sum(x))^2 - sum(x^2) + sum(x), aggregated across f
        sum_f = vectors.sum(dim=-2)                       # [B, S, L, v]
        sum_sq = (vectors ** 2).sum(dim=-2)               # [B, S, L, v]
        cross = sum_f.pow(2) - sum_sq + sum_f             # [B, S, L, v]

        # Normalize by number of active features per factor
        cross_n = select.sum(dim=-1, keepdim=True)        # [L, 1]
        cross = cross / (cross_n.pow(2) + 1e-9)           # broadcast to [B, S, L, v]
        return self.final_trans(cross)                    # [B, S, L, v]




class FENCRStandalone(nn.Module):
    """
    Minimal, framework-free FENCR.

    Conventions
    -----------
    - Feature naming follows the original code:
        * Categorical features end with '_c' or '_id' (will get nn.Embedding).
        * Numeric features have no suffix (will get nn.Linear(1, emb_size)).
    - Required feed_dict keys (per batch):
        * 'item_id' : LongTensor [B, S] (also used to index optional CLIP embeddings)
        * for every feature name f in `context_features`, provide feed_dict[f] shaped [B, S]
          (Long for categorical, Float for numeric).
    - Output: dict(prediction = logits of shape [B, S])  # apply sigmoid for CTR probs if desired.
    """

    def __init__(
        self,
        context_features: Iterable[str],
        feature_max: Dict[str, int],
        emb_size: int = 64,
        layers: Iterable[int] = (8,),
        gumbel_r: float = 0.5,
        gumbel_tau: float = 1.0,
        gumbel_hard: float = 1.0,
        logic_tau: float = 8.0,   # kept for parity; not used directly here
        sim_scale: int = 10,      # kept for parity; not used in this simplified head
        hidden_size: int = 64,
        output_strategy: str = "adaptive_sigmoid_ui",  # {'sum', 'voting', 'adaptive_sigmoid_*', 'adaptive_softmax_*'}
        select: bool = True,
        use_id: bool = True,      # if True, expects exactly two *_id features: user_id & item_id for '*_ui' strategies
        use_clip: bool = False,
        clip_emb: Optional[torch.Tensor] = None,  # [n_items, clip_dim], clip_dim must be multiple of emb_size
        clip_pre_select: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.context_features = list(context_features)
        self.feature_max = dict(feature_max)
        self.vec_size = int(emb_size)
        self.layers = tuple(int(x) for x in layers)
        self.gumbel_r = float(gumbel_r)
        self.gumbel_tau = float(gumbel_tau)
        self.gumbel_hard = float(gumbel_hard)
        self.logic_tau = float(logic_tau)
        self.sim_scale = int(sim_scale)
        self.hidden_size = int(hidden_size)
        self.output_strategy = str(output_strategy)
        self.select = bool(select)
        self.use_id = bool(use_id)
        self.use_clip = bool(use_clip)
        self.clip_pre_select = bool(clip_pre_select)
        self.dropout = float(dropout)

        # Embeddings / feature mappers
        self.context_embedding = nn.ModuleDict()
        for f in self.context_features:
            if (not self.use_id) and f.endswith("_id"):
                continue
            if f.endswith("_c") or f.endswith("_id"):
                self.context_embedding[f] = nn.Embedding(self.feature_max[f], self.vec_size)
            else:
                self.context_embedding[f] = nn.Linear(1, self.vec_size, bias=True)

        # Figure out selector input dimension
        pre_size = len(self.context_embedding) if self.use_id else (len(self.context_embedding))
        # If we explicitly dropped *_id when use_id=False, alignment is already reflected above.

        # Append CLIP features via a learned projection into emb_size space
        if self.use_clip:
            assert clip_emb is not None, "use_clip=True requires `clip_emb` of shape [n_items, clip_dim]."
            assert clip_emb.dim() == 2, "clip_emb must be rank-2 [n_items, clip_dim]."
            self.register_buffer("clip_emb", clip_emb)  # [I, clip_dim]
            clip_dim = clip_emb.size(1)
            self.clip_proj = nn.Linear(clip_dim, self.vec_size, bias=True)
            if self.clip_pre_select:
                pre_size += 1  # treated as an extra feature row
        else:
            self.clip_emb = None
            self.clip_proj = None

        # Selector stacks (AND branch only, mirroring the simplified version in the provided code)
        self.select_layers = nn.ModuleList()
        in_size = pre_size
        for size in self.layers:
            self.select_layers.append(
                SelectLayer(input_size=in_size, output_size=size, gumbel_r=self.gumbel_r,
                            gumbel_tau=self.gumbel_tau, gumbel_hard=self.gumbel_hard)
            )
            in_size = size

        self.core_factor_count = in_size
        self.total_factor_count = self.core_factor_count + (1 if (self.use_clip and not self.clip_pre_select) else 0)

        self.and_layer = AndOrLayer(vec_size=self.vec_size)
        self.layer_norm = nn.LayerNorm(self.vec_size)

        # Weight heads
        if self.output_strategy == "voting":
            self.weight = nn.Parameter(torch.empty(1, self.total_factor_count).uniform_(0, 1), requires_grad=True)
            self.weight_layer = None
        elif "adaptive_sigmoid" in self.output_strategy or "adaptive_softmax" in self.output_strategy:
            # If use_id and '*_ui', expect concat(user_id_emb, item_id_emb) => 2*vec_size
            if self.use_id and ("ui" in self.output_strategy):
                expected_embed = 2 * self.vec_size
            else:
                # fallback: use all feature embeddings flattened (+ optional CLIP projection)
                expected_embed = pre_size * self.vec_size
                if self.use_clip and not self.clip_pre_select:
                    expected_embed += self.vec_size
            out_dim = self.total_factor_count  # number of logical factors (+ optional clip factor)
            act = nn.Sigmoid() if "sigmoid" in self.output_strategy else nn.Softmax(dim=-1)
            self.weight_layer = nn.Sequential(
                nn.Linear(expected_embed, self.hidden_size),
                nn.LeakyReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size, out_dim),
                act,
            )
            self.weight = None
        else:
            self.weight = None
            self.weight_layer = None  # 'sum' will ignore

        self.reset_parameters()

    # --------------------------
    # Initialization
    # --------------------------

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    # --------------------------
    # Utilities
    # --------------------------

    def _embed_feature(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Map a single feature to [B, S, V]."""
        mapper = self.context_embedding[name]
        if isinstance(mapper, nn.Embedding):
            return mapper(x)  # expects Long [B,S] -> [B,S,V]
        else:
            # numeric feature -> Linear(1,V) with input [B,S,1]
            return mapper(x.float().unsqueeze(-1))

    # --------------------------
    # Forward
    # --------------------------

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args
        ----
        feed_dict:
            - 'item_id': LongTensor [B,S]
            - for each feature f in self.context_features: feed_dict[f] shaped [B,S]
        Returns
        -------
        dict(prediction = logits [B,S]) 
        """
        item_ids = feed_dict["item_id"]                          # [B,S], required
        B, S = item_ids.shape

        # 1) Embed all configured features -> stack into [B, S, F, V]
        feature_vecs = []
        id_vecs = []
        for f in self.context_features:
            if (not self.use_id) and f.endswith("_id"):
                continue
            emb = self._embed_feature(f, feed_dict[f])          # [B,S,V]
            feature_vecs.append(emb)
            if f.endswith("_id"):
                id_vecs.append(emb)

        features = torch.stack(feature_vecs, dim=-2)            # [B,S,F,V]

        clip_proj = None
        if self.use_clip and self.clip_emb is not None:
            raw = self.clip_emb[item_ids]                       # [B,S,clip_dim]
            clip_proj = self.clip_proj(raw)                     # [B,S,V]
            if self.clip_pre_select:
                clip_feat = clip_proj.unsqueeze(-2)             # [B,S,1,V]
                features = torch.cat([features, clip_feat], dim=-2)

        # 3) Selector + AND-layer stack
        h = features
        for li, size in enumerate(self.layers):
            select = self.select_layers[li]()                   # [L=size, F_current]
            # Broadcast select [L,F] over batch, slot, vector dims
            sel_h = h.unsqueeze(dim=-3) * select.unsqueeze(dim=-1)  # [B,S,L,F,V]
            if self.select:
                h = self.and_layer(sel_h, select)               # [B,S,L,V]
            else:
                h = self.and_layer(sel_h)                       # [B,S,L,V]

        if clip_proj is not None and not self.clip_pre_select:
            clip_factor = clip_proj.unsqueeze(-2)               # [B,S,1,V]
            h = torch.cat([h, clip_factor], dim=-2)             # [B,S,L+1,V]

        # 4) Produce logits for each factor and reduce with chosen strategy
        logits_per_factor = h.sum(dim=-1)                       # [B,S,total_factors]

        w: Optional[torch.Tensor] = None
        if self.output_strategy == "sum":
            logits = logits_per_factor.sum(dim=-1)              # [B,S]
        elif self.output_strategy == "voting":
            w = torch.softmax(self.weight, dim=-1)              # [1,total_factors]
            logits = (w * logits_per_factor).sum(dim=-1)        # [B,S]
        elif self.weight_layer is not None:
            if self.use_id and ("ui" in self.output_strategy):
                # assumes exactly two *_id features: user_id & item_id, in any order
                assert len(id_vecs) >= 2, "For '*_ui' strategies, provide two *_id features (user_id & item_id)."
                # take first two id embeddings (you may reorder your feature list accordingly)
                ui = torch.cat([id_vecs[0], id_vecs[1]], dim=-1)    # [B,S,2V]
                w = self.weight_layer(ui)                           # [B,S,L]
            else:
                # fallback: all features flattened (incl. CLIP blocks if any)
                flat = features.reshape(B, S, -1)                     # [B,S,F*V]
                if clip_proj is not None and not self.clip_pre_select:
                    flat = torch.cat([flat, clip_proj], dim=-1)       # include late CLIP projection
                w = torch.sigmoid(self.weight_layer(flat))  # softmax                         # [B,S,total_factors]
                #w = torch.sigmoid(w)
            logits = (w * logits_per_factor).sum(dim=-1)             # [B,S]
        else:
            logits = logits_per_factor.sum(dim=-1)               # default fallback [B,S]

        if w is not None:
            core_w = w[..., :self.core_factor_count]
            # normalize across core factors
            #core_w = torch.softmax(core_w, dim=-1)
            select_tensor = self.select_layers[0].select.detach()
            feature_importance = torch.matmul(core_w, select_tensor).abs()
            if feature_importance.dim() == 3:
                feature_importance = feature_importance.mean(dim=1)
            elif feature_importance.dim() == 2 and feature_importance.size(0) == 1:
                feature_importance = feature_importance
        else:
            feature_importance = None
        # import pdb; pdb.set_trace()
        return {"prediction": logits, "feature_importance": feature_importance}  # logits; apply sigmoid for probabilities


REGULARIZER_VEC = "regularizer_vec"
REGULARIZER_SELECT = "regularizer_select"
LOGIC_REGULARIZER = "logic_regularizer"
LOSS_NUM = 9


class FENCRComplete(nn.Module):
    """
    Full FENCR with logical regularizers, adapted to the standalone franklin inputs.

    Expected inputs match FENCRStandalone: feed_dict with [B, S] tensors per feature.
    Returns a dict with at least {"prediction": logits, "feature_importance": ...}.
    """

    def __init__(
        self,
        context_features: Iterable[str],
        feature_max: Dict[str, int],
        emb_size: int = 64,
        layers: Iterable[int] = (8,),
        gumbel_r: float = 0.5,
        gumbel_tau: float = 1.0,
        gumbel_hard: float = 1.0,
        logic_tau: float = 8.0,
        sim_scale: int = 10,
        r_logic: float = 0.0,
        r_length: float = 0.0,
        r_mask: float = 0.0,
        adaptive_loss: int = 0,
        output_strategy: str = "adaptive_sigmoid_ui",
        hidden_size: int = 64,
        select: bool = True,
        use_id: bool = True,
        use_clip: bool = False,
        clip_emb: Optional[torch.Tensor] = None,  # [n_items, clip_dim]
        clip_pre_select: bool = False,
        dropout: float = 0.1,
        loss_sum: int = 0,
        return_rule_outputs: bool = False,
    ):
        super().__init__()

        self.context_features = list(context_features)
        self.feature_max = dict(feature_max)
        self.vec_size = int(emb_size)
        self.layers = tuple(int(x) for x in layers)
        self.gumbel_r = float(gumbel_r)
        self.gumbel_tau = float(gumbel_tau)
        self.gumbel_hard = float(gumbel_hard)
        self.logic_tau = float(logic_tau)
        self.sim_scale = int(sim_scale)
        self.r_logic = float(r_logic)
        self.r_length = float(r_length)
        self.r_mask = float(r_mask)
        self.adaptive_loss = int(adaptive_loss)
        self.output_strategy = str(output_strategy)
        self.hidden_size = int(hidden_size)
        self.select = bool(select)
        self.use_id = bool(use_id)
        self.use_clip = bool(use_clip)
        self.clip_pre_select = bool(clip_pre_select)
        self.dropout = float(dropout)
        self.loss_sum = int(loss_sum)
        self.return_rule_outputs = bool(return_rule_outputs)

        self.context_embedding = nn.ModuleDict()
        self.feature_names: List[str] = []
        for f in self.context_features:
            if (not self.use_id) and f.endswith("_id"):
                continue
            self.feature_names.append(f)
            if f.endswith("_c") or f.endswith("_id"):
                self.context_embedding[f] = nn.Embedding(self.feature_max[f], self.vec_size)
            else:
                self.context_embedding[f] = nn.Linear(1, self.vec_size, bias=True)

        self.clip_emb = None
        self.clip_proj = None
        self.clip_feat_count = 0
        if self.use_clip:
            if clip_emb is None:
                raise ValueError("use_clip=True requires clip_emb to be provided.")
            if clip_emb.dim() != 2:
                raise ValueError("clip_emb must have shape [n_items, clip_dim].")
            self.register_buffer("clip_emb", clip_emb)
            clip_dim = int(clip_emb.size(1))
            if clip_dim % self.vec_size == 0:
                self.clip_feat_count = clip_dim // self.vec_size
            else:
                self.clip_feat_count = 1
                self.clip_proj = nn.Linear(clip_dim, self.vec_size, bias=True)

        pre_size = len(self.feature_names)
        if self.use_clip and self.clip_pre_select:
            pre_size += self.clip_feat_count

        self.select_layers = nn.ModuleList()
        in_size = pre_size
        for size in self.layers:
            self.select_layers.append(
                SelectLayer(
                    input_size=in_size,
                    output_size=size * 2,
                    gumbel_r=self.gumbel_r,
                    gumbel_tau=self.gumbel_tau,
                    gumbel_hard=self.gumbel_hard,
                )
            )
            in_size = size * 2

        self.core_factor_count = self.layers[-1] * 2
        self.total_factor_count = self.core_factor_count + (
            1 if (self.use_clip and not self.clip_pre_select) else 0
        )

        self.and_layer = AndOrLayer(vec_size=self.vec_size)
        self.or_layer = AndOrLayer(vec_size=self.vec_size)
        self.neg_layer = nn.Sequential(
            nn.Linear(self.vec_size, self.vec_size),
            nn.LeakyReLU(),
            nn.Linear(self.vec_size, self.vec_size, bias=False),
        )
        self.layer_norm = nn.LayerNorm(self.vec_size)
        self.true = nn.Parameter(torch.empty(1, self.vec_size).uniform_(0, 1), requires_grad=False)
        self.loss_weights = nn.Parameter(torch.ones(LOSS_NUM), requires_grad=True)

        if self.output_strategy == "voting":
            self.weight = nn.Parameter(
                torch.empty(1, self.total_factor_count).uniform_(0, 1), requires_grad=True
            )
            self.weight_layer = None
        elif "adaptive_sigmoid" in self.output_strategy or "adaptive_softmax" in self.output_strategy:
            if self.use_id and ("ui" in self.output_strategy):
                embed_size = 2 * self.vec_size
            elif self.use_id and ("u" in self.output_strategy or "i" in self.output_strategy):
                embed_size = self.vec_size
            else:
                embed_size = pre_size * self.vec_size
                if self.use_clip and not self.clip_pre_select:
                    embed_size += self.vec_size

            out_dim = self.total_factor_count
            act = nn.Sigmoid() if "sigmoid" in self.output_strategy else nn.Softmax(dim=-1)
            self.weight_layer = nn.Sequential(
                nn.Linear(embed_size, self.hidden_size),
                nn.LeakyReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size, out_dim),
                act,
            )
            self.weight = None
        else:
            self.weight = None
            self.weight_layer = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _embed_feature(self, name: str, x: torch.Tensor) -> torch.Tensor:
        mapper = self.context_embedding[name]
        if isinstance(mapper, nn.Embedding):
            return mapper(x)
        return mapper(x.float().unsqueeze(-1))

    def similarity(self, vector1: torch.Tensor, vector2: torch.Tensor, sigmoid: bool = True) -> torch.Tensor:
        result = torch.nn.functional.cosine_similarity(vector1, vector2, dim=-1)
        result = result * self.sim_scale
        return result.sigmoid() if sigmoid else result

    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        item_ids = feed_dict["item_id"]
        B, S = item_ids.shape

        feature_vecs: List[torch.Tensor] = []
        id_vecs: List[torch.Tensor] = []
        id_by_name: Dict[str, torch.Tensor] = {}
        for f in self.context_features:
            if (not self.use_id) and f.endswith("_id"):
                continue
            # Embed each configured feature to [B, S, V].
            emb = self._embed_feature(f, feed_dict[f])
            feature_vecs.append(emb)
            if f.endswith("_id"):
                id_vecs.append(emb)
                id_by_name[f] = emb

        feature_vectors = torch.stack(feature_vecs, dim=-2)

        clip_factor = None
        if self.use_clip and self.clip_emb is not None:
            raw = self.clip_emb[item_ids]
            if self.clip_proj is not None:
                clip_feature = self.clip_proj(raw)
                if self.clip_pre_select:
                    # Treat CLIP as an extra feature row for the selector stack.
                    feature_vectors = torch.cat([feature_vectors, clip_feature.unsqueeze(-2)], dim=-2)
                else:
                    # Late-fusion CLIP factor (single rule factor).
                    clip_factor = clip_feature
            else:
                reshaped = raw.view(B, S, self.clip_feat_count, self.vec_size)
                if self.clip_pre_select:
                    # Split CLIP into multiple feature rows (one per chunk).
                    feature_vectors = torch.cat([feature_vectors, reshaped], dim=-2)
                else:
                    # Late-fusion CLIP factor (mean across chunks).
                    clip_factor = reshaped.mean(dim=-2)

        # Optional normalization before logic layers.
        features = self.layer_norm(feature_vectors)

        regularizer_vecs: List[torch.Tensor] = []
        regularizer_select: List[torch.Tensor] = []
        first_select: Optional[torch.Tensor] = None

        for li, size in enumerate(self.layers):
            select = self.select_layers[li]()
            if li == 0:
                first_select = select
            # Broadcast selector over batch and slots to form rule inputs.
            select_features = features.unsqueeze(dim=-3) * select.unsqueeze(dim=-1)
            if self.training:
                regularizer_vecs.append(select_features[..., :size, :, :])
                regularizer_vecs.append(select_features[..., size:, :, :])
                regularizer_select.append(select[..., :size, :])
                regularizer_select.append(select[..., size:, :])

            if self.select:
                # AND/OR rules with selector masks.
                and_features = self.and_layer(select_features[..., :size, :, :], select[..., :size, :])
                or_features = self.or_layer(select_features[..., size:, :, :], select[..., size:, :])
            else:
                # AND/OR rules without masks (ablation).
                and_features = self.and_layer(select_features[..., :size, :, :])
                or_features = self.or_layer(select_features[..., size:, :, :])

            # Concatenate AND/OR outputs to form the next layer's factors.
            features = torch.cat((and_features, or_features), dim=-2)
            features = self.layer_norm(features)

        if clip_factor is not None and not self.clip_pre_select:
            # Append late-fusion CLIP as an extra factor.
            features = torch.cat([features, clip_factor.unsqueeze(-2)], dim=-2)

        # Per-rule logits via cosine similarity to the "true" vector.
        logits_per_factor = self.similarity(features, self.true, sigmoid=False)

        w: Optional[torch.Tensor] = None
        rule_weights: Optional[torch.Tensor] = None
        if self.output_strategy == "sum":
            # Uniform sum over all rule factors.
            rule_weights = torch.ones_like(logits_per_factor)
            prediction = logits_per_factor.sum(dim=-1)
        elif self.output_strategy == "voting":
            # Global weights (no per-sample conditioning).
            w = torch.softmax(self.weight, dim=-1)
            rule_weights = w.expand_as(logits_per_factor)
            prediction = (w * logits_per_factor).sum(dim=-1)
        elif self.weight_layer is not None:
            # Adaptive per-sample weights, optionally conditioned on ids.
            weight_input = None
            if self.use_id:
                if "ui" in self.output_strategy:
                    # Weighting conditioned on (user_id, item_id) embeddings.
                    user_vec = id_by_name.get("user_id")
                    item_vec = id_by_name.get("item_id")
                    if user_vec is not None and item_vec is not None:
                        weight_input = torch.cat([user_vec, item_vec], dim=-1)
                    elif len(id_vecs) >= 2:
                        weight_input = torch.cat([id_vecs[0], id_vecs[1]], dim=-1)
                elif "u" in self.output_strategy:
                    # Weighting conditioned on user_id embedding.
                    weight_input = id_by_name.get("user_id")
                elif "i" in self.output_strategy:
                    # Weighting conditioned on item_id embedding.
                    weight_input = id_by_name.get("item_id")

            if weight_input is None:
                # Fallback: use all feature embeddings as context for weights.
                flat = feature_vectors.reshape(B, S, -1)
                if clip_factor is not None and not self.clip_pre_select:
                    flat = torch.cat([flat, clip_factor], dim=-1)
                weight_input = flat

            w = self.weight_layer(weight_input)
            rule_weights = w
            prediction = (w * logits_per_factor).sum(dim=-1)
        else:
            # Default backstop: sum of rule logits.
            rule_weights = torch.ones_like(logits_per_factor)
            prediction = logits_per_factor.sum(dim=-1)

        feature_importance = None
        if w is not None and self.select_layers:
            core_w = w[..., :self.core_factor_count]
            select_tensor = self.select_layers[0].select.detach()
            # Approximate feature importance by projecting weights onto selector scores.
            feature_importance = torch.matmul(core_w, select_tensor).abs()
            if feature_importance.dim() == 3:
                feature_importance = feature_importance.mean(dim=1)

        out_dict = {"prediction": prediction, "feature_importance": feature_importance}
        if not self.training and self.return_rule_outputs:
            out_dict["rule_embeddings"] = features
            out_dict["rule_logits"] = logits_per_factor
            out_dict["rule_weights"] = rule_weights
            out_dict["rule_scores"] = rule_weights * logits_per_factor
            if first_select is not None:
                rule_feature_mask = first_select.detach()
                if rule_feature_mask.size(0) < self.total_factor_count:
                    pad_rows = self.total_factor_count - rule_feature_mask.size(0)
                    pad = torch.zeros(
                        pad_rows,
                        rule_feature_mask.size(1),
                        device=rule_feature_mask.device,
                        dtype=rule_feature_mask.dtype,
                    )
                    rule_feature_mask = torch.cat([rule_feature_mask, pad], dim=0)
                out_dict["rule_feature_mask"] = rule_feature_mask
        if self.training:
            # Cached tensors for logical regularizers during loss computation.
            out_dict[REGULARIZER_VEC] = regularizer_vecs
            out_dict[REGULARIZER_SELECT] = regularizer_select
            if self.r_logic > 0:
                self.logic_regularizer(out_dict)
        return out_dict

    def logic_regularizer(self, out_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        constraint = out_dict[REGULARIZER_VEC]
        constraint_select = out_dict[REGULARIZER_SELECT]

        false = -self.true
        loss_list = torch.empty((LOSS_NUM), device=self.true.device)

        r_length = []
        r_and_true = []
        r_and_false = []
        r_or_true = []
        r_or_false = []
        r_and_self = []
        r_and_not_self = []
        r_or_self = []
        r_or_not_self = []

        for i in range(0, len(constraint_select), 2):
            reg_vec_and = constraint[i]
            reg_select_and = constraint_select[i]
            B, S, l, f, v = reg_vec_and.shape

            expand_true = self.true.expand(B, S, l, 1, v)
            expand_false = false.expand(B, S, l, 1, v)

            reg_vec_and_add_true = torch.cat((reg_vec_and, expand_true), dim=-2)
            reg_vec_and_add_false = torch.cat((reg_vec_and, expand_false), dim=-2)

            r_length.append(reg_vec_and.norm(dim=-1))
            r_and_true.append(
                1 - self.similarity(self.and_layer(reg_vec_and), self.and_layer(reg_vec_and_add_true))
            )
            r_and_false.append(
                1 - self.similarity(
                    self.and_layer(reg_vec_and_add_false), false.expand(B, S, l, v)
                )
            )

            sample_index_and = torch.randint(
                f, size=(B, S, l), device=self.true.device
            ).view(B, S, l, 1, 1).expand(B, S, l, 1, v)
            sample_self_and = torch.gather(reg_vec_and, 3, sample_index_and)
            sample_not_self_and = -sample_self_and

            reg_vec_and_add_self = torch.cat((reg_vec_and, sample_self_and), dim=-2)
            reg_vec_and_add_not_self = torch.cat((reg_vec_and, sample_not_self_and), dim=-2)

            r_and_self.append(
                1 - self.similarity(self.and_layer(reg_vec_and_add_self), self.and_layer(reg_vec_and))
            )
            r_and_not_self.append(
                1
                - self.similarity(
                    self.and_layer(reg_vec_and_add_not_self), false.expand(B, S, l, v)
                )
            )

            reg_vec_or = constraint[i + 1]
            reg_select_or = constraint_select[i + 1]

            r_length.append(reg_vec_or.norm(dim=-1))

            reg_vec_or_add_true = torch.cat((reg_vec_or, expand_true), dim=-2)
            reg_vec_or_add_false = torch.cat((reg_vec_or, expand_false), dim=-2)

            r_or_true.append(
                1 - self.similarity(self.or_layer(reg_vec_or_add_true), self.true.expand(B, S, l, v))
            )
            r_or_false.append(
                1
                - self.similarity(
                    self.or_layer(reg_vec_or_add_false), self.or_layer(reg_vec_or, reg_select_or)
                )
            )

            sample_index_or = torch.randint(
                f, size=(B, S, l), device=self.true.device
            ).view(B, S, l, 1, 1).expand(B, S, l, 1, v)
            sample_self_or = torch.gather(reg_vec_or, 3, sample_index_or)
            sample_not_self_or = -sample_self_or

            reg_vec_or_add_self = torch.cat((reg_vec_or, sample_self_or), dim=-2)
            reg_vec_or_add_not_self = torch.cat((reg_vec_or, sample_not_self_or), dim=-2)

            r_or_self.append(
                1 - self.similarity(self.or_layer(reg_vec_or_add_self), self.or_layer(reg_vec_or))
            )
            r_or_not_self.append(
                1
                - self.similarity(
                    self.or_layer(reg_vec_or_add_not_self), self.true.expand(B, S, l, v)
                )
            )

        def _reduce(vals: Union[List[torch.Tensor], torch.Tensor]) -> torch.Tensor:
            if isinstance(vals, torch.Tensor):
                return vals.sum() if self.loss_sum == 1 else vals.mean()
            if not vals:
                return torch.zeros((), device=self.true.device)
            stacked = torch.stack(vals)
            return stacked.sum() if self.loss_sum == 1 else stacked.mean()

        r_length = _reduce(r_length)
        loss_list[0] = r_length
        r_and_true = _reduce(r_and_true)
        loss_list[1] = r_and_true
        r_and_false = _reduce(r_and_false)
        loss_list[2] = r_and_false
        r_and_self = _reduce(r_and_self)
        loss_list[3] = r_and_self
        r_and_not_self = _reduce(r_and_not_self)
        loss_list[4] = r_and_not_self
        r_or_true = _reduce(r_or_true)
        loss_list[5] = r_or_true
        r_or_false = _reduce(r_or_false)
        loss_list[6] = r_or_false
        r_or_self = _reduce(r_or_self)
        loss_list[7] = r_or_self
        r_or_not_self = _reduce(r_or_not_self)
        loss_list[8] = r_or_not_self

        if self.adaptive_loss:
            r_loss = torch.sum(torch.mul(1 / torch.pow(self.loss_weights, 2), loss_list)) + torch.sum(
                torch.log(torch.pow(self.loss_weights, 2))
            )
        else:
            r_loss = (
                r_and_true
                + r_and_false
                + r_and_self
                + r_and_not_self
                + r_or_true
                + r_or_false
                + r_or_self
                + r_or_not_self
            )

        out_dict[LOGIC_REGULARIZER] = r_loss
        return out_dict

    def mask_loss(self) -> torch.Tensor:
        mask_loss = 0.0
        for li, size in enumerate(self.layers):
            mask_loss += self.select_layers[li]().sum()
        return mask_loss

class MLPrechorus(nn.Module):
    """
    Standalone MLP model migrated from ReChorus framework
    
    This is a deep MLP model that:
    - Embeds all features and concatenates them
    - Passes through multiple fully connected layers
    - Outputs predictions
    """
    
    def __init__(
        self,
        context_features: Iterable[str],
        feature_max: Dict[str, int],
        emb_size: int = 64,
        layers: Iterable[int] = (64,),
        use_id: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.context_features = list(context_features)
        self.feature_max = dict(feature_max)
        self.vec_size = int(emb_size)
        self.layers = list(layers)
        self.use_id = bool(use_id)
        self.dropout = float(dropout)
        
        # Embeddings / feature mappers
        self.context_embedding = nn.ModuleDict()
        for f in self.context_features:
            if not self.use_id and f.endswith('_id'):
                continue
            if f.endswith('_c') or f.endswith('_id'):
                self.context_embedding[f] = nn.Embedding(self.feature_max[f], self.vec_size)
            else:
                self.context_embedding[f] = nn.Linear(1, self.vec_size, bias=False)
        
        # Calculate input size for deep layers
        if self.use_id:
            pre_size = len(self.context_features) * self.vec_size
        else:
            # Count non-ID features
            non_id_features = [f for f in self.context_features if not f.endswith('_id')]
            pre_size = len(non_id_features) * self.vec_size
        
        # Deep MLP layers
        from layers import MLP_Block
        self.deep_layers = MLP_Block(
            pre_size, 
            self.layers, 
            hidden_activations="ReLU",
            batch_norm=False, 
            dropout_rates=self.dropout, 
            output_dim=1
        )
        
        self.reset_parameters()
    
    def reset_parameters(self) -> None:
        """Initialize model parameters"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
    
    def _get_embeddings(self, feed_dict):
        """Get embeddings for all features"""
        item_ids = feed_dict['item_id']
        batch_size, item_num = item_ids.shape
        
        if self.use_id:
            # Include all features
            deep_vectors = []
            for f in self.context_features:
                if f.endswith('_c') or f.endswith('_id'):
                    emb = self.context_embedding[f](feed_dict[f])
                else:
                    emb = self.context_embedding[f](feed_dict[f].float().unsqueeze(-1))
                
                # Ensure proper shape [batch_size, item_num, vec_size]
                if len(emb.shape) == 2:
                    emb = emb.unsqueeze(dim=-2).repeat(1, item_num, 1)
                deep_vectors.append(emb)
        else:
            # Exclude ID features
            deep_vectors = []
            for f in self.context_features:
                if f.endswith('_id'):
                    continue
                
                if f.endswith('_c'):
                    emb = self.context_embedding[f](feed_dict[f])
                else:
                    emb = self.context_embedding[f](feed_dict[f].float().unsqueeze(-1))
                
                # Ensure proper shape [batch_size, item_num, vec_size]
                if len(emb.shape) == 2:
                    emb = emb.unsqueeze(dim=-2).repeat(1, item_num, 1)
                deep_vectors.append(emb)
        
        # Stack all feature embeddings: [batch_size, item_num, feature_num, vec_size]
        deep_vectors = torch.stack(deep_vectors, dim=-2)
        return deep_vectors
    
    def forward(self, feed_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args:
            feed_dict: Dictionary with feature tensors
        Returns:
            dict with 'prediction' key containing logits
        """
        # Get embeddings
        deep_vectors = self._get_embeddings(feed_dict)
        
        # Flatten feature embeddings: [batch_size, item_num, feature_num * vec_size]
        deep_vector = deep_vectors.flatten(start_dim=-2)
        
        # Pass through MLP layers
        deep_prediction = self.deep_layers(deep_vector).squeeze(dim=-1)
        
        return {'prediction': deep_prediction}


class WideDeep(nn.Module):
    """
    Wide & Deep Learning for Recommender Systems
    
    This is a standalone implementation compatible with the franklin framework.
    Combines both wide (linear) and deep (neural network) components.
    """
    
    def __init__(self, feature_max, emb_size=64, layers=(64,), dropout=0.1, use_id=True):
        super().__init__()
        self.feature_max = feature_max
        self.emb_size = emb_size
        self.layers = list(layers)
        self.dropout = dropout
        self.use_id = use_id
        
        # Determine which features to use
        self.features = list(feature_max.keys())
        if not use_id:
            # Filter out features ending with '_id' except 'item_id' (if needed for other models)
            self.features = [f for f in self.features if not f.endswith('_id')]
        
        self._define_params()
        
    def _define_params(self):
        """Define embedding layers for both wide and deep components"""
        # Deep component embeddings (same as FM)
        self.context_embedding = nn.ModuleDict()
        # Wide component embeddings (linear)
        self.linear_embedding = nn.ModuleDict()
        
        for f in self.features:
            # Deep embeddings: full embedding dimension
            if f.endswith('_c') or f.endswith('_id'):
                self.context_embedding[f] = nn.Embedding(self.feature_max[f], self.emb_size)
                self.linear_embedding[f] = nn.Embedding(self.feature_max[f], 1)
            else:
                # Continuous features
                self.context_embedding[f] = nn.Linear(1, self.emb_size, bias=False)
                self.linear_embedding[f] = nn.Linear(1, 1, bias=False)
        
        # Wide component bias
        self.overall_bias = nn.Parameter(torch.tensor([0.01]), requires_grad=True)
        
        # Deep component MLP
        deep_input_size = len(self.features) * self.emb_size
        self.deep_layers = MLP_Block(
            deep_input_size, 
            self.layers, 
            hidden_activations="ReLU",
            batch_norm=False, 
            dropout_rates=self.dropout, 
            output_dim=1
        )
    
    def _get_embeddings(self, feed_dict):
        """Get embeddings for deep component (similar to FM)"""
        item_ids = feed_dict['item_id']
        _, item_num = item_ids.shape
        
        # Get embeddings for each feature
        deep_vectors = []
        linear_values = []
        
        for f in self.features:
            if f.endswith('_c') or f.endswith('_id'):
                # Categorical features
                deep_emb = self.context_embedding[f](feed_dict[f])
                linear_emb = self.linear_embedding[f](feed_dict[f])
            else:
                # Continuous features
                feat_input = feed_dict[f].float().unsqueeze(-1)
                deep_emb = self.context_embedding[f](feat_input)
                linear_emb = self.linear_embedding[f](feat_input)
            
            # Ensure proper shape: [batch_size, item_num, emb_dim]
            if len(deep_emb.shape) == 2:  # [batch_size, emb_dim]
                deep_emb = deep_emb.unsqueeze(1).repeat(1, item_num, 1)
            if len(linear_emb.shape) == 2:  # [batch_size, 1]
                linear_emb = linear_emb.unsqueeze(1).repeat(1, item_num, 1)
                
            deep_vectors.append(deep_emb)
            linear_values.append(linear_emb)
        
        # Stack embeddings: [batch_size, item_num, feature_num, emb_dim]
        deep_vectors = torch.stack(deep_vectors, dim=-2)
        
        # Concatenate linear values: [batch_size, item_num, feature_num]
        linear_values = torch.cat(linear_values, dim=-1)
        
        return deep_vectors, linear_values
    
    def forward(self, feed_dict):
        """
        Forward pass for WideDeep
        
        Args:
            feed_dict: Dictionary containing feature tensors
            
        Returns:
            dict with 'prediction' key containing logits
        """
        # Get embeddings for both components
        deep_vectors, linear_values = self._get_embeddings(feed_dict)
        
        # Wide component: linear combination + bias
        wide_prediction = self.overall_bias + linear_values.sum(dim=-1)
        
        # Deep component: flatten and pass through MLP
        deep_vector = deep_vectors.flatten(start_dim=-2)  # [batch_size, item_num, feature_num * emb_dim]
        deep_prediction = self.deep_layers(deep_vector).squeeze(dim=-1)
        
        # Combine wide and deep predictions
        predictions = wide_prediction + deep_prediction
        
        return {'prediction': predictions}
