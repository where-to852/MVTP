"""
Token Clustering Strategies

Implementations of token clustering and merging strategies.
"""

import torch
import torch.nn.functional as F
import logging
from typing import Dict, Any

# Strategy registry import
from ablation_experiments.core.strategy_registry import ClusteringStrategy

logger = logging.getLogger(__name__)


class OriginalClusteringStrategy(ClusteringStrategy):
    """Default token clustering strategy."""
    
    def __init__(self, cluster_size=32):
        self.cluster_size = cluster_size
    
    def get_name(self) -> str:
        return "original"
    
    def cluster_tokens(self, tokens, keys, **kwargs) -> torch.Tensor:
        """Apply the default token clustering method."""
        # Extract required arguments
        non_topk = kwargs.get('non_topk')
        non_topk_keys = kwargs.get('non_topk_keys')
        tokens_attn = kwargs.get('tokens_attn')
        non_topk_attn = kwargs.get('non_topk_attn')
        tokens_text_score = kwargs.get('tokens_text_score')
        non_topk_text_score = kwargs.get('non_topk_text_score')
        
        if any(x is None for x in [non_topk, non_topk_keys, tokens_attn, non_topk_attn]):
            logger.error("OriginalClusteringStrategy missing required parameters")
            return tokens
        
        # Normalize keys
        keys_norm = F.normalize(keys, p=2, dim=-1)
        non_topk_keys_norm = F.normalize(non_topk_keys, p=2, dim=-1)
        
        B, left_tokens, C = tokens.size()
        updated_tokens = torch.zeros_like(tokens)
        
        for b in range(B):
            for i in range(left_tokens):
                # Key of the current anchor token
                current_key = keys_norm[b, i, :].unsqueeze(0).unsqueeze(0)
                
                # Keys and features of remaining tokens
                before_i_keys = keys_norm[b, :i, :].unsqueeze(0)
                after_i_keys = keys_norm[b, i + 1:, :].unsqueeze(0)
                
                before_i_tokens = tokens[b, :i, :].unsqueeze(0)
                after_i_tokens = tokens[b, i + 1:, :].unsqueeze(0)
                
                # Concatenate remaining tokens
                rest_tokens = torch.cat([before_i_tokens, after_i_tokens, non_topk[b, :, :].unsqueeze(0)], dim=1)
                rest_keys = torch.cat([before_i_keys, after_i_keys, non_topk_keys_norm[b, :, :].unsqueeze(0)], dim=1)
                
                # Compute attention weights
                before_i_attn = tokens_attn[b, :i].unsqueeze(0)
                after_i_attn = tokens_attn[b, i + 1:].unsqueeze(0)
                rest_attn = torch.cat([before_i_attn, after_i_attn, non_topk_attn[b, :].unsqueeze(0)], dim=1)
                
                # Compute cosine similarity
                cos_sim_matrix = torch.bmm(current_key, rest_keys.transpose(1, 2))
                
                # Text similarity scores
                if tokens_text_score is not None and non_topk_text_score is not None:
                    before_i_text = tokens_text_score[b, :i].unsqueeze(0)
                    after_i_text = tokens_text_score[b, i + 1:].unsqueeze(0)
                    rest_text_scores = torch.cat([before_i_text, after_i_text, non_topk_text_score[b, :].unsqueeze(0)], dim=1)
                    
                    # Combine key similarity and text relevance
                    combined_scores = cos_sim_matrix + rest_text_scores.unsqueeze(0)
                else:
                    combined_scores = cos_sim_matrix
                
                # Select top-k most similar tokens to cluster
                cluster_size = min(self.cluster_size, rest_tokens.shape[1])
                _, cluster_indices = torch.topk(combined_scores, k=cluster_size, dim=2, largest=True)
                
                # Gather clustered tokens and weights
                cluster_tokens = rest_tokens[:, cluster_indices.squeeze(), :]
                cluster_weights = rest_attn[:, cluster_indices.squeeze()].unsqueeze(-1)
                
                # Weighted average
                weighted_avg = torch.sum(cluster_tokens * cluster_weights, dim=1)
                updated_center = weighted_avg + tokens[b, i, :]
                updated_tokens[b, i, :] = updated_center
        
        # Aggregate remaining non-top-k tokens
        if non_topk is not None and non_topk_attn is not None:
            extra_token = torch.sum(non_topk * non_topk_attn.unsqueeze(-1), dim=1, keepdim=True)
            updated_tokens = torch.cat([updated_tokens, extra_token], dim=1)
        
        return updated_tokens
