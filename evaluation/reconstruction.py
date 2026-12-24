"""Evaluation of Autoencoder reconstruction quality."""
import torch
import torch.nn.functional as F
from typing import Dict, Any

def evaluate_ae_reconstruction(autoencoder, embedding_matrix, batch_size=256) -> Dict[str, float]:
    """Evaluate AE reconstruction quality on embedding matrix."""
    autoencoder.eval()
    num_embeddings = embedding_matrix.size(0)
    total_mse = 0.0
    total_cosine = 0.0
    total_rel_err = 0.0
    
    with torch.no_grad():
        for i in range(0, num_embeddings, batch_size):
            batch = embedding_matrix[i:i+batch_size]
            z = autoencoder.encode(batch)
            reconstructed = autoencoder.decode(z)
            
            mse = F.mse_loss(reconstructed, batch, reduction='sum').item()
            total_mse += mse
            
            cosine = F.cosine_similarity(reconstructed, batch, dim=-1).sum().item()
            total_cosine += cosine
            
            rel_err = torch.norm(batch - reconstructed, dim=-1) / (torch.norm(batch, dim=-1) + 1e-8)
            total_rel_err += rel_err.sum().item()
            
    avg_mse = total_mse / num_embeddings
    avg_cosine = total_cosine / num_embeddings
    avg_rel_err = total_rel_err / num_embeddings
    
    results = {
        'mse': avg_mse,
        'cosine_similarity': avg_cosine,
        'relative_error': avg_rel_err
    }
    
    print("AE Reconstruction Results:")
    print(f"MSE: {avg_mse:.6f}")
    print(f"Cosine Similarity: {avg_cosine:.4f}")
    print(f"Relative Error: {avg_rel_err:.4f}")
    
    return results

def evaluate_layer_reconstruction(autoencoder, teacher, dataloader, num_batches=100) -> Dict[int, Dict[str, float]]:
    """Evaluate if embedding-trained AE works on hidden states."""
    autoencoder.eval()
    teacher.eval()
    
    layer_metrics = {l: {'mse': 0.0, 'cosine': 0.0} for l in range(teacher.num_layers)}
    batch_count = 0
    
    with torch.no_grad():
        for batch in dataloader:
            if batch_count >= num_batches:
                break
                
            input_ids, attention_mask = batch['input_ids'], batch['attention_mask']
            if torch.cuda.is_available():
                input_ids = input_ids.cuda()
                attention_mask = attention_mask.cuda()
                
            hidden_states = teacher.get_hidden_states(input_ids, attention_mask)
            
            for l in range(teacher.num_layers):
                H_l = hidden_states[l]
                Z_l = autoencoder.encode(H_l)
                H_l_prime = autoencoder.decode(Z_l)
                
                # Reshape to 2D for metrics computation
                H_l_flat = H_l.view(-1, H_l.size(-1))
                H_l_prime_flat = H_l_prime.view(-1, H_l_prime.size(-1))
                
                mse = F.mse_loss(H_l_prime_flat, H_l_flat).item()
                cosine = F.cosine_similarity(H_l_prime_flat, H_l_flat, dim=-1).mean().item()
                
                layer_metrics[l]['mse'] += mse
                layer_metrics[l]['cosine'] += cosine
                
            batch_count += 1
            
    # Average over batches
    for l in range(teacher.num_layers):
        layer_metrics[l]['mse'] /= batch_count
        layer_metrics[l]['cosine'] /= batch_count
        
    return layer_metrics
