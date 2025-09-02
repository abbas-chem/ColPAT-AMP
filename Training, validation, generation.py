import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
import Levenshtein
import matplotlib.pyplot as plt
from collections import Counter
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os
from functools import partial
import math
import esm 

# ----------------------
# Custom Vocabulary
# ----------------------
special_tokens = ['<pad>', '<start>', '<eos>', '<unk>']
amino_acids = list("ACDEFGHIKLMNPQRSTVWY")

idx_to_token_list = special_tokens + amino_acids
token_to_idx = {tok: i for i, tok in enumerate(idx_to_token_list)}
idx_to_token = {i: tok for tok, i in token_to_idx.items()}

pad_idx = token_to_idx['<pad>']
start_idx = token_to_idx['<start>']
eos_idx = token_to_idx['<eos>']
unk_idx = token_to_idx['<unk>'] 


VOCAB_SIZE = len(token_to_idx)


class MockESMModel(nn.Module):
    def __init__(self, output_dim=320, vocab_size=VOCAB_SIZE):
        super().__init__()
        self.output_dim = output_dim
        
        self.mock_embedding_layer = nn.Embedding(vocab_size, output_dim)

    def forward(self, tokens, repr_layers=None, return_contacts=False):
        mock_per_token_features = self.mock_embedding_layer(tokens) # (batch_size, seq_len, output_dim)
        representations = {6: mock_per_token_features}
        return {"representations": representations}


esm_model = None
esm_alphabet = None

try:
    import esm
    
    esm_model, esm_alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    print("ESM-2 model loaded.")
except ImportError:
    print("Warning: 'fair-esm' library not found. Using a MockESMModel. "
          "Install with 'pip install fair-esm' for full functionality.")
    
    esm_model = MockESMModel(vocab_size=VOCAB_SIZE)
    esm_alphabet = esm.data.Alphabet.from_tokens(idx_to_token_list)



warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

warnings.filterwarnings("ignore", category=UserWarning, module='torch.nn.functional', message="Support for mismatched key_padding_mask and attn_mask is deprecated.*")

# ----------------------
# Reproducibility
# ----------------------
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED) 

def set_random_seeds(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    np.random.seed(seed)
    random.seed(seed)

set_random_seeds(SEED) 


print("Custom token_to_idx keys:", list(token_to_idx.keys()))
print(f"pad_idx = {pad_idx}, start_idx = {start_idx}, eos_idx = {eos_idx}, unk_idx = {unk_idx}")
print("\n Token to Index Mapping:")
for token, idx in token_to_idx.items():
    print(f"{token:10} → {idx}")
print(f" EOS token index: {eos_idx} -> '{idx_to_token[eos_idx]}'")

# ----------------------
# Helper Functions 
# ----------------------
def _generate_square_subsequent_mask_float(sz: int, device: torch.device):
    """Generates a square mask for the sequence where positions are masked if they
    are after the current position, typically used for decoder self-attention.
    The masked elements are set to float('-inf')."""
    mask = (torch.triu(torch.ones(sz, sz, device=device)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask

class PositionalEncoding(nn.Module):
    """
    Implements the sine and cosine positional encoding as described in
    'Attention Is All You Need' for Transformer models.
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, embedding_dim).
        Returns:
            torch.Tensor: Input tensor with positional encoding added.
        """
        
        return x + self.pe[:x.size(1), :].transpose(0, 1) 


# ----------------------
# ('unconditioned' data loading)
# ----------------------
class AMPDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, token_to_idx, pad_idx, eos_idx, max_len, properties_cols=None, is_unconditioned: bool = False):
        """
        Initializes the AMPDataset.

        Args:
            csv_path (str): Path to the CSV file containing sequence and properties data.
            token_to_idx (dict): Mapping from amino acid token to its integer index.
            pad_idx (int): Index for the padding token.
            eos_idx (int): Index for the end-of-sequence token.
            max_len (int): The maximum sequence length (including <start> and <eos>)
                             that sequences will be truncated/padded to.
            properties_cols (list, optional): List of column names for physicochemical properties.
                             If None, no physicochemical properties are loaded.
            is_unconditioned (bool): If True, forces properties_cols to None and returns
                             dummy zeros for properties and lengths in __getitem__.
        """
        self.df = pd.read_csv(csv_path)
        self.token_to_idx = token_to_idx
        self.pad_idx = pad_idx
        self.eos_idx = eos_idx
        self.max_len = max_len

        self.is_unconditioned = is_unconditioned
        if self.is_unconditioned:
            self.properties_cols = [] 
            print(f"AMPDataset configured for unconditioned data loading from {csv_path}.")
        else:
            self.properties_cols = properties_cols if properties_cols is not None else []


        
        subset_cols_to_check = ['sequence'] + self.properties_cols
        self.df = self.df.dropna(subset=subset_cols_to_check).copy()

        self.sequences = self.df['sequence'].tolist()
        self.encoded_sequences = [self._encode_sequence(seq) for seq in self.sequences]

        self.all_physchem_properties_raw = None
        self.all_sequence_lengths_raw = None

        if not self.is_unconditioned and self.properties_cols:
            self.all_physchem_properties_raw = torch.tensor(
                self.df[self.properties_cols].values.astype(np.float32),
                dtype=torch.float32
            )
            self.all_sequence_lengths_raw = (self.df["sequence"].str.len() + 2).values 

    def _encode_sequence(self, seq, add_special_tokens=True):
        """Helper method to convert a string sequence into a list of token indices."""
        tokens = [self.token_to_idx.get(token, self.token_to_idx["<unk>"]) for token in seq]
        if add_special_tokens:
            tokens = [self.token_to_idx["<start>"]] + tokens + [self.token_to_idx["<eos>"]]
        return tokens

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        full_encoded_seq = self.encoded_sequences[idx]

        
        truncated_seq = list(full_encoded_seq)

        if not truncated_seq or truncated_seq[0] != self.token_to_idx['<start>']:
            truncated_seq = [self.token_to_idx['<start>']] + truncated_seq

        if self.eos_idx in truncated_seq:
            eos_pos = truncated_seq.index(self.eos_idx)
            truncated_seq = truncated_seq[:min(eos_pos + 1, self.max_len)]
        else:
            truncated_seq = truncated_seq[:self.max_len - 1]
            truncated_seq.append(self.eos_idx)

        if len(truncated_seq) < self.max_len:
            truncated_seq.extend([self.pad_idx] * (self.max_len - len(truncated_seq)))

        if len(truncated_seq) != self.max_len:
            truncated_seq = truncated_seq[:self.max_len]
            if truncated_seq[-1] not in [self.eos_idx, self.pad_idx, self.token_to_idx['<start>']]:
                truncated_seq[-1] = self.eos_idx

        input_tokens_tensor = torch.tensor(truncated_seq[:-1], dtype=torch.long)
        target_tokens_tensor = torch.tensor(truncated_seq[1:], dtype=torch.long)

        
        if self.is_unconditioned:
            
            current_physchem_properties_raw = torch.zeros(
                len(self.properties_cols) if self.properties_cols else 0, dtype=torch.float32
            )
            raw_seq_length_tensor = torch.zeros(1, dtype=torch.float32)
        else:
            
            current_physchem_properties_raw = self.all_physchem_properties_raw[idx] \
                                            if self.all_physchem_properties_raw is not None \
                                            else torch.zeros(len(self.properties_cols), dtype=torch.float32)
            raw_seq_length_tensor = torch.tensor(self.all_sequence_lengths_raw[idx], dtype=torch.float32).unsqueeze(0)

        return input_tokens_tensor, target_tokens_tensor, current_physchem_properties_raw, raw_seq_length_tensor, self.sequences[idx]


    @staticmethod
    def collate_fn(batch, pad_idx, property_scaler, length_scaler, is_unconditioned_batch: bool):
    
        input_tokens_batch, target_tokens_batch, physchem_properties_raw_batch, raw_lengths_batch, raw_sequences_batch = zip(*batch)


        input_tokens_padded = torch.stack(input_tokens_batch)
        target_tokens_padded = torch.stack(target_tokens_batch)

        if is_unconditioned_batch:
           
            combined_conditioned_features = torch.zeros(
                input_tokens_padded.size(0), 1, dtype=torch.float32
            )
        else:
            physchem_properties_stacked_raw = torch.stack(physchem_properties_raw_batch)
            raw_lengths_stacked = torch.cat(raw_lengths_batch, dim=0)

            # Scale properties and lengths
            physchem_properties_scaled_np = property_scaler.transform(physchem_properties_stacked_raw.cpu().numpy())
            physchem_properties_scaled = torch.tensor(
                physchem_properties_scaled_np,
                dtype=torch.float32,
                device=physchem_properties_stacked_raw.device
            )

            lengths_scaled_np = length_scaler.transform(raw_lengths_stacked.cpu().numpy().reshape(-1, 1))
            lengths_scaled = torch.tensor(
                lengths_scaled_np,
                dtype=torch.float32,
                device=raw_lengths_stacked.device
            )

            
            combined_conditioned_features = torch.cat(
                [physchem_properties_scaled, lengths_scaled], dim=-1
            )

        return (
            input_tokens_padded,
            target_tokens_padded,
            combined_conditioned_features,
            raw_sequences_batch 
        )

# ----------------------
# (conditioned training)
# ----------------------
class TransformerDecoderOnly(nn.Module):
    def __init__(
        self,
        esm_model,
        esm_alphabet, 
        embedding_dim,
        vocab_size,
        pad_idx,
        property_dim,
        length_dim,
        num_decoder_layers=8,
        nhead=4,
        dropout=0.2,
        max_seq_len_decoder=64
    ):
        super().__init__()
        self.esm_model = esm_model
        self.esm_alphabet = esm_alphabet 
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.property_dim = property_dim
        self.length_dim = length_dim
        self.max_seq_len_decoder = max_seq_len_decoder

        self.NEG_INF = -1e9

        for p in self.esm_model.parameters():
            p.requires_grad = False

        self.esm_output_dim = 320
        self.esm_to_embed = nn.Linear(self.esm_output_dim, embedding_dim)

        self.property_fc = nn.Linear(self.property_dim, embedding_dim // 2)
        self.length_fc = nn.Linear(self.length_dim, embedding_dim // 2)

        self.combined_cond_proj = nn.Linear(embedding_dim * 2, embedding_dim)

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(embedding_dim, max_len=max_seq_len_decoder)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.output_fc = nn.Linear(embedding_dim, vocab_size)

        self._init_weights()


    def _init_weights(self, verbose=False):
        """Initializes linear layer and embedding weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].fill_(0)
        if verbose:
            print("Weights initialized.")

    @staticmethod
    def top_k_logits(logits, k, neg_inf_val):
        """Applies Top-K sampling to logits."""
        if k is None or k == 0:
            return logits
        values, _ = torch.topk(logits, k)
        min_values = values[:, -1].unsqueeze(-1)
        return torch.where(logits < min_values, torch.full_like(logits, neg_inf_val), logits)

    @staticmethod
    def top_p_logits(logits, p, neg_inf_val):
        """Applies Top-P (nucleus) sampling to logits."""
        if p is None or p == 1.0:
            return logits
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_inf = torch.zeros_like(logits, dtype=torch.bool, device=logits.device)
        indices_to_inf.scatter_(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_inf] = neg_inf_val
        return logits

    def forward(self, tokens: torch.Tensor, combined_conditioned_features: torch.Tensor, raw_sequences: list, tgt_mask=None, tgt_key_padding_mask=None):
        device = tokens.device
        batch_size, seq_len = tokens.size()

        properties = combined_conditioned_features[:, :self.property_dim]
        lengths_scaled = combined_conditioned_features[:, self.property_dim:]

        if torch.isnan(properties).any() or torch.isinf(properties).any():
            raise ValueError(f" NaN/Inf in properties in forward: {properties}")
        if torch.isnan(lengths_scaled).any() or torch.isinf(lengths_scaled).any():
            raise ValueError(f" NaN/Inf in lengths_scaled in forward: {lengths_scaled}")
        
        
        batch_converter = self.esm_alphabet.get_batch_converter()
        
        esm_labels, esm_strs, esm_tokens = batch_converter([(str(i), seq) for i, seq in enumerate(raw_sequences)])
        esm_tokens = esm_tokens.to(device)
        
        with torch.no_grad():
            
            results = self.esm_model(esm_tokens, repr_layers=[6], return_contacts=False)
            
            feats = results["representations"][6]

            attention_mask = (esm_tokens != self.esm_alphabet.padding_idx).unsqueeze(-1).type_as(feats)
            masked_feats = feats * attention_mask
            summed = masked_feats.sum(dim=1)
            counts = attention_mask.sum(dim=1).clamp(min=1).type_as(feats)
            esm_summary = summed / counts

        if torch.isnan(esm_summary).any() or torch.isinf(esm_summary).any():
            raise ValueError(f" NaN/Inf in esm_summary: {esm_summary}")

        esm_emb = self.esm_to_embed(esm_summary)
        if torch.isnan(esm_emb).any() or torch.isinf(esm_emb).any():
            raise ValueError(f" NaN/Inf in esm_emb: {esm_emb}")

        prop_emb = self.property_fc(properties)
        if torch.isnan(prop_emb).any() or torch.isinf(prop_emb).any():
            raise ValueError(f" NaN/Inf in prop_emb: {prop_emb}")

        length_emb = self.length_fc(lengths_scaled)
        if torch.isnan(length_emb).any() or torch.isinf(length_emb).any():
            raise ValueError(f" NaN/Inf in length_emb: {length_emb}")


        memory_input = torch.cat([esm_emb, prop_emb, length_emb], dim=-1)
        if torch.isnan(memory_input).any() or torch.isinf(memory_input).any():
            raise ValueError(f" NaN/Inf in memory_input (after concat): {memory_input}")

        memory = self.combined_cond_proj(memory_input)
        if torch.isnan(memory).any() or torch.isinf(memory).any():
            raise ValueError(f" NaN/Inf in memory (after combined_cond_proj): {memory}")

        memory_for_decoder = memory.unsqueeze(1)

        tgt = tokens
        if tgt.size(1) == 0:
            print("Warning: Decoder target sequence is empty (e.g., input was just <start>). Returning empty logits.")
            return torch.full((batch_size, 0, self.vocab_size), self.NEG_INF, device=device)

        tgt_emb = self.embedding(tgt)
        if torch.isnan(tgt_emb).any() or torch.isinf(tgt_emb).any():
            raise ValueError(f" NaN/Inf in tgt_emb (after embedding, before PE): {tgt_emb}")

        tgt_emb = self.positional_encoding(tgt_emb)
        if torch.isnan(tgt_emb).any() or torch.isinf(tgt_emb).any():
            raise ValueError(f" NaN/Inf in tgt_emb (after PE): {tgt_emb}")

        if tgt_mask is None:
            tgt_mask = _generate_square_subsequent_mask_float(seq_len, device=device)

        if tgt_key_padding_mask is None:
            tgt_key_padding_mask = (tokens == self.pad_idx)

        if (tokens == self.pad_idx).all(dim=1).any():
            problematic_batches = torch.where((tokens == self.pad_idx).all(dim=1))[0]
            print(f" WARNING: Batch {problematic_batches.tolist()} has fully masked target sequences. This can lead to NaNs.")

        memory_mask = None
        memory_key_padding_mask = None

        dec_out = self.decoder(
            tgt=tgt_emb,
            memory=memory_for_decoder,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=None
        )
        if torch.isnan(dec_out).any() or torch.isinf(dec_out).any():
            raise ValueError(f" NaN/Inf in decoder output: {dec_out}")

        logits = self.output_fc(dec_out)
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise ValueError(f" NaN/Inf in output_fc logits: {logits}")

        return logits

    @torch.no_grad()
    def decode(
        self,
        properties: torch.Tensor, 
        lengths_scaled: torch.Tensor, 
        start_token_idx: int,
        eos_token_idx: int,
        pad_idx: int,
        max_gen_len: int, 
        min_gen_len_aa: int = 1, 
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None
    ):
        """
        Generates sequences given physicochemical properties and desired lengths.
        """
        self.eval()
        device = properties.device 
        batch_size = properties.size(0)

        prop_emb = self.property_fc(properties)
        length_emb = self.length_fc(lengths_scaled)

        dummy_esm_emb = torch.zeros(batch_size, self.esm_to_embed.out_features, device=device)

        combined_cond_input_gen = torch.cat([dummy_esm_emb, prop_emb, length_emb], dim=-1)
        memory = self.combined_cond_proj(combined_cond_input_gen).unsqueeze(1) 

        generated = torch.full((batch_size, max_gen_len), pad_idx, dtype=torch.long, device=device)
        generated[:, 0] = start_token_idx

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        print(f"\n--- Starting Generation Loop (max_gen_len={max_gen_len}, min_gen_len_aa={min_gen_len_aa}) ---")
        print(f"Batch size: {batch_size}")
        print(f"EOS Token: {eos_token_idx}, PAD Token: {pad_idx}, START Token: {start_token_idx}")


        for t in range(1, max_gen_len):
            if finished.all():
                print(f"All sequences in batch are finished at step {t-1}. Breaking loop.")
                break

            tgt_input = generated[:, :t]

            if tgt_input.size(1) == 0:
                print(f"Warning: Decoder input sequence is empty at step {t}. Skipping step.")
                continue

            tgt_emb = self.embedding(tgt_input)
            tgt_emb = self.positional_encoding(tgt_emb)

            tgt_mask = _generate_square_subsequent_mask_float(tgt_emb.size(1), device=device)
            tgt_key_padding_mask = (tgt_input == pad_idx)

            out = self.decoder(
                tgt=tgt_emb,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_mask=None,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=None
            )

            logits = self.output_fc(out[:, -1, :])

            logits = logits / max(temperature, 1e-8)

            logits[:, pad_idx] = self.NEG_INF
            
            
            print(f"DEBUG in decode (conditioned): t={t}, min_gen_len_aa={min_gen_len_aa}, type: {type(min_gen_len_aa)}")
           
            
            if t < (min_gen_len_aa + 1):
                logits[:, eos_token_idx] = self.NEG_INF

            if top_k is not None:
                logits = self.top_k_logits(logits, top_k, self.NEG_INF)
            if top_p is not None:
                logits = self.top_p_logits(logits, top_p, self.NEG_INF)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(1)

            generated[~finished, t] = next_token[~finished]

            finished_this_step = (next_token == eos_token_idx)
            finished = finished | finished_this_step 

        print(f"--- Generation Loop Finished. Total steps: {t} ---")

        final_sequences_tensor = generated.clone()
        for i in range(batch_size):
            seq_list = final_sequences_tensor[i].tolist()
            try:
                eos_pos = seq_list.index(eos_token_idx)
                if eos_pos + 1 < max_gen_len:
                    final_sequences_tensor[i, eos_pos + 1:] = pad_idx
            except ValueError:
                if final_sequences_tensor[i, -1] not in [eos_token_idx, pad_idx, start_token_idx]:
                    final_sequences_tensor[i, -1] = eos_token_idx

        return final_sequences_tensor

# ----------------------
# (ablation study)
# ----------------------
class TransformerDecoderOnlyUnconditioned(nn.Module):
    """
    A Transformer Decoder-Only model for protein sequence generation,
    without ESM-2 embeddings, physicochemical properties, or length conditioning.
    It uses a single learned context vector as its 'memory'.
    """
    def __init__(
        self,
        embedding_dim, 
        vocab_size, 
        pad_idx, 
        num_decoder_layers=8, 
        nhead=4, 
        dropout=0.2, 
        max_seq_len_decoder=64 
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.max_seq_len_decoder = max_seq_len_decoder

        self.NEG_INF = -1e9

        
        self.learned_memory = nn.Parameter(torch.randn(1, 1, embedding_dim)) 

        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        
        self.positional_encoding = PositionalEncoding(embedding_dim, max_len=max_seq_len_decoder)

        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        
        self.output_fc = nn.Linear(embedding_dim, vocab_size)

        self._init_weights()

    def _init_weights(self, verbose=False):
        """Initializes linear layer and embedding weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].fill_(0)
        
        nn.init.xavier_uniform_(self.learned_memory)
        if verbose:
            print("Unconditioned Model Weights initialized.")

    @staticmethod
    def top_k_logits(logits, k, neg_inf_val):
        
        if k is None or k == 0:
            return logits
        values, _ = torch.topk(logits, k)
        min_values = values[:, -1].unsqueeze(-1)
        return torch.where(logits < min_values, torch.full_like(logits, neg_inf_val), logits)

    @staticmethod
    def top_p_logits(logits, p, neg_inf_val):
        
        if p is None or p == 1.0:
            return logits
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_inf = torch.zeros_like(logits, dtype=torch.bool, device=logits.device)
        indices_to_inf.scatter_(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_inf] = neg_inf_val
        return logits


    def forward(self, tokens: torch.Tensor, combined_conditioned_features: torch.Tensor, tgt_mask=None, tgt_key_padding_mask=None):
        """
        Forward pass for training the unconditioned model.
        `combined_conditioned_features` is accepted but ignored.
        """
        device = tokens.device
        batch_size, seq_len = tokens.size()

        
        memory_for_decoder = self.learned_memory.repeat(batch_size, 1, 1) 

        tgt = tokens
        if tgt.size(1) == 0:
            print("Warning: Decoder target sequence is empty (e.g., input was just <start>). Returning empty logits.")
            return torch.full((batch_size, 0, self.vocab_size), self.NEG_INF, device=device)

        tgt_emb = self.embedding(tgt)
        if torch.isnan(tgt_emb).any() or torch.isinf(tgt_emb).any():
            raise ValueError(f" NaN/Inf in tgt_emb (after embedding, before PE): {tgt_emb}")

        tgt_emb = self.positional_encoding(tgt_emb)
        if torch.isnan(tgt_emb).any() or torch.isinf(tgt_emb).any():
            raise ValueError(f" NaN/Inf in tgt_emb (after PE): {tgt_emb}")

        if tgt_mask is None:
            tgt_mask = _generate_square_subsequent_mask_float(seq_len, device=device)

        if tgt_key_padding_mask is None:
            tgt_key_padding_mask = (tokens == self.pad_idx)

        if (tokens == self.pad_idx).all(dim=1).any():
            problematic_batches = torch.where((tokens == self.pad_idx).all(dim=1))[0]
            print(f" WARNING: Batch {problematic_batches.tolist()} has fully masked target sequences. This can lead to NaNs.")

        
        memory_mask = None
        memory_key_padding_mask = None

        dec_out = self.decoder(
            tgt=tgt_emb,
            memory=memory_for_decoder,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=None
        )
        if torch.isnan(dec_out).any() or torch.isinf(dec_out).any():
            raise ValueError(f" NaN/Inf in decoder output: {dec_out}")

        logits = self.output_fc(dec_out)
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise ValueError(f" NaN/Inf in output_fc logits: {logits}")

        return logits

    @torch.no_grad()
    def decode(
        self,
        
        properties: torch.Tensor,
        lengths_scaled: torch.Tensor,
        start_token_idx: int,
        eos_token_idx: int,
        pad_idx: int,
        max_gen_len: int,
        min_gen_len_aa: int = 1,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None
    ):
        """
        Generates sequences without any conditioning inputs.
        """
        self.eval()
        device = self.learned_memory.device 
        batch_size = properties.size(0) 

        
        memory = self.learned_memory.repeat(batch_size, 1, 1) 

        generated = torch.full((batch_size, max_gen_len), pad_idx, dtype=torch.long, device=device)
        generated[:, 0] = start_token_idx

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        print(f"\n--- Starting UNCONDITIONED Generation Loop (max_gen_len={max_gen_len}, min_gen_len_aa={min_gen_len_aa}) ---")
        print(f"Batch size: {batch_size}")
        print(f"EOS Token: {eos_token_idx}, PAD Token: {pad_idx}, START Token: {start_token_idx}")


        for t in range(1, max_gen_len):
            if finished.all():
                print(f"All sequences in batch are finished at step {t-1}. Breaking loop.")
                break

            tgt_input = generated[:, :t]

            if tgt_input.size(1) == 0:
                print(f"Warning: Decoder input sequence is empty at step {t}. Skipping step.")
                continue

            tgt_emb = self.embedding(tgt_input)
            tgt_emb = self.positional_encoding(tgt_emb)

            tgt_mask = _generate_square_subsequent_mask_float(tgt_emb.size(1), device=device)
            tgt_key_padding_mask = (tgt_input == pad_idx)

            out = self.decoder(
                tgt=tgt_emb,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_mask=None,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=None
            )

            logits = self.output_fc(out[:, -1, :])

            logits = logits / max(temperature, 1e-8)

            logits[:, pad_idx] = self.NEG_INF

            
            print(f"DEBUG in decode (unconditioned): t={t}, min_gen_len_aa={min_gen_len_aa}, type: {type(min_gen_len_aa)}")
            

            
            if t < (min_gen_len_aa + 1): 
                logits[:, eos_token_idx] = self.NEG_INF

            if top_k is not None:
                logits = self.top_k_logits(logits, top_k, self.NEG_INF)
            if top_p is not None:
                logits = self.top_p_logits(logits, top_p, self.NEG_INF)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(1)

            generated[~finished, t] = next_token[~finished]

            finished_this_step = (next_token == eos_token_idx)
            finished = finished | finished_this_step # Corrected typo

        print(f"--- Generation Loop Finished. Total steps: {t} ---")

        final_sequences_tensor = generated.clone()
        for i in range(batch_size):
            seq_list = final_sequences_tensor[i].tolist()
            try:
                eos_pos = seq_list.index(eos_token_idx)
                if eos_pos + 1 < max_gen_len:
                    final_sequences_tensor[i, eos_pos + 1:] = pad_idx
            except ValueError:
                if final_sequences_tensor[i, -1] not in [eos_token_idx, pad_idx, start_token_idx]:
                    final_sequences_tensor[i, -1] = eos_token_idx

        return final_sequences_tensor


# ----------------------
# Reconstruction Loss and Accuracy
# ----------------------
def recon_loss_fn(logits, target, pad_idx):
    """
    Calculates reconstruction loss, handling potential length mismatches for sequence padding.
    """
    if logits.size(1) > target.size(1):
        logits = logits[:, :target.size(1), :]
    elif logits.size(1) < target.size(1):
        target = target[:, :logits.size(1)]

    logits_flat = logits.reshape(-1, logits.size(-1))
    target_flat = target.contiguous().view(-1)
    loss = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction='mean')(logits_flat, target_flat)
    return loss

def calculate_accuracy(logits, target, pad_idx):
    """
    Calculates token-level accuracy, ignoring padding tokens.
    """
    if logits.size(1) > target.size(1):
        logits = logits[:, :target.size(1), :]
    elif logits.size(1) < target.size(1):
        target = target[:, :logits.size(1)]

    _, predicted_tokens = torch.max(logits, dim=-1)
    mask = (target != pad_idx)
    correct_predictions = (predicted_tokens == target) & mask
    total_predictions = mask.sum().item()
    correct_count = correct_predictions.sum().item()

    return correct_count / total_predictions if total_predictions > 0 else 0.0

@torch.no_grad()
def validate_model(model, dataloader, device, pad_idx, property_scaler, length_scaler, is_unconditioned_model: bool):
    """
    Evaluates the model on a validation or test set.
    Now accepts a flag if the model is unconditioned, to adjust collate_fn call.
    """
    model.eval()
    total_loss = 0
    total_accuracy = 0
    num_batches = 0
    val_pbar = tqdm(dataloader, desc="Validating")

    
    dataloader.collate_fn = partial(AMPDataset.collate_fn, pad_idx=pad_idx,
                                     property_scaler=property_scaler,
                                     length_scaler=length_scaler,
                                     is_unconditioned_batch=is_unconditioned_model)

    with torch.no_grad():
        for input_tokens, target_tokens, combined_conditioned_features, raw_sequences in val_pbar:
            input_tokens = input_tokens.to(device)
            target_tokens = target_tokens.to(device)
            combined_conditioned_features = combined_conditioned_features.to(device)

            
            if is_unconditioned_model:
                
                logits = model(input_tokens, combined_conditioned_features)
            else:
                
                logits = model(input_tokens, combined_conditioned_features, raw_sequences=raw_sequences)
            

            loss = recon_loss_fn(logits, target_tokens, pad_idx)
            accuracy = calculate_accuracy(logits, target_tokens, pad_idx)

            total_loss += loss.item()
            total_accuracy += accuracy
            num_batches += 1

            val_pbar.set_postfix(Loss=f"{loss.item():.4f}", Accuracy=f"{accuracy:.4f}")

    avg_loss = total_loss / num_batches
    avg_accuracy = total_accuracy / num_batches
    return avg_loss, avg_accuracy

# ----------------------
# Training and Validation Loops (MODIFIED for is_unconditioned_model)
# ----------------------
def train_model(
    model,
    train_dataloader,
    val_dataloader,
    optimizer,
    criterion,
    epochs,
    device,
    pad_idx,
    save_path="best_model.pth",
    log_interval=100,
    property_scaler=None,
    length_scaler=None,
    start_idx=None,
    eos_idx=None,
    metrics_csv_path="training_metrics.csv",
    is_unconditioned_model: bool = False 
):
    model.train()
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    checkpoint_dir = os.path.dirname(save_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)

  
   
    train_dataloader.collate_fn = partial(AMPDataset.collate_fn, pad_idx=pad_idx,
                                         property_scaler=property_scaler,
                                         length_scaler=length_scaler,
                                         is_unconditioned_batch=is_unconditioned_model)
    val_dataloader.collate_fn = partial(AMPDataset.collate_fn, pad_idx=pad_idx,
                                        property_scaler=property_scaler,
                                        length_scaler=length_scaler,
                                        is_unconditioned_batch=is_unconditioned_model)


    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        total_accuracy = 0
        num_batches = 0
        train_pbar = tqdm(train_dataloader, desc=f"Epoch {epoch} Training")

        for batch_idx, (input_tokens, target_tokens, combined_conditioned_features, raw_sequences) in enumerate(train_pbar):
            input_tokens = input_tokens.to(device)
            target_tokens = target_tokens.to(device)
            combined_conditioned_features = combined_conditioned_features.to(device)

            optimizer.zero_grad()

            if is_unconditioned_model:
               logits = model(input_tokens, combined_conditioned_features) 
            else:
               logits = model(input_tokens, combined_conditioned_features, raw_sequences=raw_sequences)

            loss = criterion(logits.reshape(-1, logits.size(-1)), target_tokens.reshape(-1))
            accuracy = calculate_accuracy(logits, target_tokens, pad_idx)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_accuracy += accuracy
            num_batches += 1

            if batch_idx % log_interval == 0:
                train_pbar.set_postfix(
                    Loss=f"{loss.item():.4f}",
                    Accuracy=f"{accuracy:.4f}"
                )

        avg_train_loss = total_loss / num_batches
        avg_train_accuracy = total_accuracy / num_batches
        train_losses.append(avg_train_loss)
        train_accuracies.append(avg_train_accuracy)

        
        avg_val_loss, avg_val_accuracy = validate_model(model, val_dataloader, device, pad_idx, property_scaler, length_scaler, is_unconditioned_model)
        val_losses.append(avg_val_loss)
        val_accuracies.append(avg_val_accuracy)

        print(f"Epoch {epoch}: Train Loss = {avg_train_loss:.4f}, Train Acc = {avg_train_accuracy:.4f} | "
              f"Val Loss = {avg_val_loss:.4f}, Val Acc = {avg_val_accuracy:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            
            if is_unconditioned_model:
                model_config_to_save = {
                    'embedding_dim': model.embedding_dim,
                    'num_decoder_layers': model.decoder.num_layers,
                    'nhead': model.decoder.layers[0].self_attn.num_heads,
                    'dropout': model.decoder.layers[0].dropout.p,
                    'max_seq_len_decoder': model.max_seq_len_decoder,
                    'is_unconditioned': True 
                }
            else:
                 model_config_to_save = {
                    'embedding_dim': model.embedding_dim,
                    'property_dim': model.property_dim,
                    'length_dim': model.length_dim,
                    'num_decoder_layers': model.decoder.num_layers,
                    'nhead': model.decoder.layers[0].self_attn.num_heads,
                    'dropout': model.decoder.layers[0].dropout.p,
                    'max_seq_len_decoder': model.max_seq_len_decoder,
                    
                }


            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
                'property_scaler': property_scaler, 
                'length_scaler': length_scaler,     
                'pad_idx': pad_idx,
                'start_idx': start_idx,
                'eos_idx': eos_idx,
                'vocab_size': model.vocab_size,
                'model_config': model_config_to_save
            }, save_path)
            print(f"Model saved to {save_path} with improved validation loss: {best_val_loss:.4f}")

        # Save periodic checkpoints
        if (epoch % save_every_n_epochs == 0) or (epoch == epochs):
            periodic_model_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch:03d}.pth")
            if is_unconditioned_model:
                model_config_to_save = {
                    'embedding_dim': model.embedding_dim,
                    'num_decoder_layers': model.decoder.num_layers,
                    'nhead': model.decoder.layers[0].self_attn.num_heads,
                    'dropout': model.decoder.layers[0].dropout.p,
                    'max_seq_len_decoder': model.max_seq_len_decoder,
                    'is_unconditioned': True
                }
            else:
                 model_config_to_save = {
                    'embedding_dim': model.embedding_dim,
                    'property_dim': model.property_dim,
                    'length_dim': model.length_dim,
                    'num_decoder_layers': model.decoder.num_layers,
                    'nhead': model.decoder.layers[0].self_attn.num_heads,
                    'dropout': model.decoder.layers[0].dropout.p,
                    'max_seq_len_decoder': model.max_seq_len_decoder,
                    
                }
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
                'property_scaler': property_scaler,
                'length_scaler': length_scaler,
                'pad_idx': pad_idx,
                'start_idx': start_idx,
                'eos_idx': eos_idx,
                'vocab_size': model.vocab_size,
                'model_config': model_config_to_save
            }, periodic_model_path)
            print(f"Saved periodic checkpoint: {periodic_model_path}")

    metrics_df = pd.DataFrame({
        'Epoch': list(range(1, epochs + 1)),
        'Train_Loss': train_losses,
        'Val_Loss': val_losses,
        'Train_Accuracy': train_accuracies,
        'Val_Accuracy': val_accuracies
    })
    metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"Training and validation metrics saved to {metrics_csv_path}")
    return train_losses, val_losses, train_accuracies, val_accuracies, property_scaler, length_scaler


@torch.no_grad()
def test_model(
    model,
    test_loader,
    device,
    property_scaler,
    length_scaler,
    save_path="test_metrics.csv",
    pad_idx=None,
    is_unconditioned_model: bool = False 
):
    print("Running test evaluation...")
    model.eval()

    total_recon_loss = 0.0
    total_test_correct_tokens = 0
    total_test_total_tokens = 0

    
    if property_scaler is None or length_scaler is None:
        raise ValueError("property_scaler and length_scaler must be provided and fitted to test_model.")

    
    test_loader.collate_fn = partial(AMPDataset.collate_fn, pad_idx=pad_idx,
                                     property_scaler=property_scaler,
                                     length_scaler=length_scaler,
                                     is_unconditioned_batch=is_unconditioned_model)


    
    try:
        single_input, single_target_orig, combined_conditioned_features_single, raw_sequences_single = next(iter(test_loader))
    except StopIteration:
        print("Warning: Test loader is empty, cannot perform single-batch debug.")
        return pd.DataFrame({"Test Reconstruction Loss": [float("nan")], "Test Reconstruction Accuracy": [float("nan")]})
    except ValueError as e:
        raise ValueError(f"Error unpacking batch in test_model single-batch debug: {e}. "
                         f"Ensure DataLoader yields 3 items (input, target, combined_features).")

    single_input = single_input.to(device)
    single_target = single_target_orig.to(device)
    combined_conditioned_features_single = combined_conditioned_features_single.to(device)

    print("=== Single-batch debug start ===")
    print(f" Input shape: {single_input.shape} any NaN? {torch.isnan(single_input).any().item()} any Inf? {torch.isinf(single_input).any().item()}")
    print(f" Combined Conditioned Features shape: {combined_conditioned_features_single.shape} any NaN? {torch.isnan(combined_conditioned_features_single).any().item()} any Inf? {torch.isinf(combined_conditioned_features_single).any().item()}")

    with torch.no_grad():
        
        if is_unconditioned_model:
            single_logits = model(single_input, combined_conditioned_features_single)
        else:
            single_logits = model(single_input, combined_conditioned_features_single, raw_sequences=raw_sequences_single)


        print(" logits stats: min", torch.min(single_logits).item(), " max", torch.max(single_logits).item(),
              " any NaN?", torch.isnan(single_logits).any().item(), " any Inf?", torch.isinf(single_logits).any().item())
    print("=== Single-batch debug end ===\n")

    # --- Main test loop for metrics ---
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Testing")):
            input_seqs, target_seqs_orig, combined_conditioned_features_batch, raw_sequences_batch = batch


            input_seqs = input_seqs.to(device)
            target_seqs = target_seqs_orig.to(device)
            combined_conditioned_features_batch = combined_conditioned_features_batch.to(device)
            
            raw_sequences_batch = list(raw_sequences_batch)

            if is_unconditioned_model:
               logits = model(input_seqs, combined_conditioned_features_batch)
            else:
               logits = model(input_seqs, combined_conditioned_features_batch, raw_sequences=raw_sequences_batch)


            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f" NaN/Inf in logits during test at batch {batch_idx}!")
                print(f" Logits stats: min={torch.min(logits).item()}, max={torch.max(logits).item()}")
                raise ValueError("NaN/Inf in test logits")

            loss = recon_loss_fn(logits, target_seqs, pad_idx)
            total_recon_loss += loss.item()

            predicted_tokens = torch.argmax(logits, dim=-1)

            min_len = min(predicted_tokens.size(1), target_seqs.size(1))
            predicted_tokens_clipped = predicted_tokens[:, :min_len]
            target_seqs_clipped = target_seqs[:, :min_len]

            mask = (target_seqs_clipped != pad_idx)
            correct_predictions_in_batch = (predicted_tokens_clipped == target_seqs_clipped) & mask

            total_test_correct_tokens += correct_predictions_in_batch.sum().item()
            total_test_total_tokens += mask.sum().item()

    avg_test_loss = total_recon_loss / len(test_loader)
    test_acc = total_test_correct_tokens / total_test_total_tokens if total_test_total_tokens > 0 else 0.0

    metrics_df = pd.DataFrame({
        "Test Reconstruction Loss": [avg_test_loss],
        "Test Reconstruction Accuracy": [test_acc]
    })

    metrics_df.to_csv(save_path, index=False)
    print(f"Test metrics saved to {save_path}")
    print(f"Test Loss: {avg_test_loss:.4f} | Test Acc: {test_acc:.4f}")

    return metrics_df

# ---------------------------------------
# Plots
# ---------------------------------------
def plot_loss_accuracy_curves(train_losses, val_losses, train_accuracies, val_accuracies, filename_loss, filename_acc):
    """Plots and saves loss and accuracy curves."""
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Training Loss')
    plt.plot(epochs, val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(filename_loss, dpi=300)
    plt.close()
    print(f"Loss curve saved to {filename_loss}")

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accuracies, label='Training Accuracy')
    plt.plot(epochs, val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(filename_acc, dpi=300)
    plt.close()
    print(f"Accuracy curve saved to {filename_acc}")

def plot_length_distribution(sequences, title="Sequence Length Distribution", filename=None):
    """
    Plots the distribution of sequence lengths.
    Expects sequences as lists of tokens or strings.
    """
    lengths = [len(seq) for seq in sequences]
    if not lengths:
        print(f"Warning: No sequences to plot for {title}. Skipping plot.")
        return

    min_len = min(lengths)
    max_len = max(lengths)
    bins = range(min_len, max_len + 2)

    plt.figure(figsize=(10, 6))
    plt.hist(lengths, bins=bins, edgecolor='black', align='left', rwidth=0.8)
    plt.xlabel("Sequence Length (amino acids only)")
    plt.ylabel("Count")
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Length distribution plot saved to {filename}")
    else:
        plt.show()

# ---------------------------------------
# Generation and Evaluation Functions 
# ---------------------------------------
def sequences_to_strings(encoded_sequences, idx_to_token, eos_idx, start_idx=None):
    """
    Converts a batch of encoded token sequences (tensors) back to amino acid strings.
    Strips special tokens and padding after the first EOS.
    """
    decoded_sequences = []
    for seq_tensor in encoded_sequences:
        tokens = []
        for token_idx in seq_tensor.tolist():
            if token_idx == eos_idx:
                break
            if start_idx is not None and token_idx == start_idx:
                continue
            if token_idx == pad_idx:
                continue
            tokens.append(idx_to_token[token_idx])
        decoded_sequences.append("".join(tokens))
    return decoded_sequences

def calculate_diversity(sequences, n=3):
    """Calculates n-gram diversity of a list of sequences."""
    all_ngrams = Counter()
    for seq in sequences:
        if len(seq) >= n:
            for i in range(len(seq) - n + 1):
                all_ngrams[seq[i:i+n]] += 1
    total_ngrams = sum(all_ngrams.values())
    unique_ngrams = len(all_ngrams)
    return unique_ngrams / total_ngrams if total_ngrams > 0 else 0.0

def calculate_novelty_score(generated_sequences, reference_sequences):
    """Calculates the proportion of generated sequences not present in the reference set."""
    reference_set = set(reference_sequences)
    novel_count = 0
    if len(generated_sequences) == 0:
        return 0.0
    for seq in generated_sequences:
        if seq not in reference_set:
            novel_count += 1
    return novel_count / len(generated_sequences)

def generate_sequences(
    model,
    num_sequences,
    start_token_idx,
    eos_token_idx,
    pad_idx,
    max_len: int, 
    min_len_aa: int, 
    device,
    property_scaler=None, 
    length_scaler=None, 
    properties_to_condition_on=None, 
    lengths_to_condition_on_raw=None, 
    train_dataset_for_sampling=None,
    batch_size_gen=32,
    temperature=1.0,
    top_k=None,
    top_p=None,
    is_unconditioned_model: bool = False 
):
    """
    Generates a specified number of protein sequences.
    Properties and Lengths can either be explicitly provided or sampled from a training dataset,
    OR are ignored if is_unconditioned_model is True.
    """
    
    print(f"DEBUG: Calling generate_sequences function. is_unconditioned_model: {is_unconditioned_model}")

    model.eval()
    generated_sequences_encoded = []
    generated_raw_physchem_properties = []
    generated_raw_lengths = []
    pbar = tqdm(total=num_sequences, desc="Generating sequences")

    if not is_unconditioned_model and (property_scaler is None or length_scaler is None):
        raise ValueError("property_scaler and length_scaler must be provided for conditioned generation.")
    if is_unconditioned_model and (properties_to_condition_on is not None or lengths_to_condition_on_raw is not None):
        print("Warning: Unconditioned model detected. 'properties_to_condition_on' and 'lengths_to_condition_on_raw' will be ignored.")

    with torch.no_grad():
        for i in range(0, num_sequences, batch_size_gen):
            current_batch_size = min(batch_size_gen, num_sequences - i)

            
            batch_raw_physchem_properties = None
            raw_lengths_for_gen = None

            if is_unconditioned_model:
                
                scaled_physchem_properties = torch.zeros(current_batch_size, 1, dtype=torch.float32, device=device) 
                scaled_lengths = torch.zeros(current_batch_size, 1, dtype=torch.float32, device=device)
                
                
                generated_raw_physchem_properties.append(torch.zeros(current_batch_size, len(PHYSCHEM_PROPERTIES_COLS), dtype=torch.float32))
                generated_raw_lengths.append(torch.zeros(current_batch_size, 1, dtype=torch.float32))

            else:
                
                if properties_to_condition_on is not None:
                    if properties_to_condition_on.ndim == 1:
                        batch_raw_physchem_properties = properties_to_condition_on.unsqueeze(0).repeat(current_batch_size, 1).cpu()
                    else:
                        batch_raw_physchem_properties = properties_to_condition_on[i:i+current_batch_size].cpu()
                elif train_dataset_for_sampling is not None:
                    sampled_indices = torch.randint(0, len(train_dataset_for_sampling), (current_batch_size,))
                    batch_raw_physchem_properties = train_dataset_for_sampling.all_physchem_properties_raw[sampled_indices].cpu()
                else:
                    num_physchem_props = model.property_dim
                    batch_raw_physchem_properties = torch.zeros(current_batch_size, num_physchem_props, dtype=torch.float32)

                scaled_physchem_properties = torch.tensor(
                    property_scaler.transform(batch_raw_physchem_properties.numpy()),
                    dtype=torch.float32,
                    device=device
                )

                if lengths_to_condition_on_raw is not None:
                    if lengths_to_condition_on_raw.ndim == 0:
                        raw_lengths_for_gen = lengths_to_condition_on_raw.unsqueeze(0).repeat(current_batch_size).cpu()
                    else:
                        raw_lengths_for_gen = lengths_to_condition_on_raw[i:i+current_batch_size].cpu()
                elif train_dataset_for_sampling is not None:
                    sampled_indices = torch.randint(0, len(train_dataset_for_sampling), (current_batch_size,))
                    raw_lengths_for_gen = torch.tensor(train_dataset_for_sampling.all_sequence_lengths_raw[sampled_indices], dtype=torch.float32).cpu()
                else:
                    min_token_len_default = 12
                    max_token_len_default = MAX_SEQUENCE_LENGTH_FOR_DATASET
                    raw_lengths_for_gen = torch.randint(min_token_len_default, max_token_len_default + 1, (current_batch_size,)).float().cpu()

                scaled_lengths = torch.tensor(
                    length_scaler.transform(raw_lengths_for_gen.numpy().reshape(-1, 1)),
                    dtype=torch.float32,
                    device=device
                )
                
                generated_raw_physchem_properties.append(batch_raw_physchem_properties)
                generated_raw_lengths.append(raw_lengths_for_gen.unsqueeze(-1))

            
            print(f"DEBUG in generate_sequences (before model.decode call, line 1395): min_len_aa={min_len_aa}, type: {type(min_len_aa)}")
            

            
            generated_batch = model.decode(
                properties=scaled_physchem_properties, 
                lengths_scaled=scaled_lengths,        
                start_token_idx=start_token_idx,
                eos_token_idx=eos_token_idx,
                pad_idx=pad_idx,
                max_gen_len=max_len, 
                min_gen_len_aa=min_len_aa, 
                temperature=temperature,
                top_k=top_k,
                top_p=top_p
            )
            generated_sequences_encoded.append(generated_batch.cpu())
            pbar.update(current_batch_size)

    pbar.close()
    return torch.cat(generated_sequences_encoded, dim=0), \
           torch.cat(generated_raw_physchem_properties, dim=0), \
           torch.cat(generated_raw_lengths, dim=0)


def calculate_diversity(sequences, n=3):
    """Calculates n-gram diversity of a list of sequences."""
    all_ngrams = Counter()
    for seq in sequences:
        if len(seq) >= n:
            for i in range(len(seq) - n + 1):
                all_ngrams[seq[i:i+n]] += 1
    total_ngrams = sum(all_ngrams.values())
    unique_ngrams = len(all_ngrams)
    return unique_ngrams / total_ngrams if total_ngrams > 0 else 0.0

def calculate_novelty_score(generated_sequences, reference_sequences):
    """Calculates the proportion of generated sequences not present in the reference set."""
    reference_set = set(reference_sequences)
    novel_count = 0
    if len(generated_sequences) == 0:
        return 0.0
    for seq in generated_sequences:
        if seq not in reference_set:
            novel_count += 1
    return novel_count / len(generated_sequences)

def calculate_metrics_from_csv(generated_csv_path, ref_csv_path, properties_cols): 
    """
    Calculates sequence-based metrics (diversity, novelty) from generated and reference CSVs.
    If properties_cols is provided, also calculates property comparison.
    """
    print("\n--- Calculating Generation Metrics ---")
    gen_df = pd.read_csv(generated_csv_path)
    ref_df = pd.read_csv(ref_csv_path)

    generated_seqs = gen_df['sequence'].dropna().tolist()
    reference_seqs = ref_df['sequence'].dropna().tolist()

    if not generated_seqs:
        print("Warning: No valid generated sequences found for metric calculation. Returning zeros.")
        return {"diversity_3gram": 0.0, "diversity_5gram": 0.0, "novelty": 0.0,
                "avg_generated_properties_raw": [float('nan')] * len(properties_cols), 
                "avg_reference_properties_raw": [float('nan')] * len(properties_cols),
                "avg_property_mse_raw": float('nan')} 

    gen_metrics = {}

    print("   Calculating Diversity (3-gram)...")
    gen_metrics["diversity_3gram"] = calculate_diversity(generated_seqs, n=3)
    print("   Calculating Diversity (5-gram)...")
    gen_metrics["diversity_5gram"] = calculate_diversity(generated_seqs, n=5)

    print("   Calculating Novelty...")
    gen_metrics["novelty"] = calculate_novelty_score(generated_seqs, reference_seqs)

    
    if properties_cols and all(col in gen_df.columns for col in properties_cols):
        print("   Calculating Physicochemical Property Metrics...")
       
        gen_props = gen_df[properties_cols].dropna().values
        ref_props = ref_df[properties_cols].dropna().values

        if len(gen_props) > 0 and len(ref_props) > 0:
            avg_gen_props = np.mean(gen_props, axis=0)
            avg_ref_props = np.mean(ref_props, axis=0)
            
            
            avg_property_mse_raw = np.mean((avg_gen_props - avg_ref_props)**2)

            gen_metrics["avg_generated_properties_raw"] = avg_gen_props.tolist()
            gen_metrics["avg_reference_properties_raw"] = avg_ref_props.tolist()
            gen_metrics["avg_property_mse_raw"] = avg_property_mse_raw
        else:
            print("   Warning: Not enough data to calculate physicochemical property metrics.")
            gen_metrics["avg_generated_properties_raw"] = [float('nan')] * len(properties_cols)
            gen_metrics["avg_reference_properties_raw"] = [float('nan')] * len(properties_cols)
            gen_metrics["avg_property_mse_raw"] = float('nan')
    else:
        print("   Physicochemical property columns not found in generated CSV or not requested. Skipping property metrics.")
        gen_metrics["avg_generated_properties_raw"] = [float('nan')] * len(properties_cols)
        gen_metrics["avg_reference_properties_raw"] = [float('nan')] * len(properties_cols)
        gen_metrics["avg_property_mse_raw"] = float('nan')

    print("--- Generation Metrics Calculated ---")
    return gen_metrics


def save_metrics_to_csv(metrics, output_csv_path):
    """Saves a dictionary of metrics to a CSV file."""
    flat_metrics = {}
    for k, v in metrics.items():
        if isinstance(v, list) or isinstance(v, np.ndarray):
            if len(v) > 1:
                for i, val in enumerate(v):
                    flat_metrics[f"{k}_{i}"] = val
            else: # If list/ndarray has 0 or 1 element
                flat_metrics[k] = v[0] if v else float('nan')
        else:
            flat_metrics[k] = v
    df = pd.DataFrame([flat_metrics])
    df.to_csv(output_csv_path, index=False)
    print(f"Metrics saved to {output_csv_path}")

def generate_and_evaluate(
    model,
    num_sequences,
    start_token_idx,
    eos_token_idx,
    pad_idx,
    idx_to_token,
    max_len_dataset: int, 
    min_gen_len_aa: int, 
    max_gen_len_aa: int, 
    device,
    ref_csv_path,
    property_scaler,
    length_scaler,
    properties_cols,
    properties_to_condition_on=None,
    lengths_to_condition_on_raw=None,
    output_seq_csv="generated_sequences.csv",
    output_metrics_csv="generation_metrics.csv",
    batch_size_gen=32,
    temperature=1.0,
    top_k=20,
    top_p=None,
    train_dataset_for_sampling=None,
    is_unconditioned_model: bool = False 
):
    """
    Orchestrates the sequence generation and evaluation process.
    """
    print(f"\n--- Starting Generation of {num_sequences} Sequences ---")

   
    decode_max_gen_len = max_gen_len_aa + 2 

    generated_encoded_sequences, generated_raw_properties_for_analysis, generated_raw_lengths_for_analysis = generate_sequences(
        model=model,
        num_sequences=num_sequences,
        start_token_idx=start_token_idx,
        eos_token_idx=eos_token_idx,
        pad_idx=pad_idx,
        max_len=decode_max_gen_len, 
        min_len_aa=min_gen_len_aa,
        device=device,
        properties_to_condition_on=properties_to_condition_on,
        lengths_to_condition_on_raw=lengths_to_condition_on_raw,
        train_dataset_for_sampling=train_dataset_for_sampling,
        property_scaler=property_scaler,
        length_scaler=length_scaler,
        batch_size_gen=batch_size_gen,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        is_unconditioned_model=is_unconditioned_model 
    )

    generated_strings = sequences_to_strings(generated_encoded_sequences, idx_to_token, eos_idx, start_idx=start_token_idx)

    gen_data = {'sequence': generated_strings}
    if not is_unconditioned_model and properties_cols and generated_raw_properties_for_analysis.numel() > 0:
        
        if generated_raw_properties_for_analysis.shape[1] == len(properties_cols):
            for i, col_name in enumerate(properties_cols):
                gen_data[col_name] = generated_raw_properties_for_analysis[:, i].numpy()
        else:
            print(f"Warning: Mismatch in property dimensions. Expected {len(properties_cols)}, got {generated_raw_properties_for_analysis.shape[1]}. Skipping property saving.")
    
    if not is_unconditioned_model and generated_raw_lengths_for_analysis.numel() > 0:
        gen_data['conditioned_length_raw_tokens'] = generated_raw_lengths_for_analysis.flatten().numpy()
        gen_data['conditioned_length_raw_aa'] = (generated_raw_lengths_for_analysis.flatten().numpy() - 2).astype(int)

    gen_df = pd.DataFrame(gen_data) 
    gen_df.to_csv(output_seq_csv, index=False)
    print(f"Generated sequences (with conditioned properties and lengths) saved to {output_seq_csv}")

    plot_length_distribution(
        generated_strings,
        title=f"Generated Sequence Length Distribution (Emergent, N={num_sequences})",
        filename=output_seq_csv.replace(".csv", "_lengths.png")
    )

    ref_df_full = pd.read_csv(ref_csv_path)

 
    gen_metrics = calculate_metrics_from_csv(
        generated_csv_path=output_seq_csv,
        ref_csv_path=ref_csv_path,
        properties_cols=properties_cols if not is_unconditioned_model else [] 
    )
    save_metrics_to_csv(gen_metrics, output_metrics_csv)

    print(f"Generated sequence CSV: {output_seq_csv}")
    print(f"Generated metrics CSV: {output_metrics_csv}")

    return gen_metrics


# ---------------------------------------
# Main Execution 
# ---------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    MAX_SEQUENCE_LENGTH_FOR_DATASET = 64
    save_every_n_epochs = 5

    
    PHYSCHEM_PROPERTIES_COLS = [
        "molecular_weight", "isoelectric_point", "gravy", "aromaticity",
        "instability_index", "molecular_volume", "ExtCoeff_Oxidized", "net_charge"
    ]
    
    
    dummy_data = {
        'sequence': ['ACDEFGHIKLMNPQRSTVWY', 'ACDEFGHIKL', 'ACDEFGHIKLMNPQ', 'ACDEFGHIKLMNPQRSTV', 'ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY', 'SEQONE', 'SEQTTWO'],
        'molecular_weight': [1000.0, 500.0, 700.0, 900.0, 2000.0, 100.0, 200.0],
        'isoelectric_point': [6.0, 7.0, 5.5, 6.5, 8.0, 6.2, 7.8],
        'gravy': [0.5, -0.2, 0.1, -0.1, 0.8, 0.3, -0.5],
        'aromaticity': [0.1, 0.2, 0.15, 0.12, 0.25, 0.05, 0.18],
        'instability_index': [30.0, 40.0, 25.0, 35.0, 50.0, 20.0, 45.0],
        'molecular_volume': [1000.0, 500.0, 750.0, 950.0, 2000.0, 150.0, 250.0],
        'ExtCoeff_Oxidized': [1.0, 0.5, 0.7, 0.9, 1.5, 0.2, 0.8],
        'net_charge': [0.0, 1.0, -1.0, 0.5, 2.0, -0.2, 1.2]
    }
    df_all_raw_data_dummy = pd.DataFrame(dummy_data)
    
    TRAIN_CSV = "train_physicochemical_properties.csv"
    VAL_CSV = "valid_physicochemical_properties.csv"
    TEST_CSV = "test_physicochemical_properties.csv"
    COMBINED_CSV = "combined_shuffled_dataset.csv"

    
    if not os.path.exists(COMBINED_CSV):
        df_all_raw_data_dummy.to_csv(COMBINED_CSV, index=False)
        print(f"Dummy '{COMBINED_CSV}' created.")
    
    if not os.path.exists(TRAIN_CSV):
        df_all_raw_data_dummy.iloc[:len(df_all_raw_data_dummy)//2].to_csv(TRAIN_CSV, index=False)
        print(f"Dummy '{TRAIN_CSV}' created.")
    if not os.path.exists(VAL_CSV):
        df_all_raw_data_dummy.iloc[len(df_all_raw_data_dummy)//2:len(df_all_raw_data_dummy)//2 + len(df_all_raw_data_dummy)//4].to_csv(VAL_CSV, index=False)
        print(f"Dummy '{VAL_CSV}' created.")
    if not os.path.exists(TEST_CSV):
        df_all_raw_data_dummy.iloc[len(df_all_raw_data_dummy)//2 + len(df_all_raw_data_dummy)//4:].to_csv(TEST_CSV, index=False)
        print(f"Dummy '{TEST_CSV}' created.")


    if isinstance(esm_model, nn.Module) and not isinstance(esm_model, MockESMModel):
        print("Real ESM-2 model (already loaded) moved to device and set to eval mode.")
        esm_model.eval().to(device)
    else:
        print("Using MockESMModel for demonstration purposes (real ESM not loaded).")
       


    df_all_raw_data = pd.read_csv(COMBINED_CSV)
    df_all_raw_data = df_all_raw_data.dropna(subset=['sequence'] + PHYSCHEM_PROPERTIES_COLS)
    all_lengths_for_scaler_fit = (df_all_raw_data["sequence"].str.len() + 2).values.reshape(-1, 1)

    df_train_full_for_scaler = pd.read_csv(TRAIN_CSV)
    df_train_full_for_scaler = df_train_full_for_scaler.dropna(subset=['sequence'] + PHYSCHEM_PROPERTIES_COLS)

    property_scaler = StandardScaler().fit(df_train_full_for_scaler[PHYSCHEM_PROPERTIES_COLS])
    print("PropertyScaler fitted.")
    length_scaler = MinMaxScaler().fit(all_lengths_for_scaler_fit)
    print("LengthScaler fitted.")

    print(f"\n--- Length Scaler Details (MinMaxScaler) ---")
    print(f"   data_min_ (fitted on): {length_scaler.data_min_.flatten().tolist()}")
    print(f"   data_max_ (fitted on): {length_scaler.data_max_.flatten().tolist()}")
    print(f"   scale_: {length_scaler.scale_.flatten().tolist()}")
    test_norm_values = np.array([[0.0], [0.5], [1.0]])
    test_raw_values = length_scaler.inverse_transform(test_norm_values)
    print(f"   Test inverse transform: Normalized {test_norm_values.flatten().tolist()} -> Raw {test_raw_values.flatten().tolist()}")
    print(f"--- End Length Scaler Details ---\n")


    
    EMBEDDING_DIM = 256
    NUM_DECODER_LAYERS = 8
    NHEAD = 4
    DROPOUT = 0.2
    MAX_LEN_DECODER = MAX_SEQUENCE_LENGTH_FOR_DATASET 
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 0.01
    BETAS = (0.9, 0.999)
    EPS = 1e-8
    NUM_EPOCHS = 70
    NUM_SEQUENCES_FOR_GENERATION = 1000
    MIN_GENERATION_LENGTH_AA = 10
    MAX_GENERATION_LENGTH_AA = 50

    num_workers = os.cpu_count() // 2 if os.cpu_count() and os.cpu_count() > 1 else 0

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction='mean')


    # ===============================================================
    # TRAIN AND EVALUATE THE CONDITIONED MODEL ---
    # =========================================================
    print("\n" + "="*80)
    print("    PHASE 1: TRAINING AND EVALUATING THE PHYSCHEM-LENGTH CONDITIONED MODEL")
    print("="*80 + "\n")

    # Datasets for conditioned model
    train_ds_conditioned = AMPDataset(
        csv_path=TRAIN_CSV, token_to_idx=token_to_idx, pad_idx=pad_idx, eos_idx=eos_idx,
        max_len=MAX_SEQUENCE_LENGTH_FOR_DATASET, properties_cols=PHYSCHEM_PROPERTIES_COLS,
        is_unconditioned=False
    )
    val_ds_conditioned = AMPDataset(
        csv_path=VAL_CSV, token_to_idx=token_to_idx, pad_idx=pad_idx, eos_idx=eos_idx,
        max_len=MAX_SEQUENCE_LENGTH_FOR_DATASET, properties_cols=PHYSCHEM_PROPERTIES_COLS,
        is_unconditioned=False
    )
    test_ds_conditioned = AMPDataset(
        csv_path=TEST_CSV, token_to_idx=token_to_idx, pad_idx=pad_idx, eos_idx=eos_idx,
        max_len=MAX_SEQUENCE_LENGTH_FOR_DATASET, properties_cols=PHYSCHEM_PROPERTIES_COLS,
        is_unconditioned=False
    )


    train_dataloader_collate_fn_cond = partial(AMPDataset.collate_fn, pad_idx=pad_idx, property_scaler=property_scaler, length_scaler=length_scaler, is_unconditioned_batch=False)
    val_dataloader_collate_fn_cond = partial(AMPDataset.collate_fn, pad_idx=pad_idx, property_scaler=property_scaler, length_scaler=length_scaler, is_unconditioned_batch=False)
    test_dataloader_collate_fn_cond = partial(AMPDataset.collate_fn, pad_idx=pad_idx, property_scaler=property_scaler, length_scaler=length_scaler, is_unconditioned_batch=False)

    train_loader_cond = DataLoader(train_ds_conditioned, batch_size=BATCH_SIZE, shuffle=True, collate_fn=train_dataloader_collate_fn_cond, num_workers=num_workers, pin_memory=True)
    val_loader_cond = DataLoader(val_ds_conditioned, batch_size=BATCH_SIZE, shuffle=False, collate_fn=val_dataloader_collate_fn_cond, num_workers=num_workers, pin_memory=True)
    test_loader_cond = DataLoader(test_ds_conditioned, batch_size=BATCH_SIZE, shuffle=False, collate_fn=test_dataloader_collate_fn_cond, num_workers=num_workers, pin_memory=True)

    print(f"Conditioned Train dataset size: {len(train_ds_conditioned)}")
    print(f"Conditioned Validation dataset size: {len(val_ds_conditioned)}")
    print(f"Conditioned Test dataset size: {len(test_ds_conditioned)}")

    
    model_cond = TransformerDecoderOnly(
        esm_model=esm_model, embedding_dim=EMBEDDING_DIM, vocab_size=VOCAB_SIZE, pad_idx=pad_idx,
        property_dim=len(PHYSCHEM_PROPERTIES_COLS), length_dim=1,
        num_decoder_layers=NUM_DECODER_LAYERS, nhead=NHEAD, dropout=DROPOUT,
        max_seq_len_decoder=MAX_LEN_DECODER, esm_alphabet=esm_alphabet
    ).to(device)

    optimizer_cond = AdamW(
        params=model_cond.parameters(), lr=LEARNING_RATE, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY
    )

    print("Starting conditioned model training...")
    train_losses_cond, val_losses_cond, train_accuracies_cond, val_accuracies_cond, _, _ = train_model(
        model=model_cond, train_dataloader=train_loader_cond, val_dataloader=val_loader_cond,
        optimizer=optimizer_cond, criterion=criterion, epochs=NUM_EPOCHS, device=device,
        pad_idx=pad_idx, save_path="best_transformer_decoder_physchem_length_conditioned.pth",
        log_interval=100, property_scaler=property_scaler, length_scaler=length_scaler,
        start_idx=start_idx, eos_idx=eos_idx,
        metrics_csv_path="training_validation_metrics_physchem_length_conditioned.csv",
        is_unconditioned_model=False
    )
    print("Conditioned model training finished.")

    plot_loss_accuracy_curves(
        train_losses_cond, val_losses_cond, train_accuracies_cond, val_accuracies_cond,
        filename_loss="reconstruction_loss_curve_physchem_length_conditioned.png",
        filename_acc="reconstruction_accuracy_curve_physchem_length_conditioned.png"
    )

    print("\n--- Starting Conditioned Model Testing Phase ---")
    best_model_path_cond = "best_transformer_decoder_physchem_length_conditioned.pth"
    if os.path.exists(best_model_path_cond):
        checkpoint_cond = torch.load(best_model_path_cond, map_location=device)
        model_config_cond = checkpoint_cond.get('model_config', {})
       
        if 'is_unconditioned' in model_config_cond:
            del model_config_cond['is_unconditioned']
        model_cond_loaded = TransformerDecoderOnly(esm_model=esm_model,  esm_alphabet=esm_alphabet, vocab_size=VOCAB_SIZE, pad_idx=pad_idx, **model_config_cond).to(device)
        model_cond_loaded.load_state_dict(checkpoint_cond['model_state_dict'])
        property_scaler_loaded_cond = checkpoint_cond['property_scaler']
        length_scaler_loaded_cond = checkpoint_cond['length_scaler']
        print(f"Loaded best conditioned model from {best_model_path_cond}")
    else:
        print(f"Warning: Best conditioned model checkpoint not found at {best_model_path_cond}. Skipping conditioned testing.")
        model_cond_loaded = model_cond 
        property_scaler_loaded_cond = property_scaler
        length_scaler_loaded_cond = length_scaler

    test_df_cond = test_model(
        model=model_cond_loaded, test_loader=test_loader_cond, device=device,
        property_scaler=property_scaler_loaded_cond, length_scaler=length_scaler_loaded_cond,
        save_path="final_test_metrics_physchem_length_conditioned.csv", pad_idx=pad_idx,
        is_unconditioned_model=False
    )
    print("Conditioned Model Final Test metrics:")
    print(test_df_cond)

    print("\n--- Starting Conditioned Model Generation Phase ---")
    
    sampled_raw_lengths_for_gen_cond = torch.randint(
        MIN_GENERATION_LENGTH_AA + 2, MAX_GENERATION_LENGTH_AA + 2 + 1,
        (NUM_SEQUENCES_FOR_GENERATION,)
    ).float()
    print(f"Generating conditioned sequences for desired lengths {MIN_GENERATION_LENGTH_AA}-{MAX_GENERATION_LENGTH_AA} AA.")

    gen_metrics_cond = generate_and_evaluate(
        model=model_cond_loaded, num_sequences=NUM_SEQUENCES_FOR_GENERATION,
        start_token_idx=start_idx, eos_token_idx=eos_idx, pad_idx=pad_idx, idx_to_token=idx_to_token,
        max_len_dataset=MAX_SEQUENCE_LENGTH_FOR_DATASET, 
        min_gen_len_aa=MIN_GENERATION_LENGTH_AA, 
        max_gen_len_aa=MAX_GENERATION_LENGTH_AA,
        device=device,
        ref_csv_path=COMBINED_CSV, property_scaler=property_scaler_loaded_cond, length_scaler=length_scaler_loaded_cond,
        properties_cols=PHYSCHEM_PROPERTIES_COLS, properties_to_condition_on=None,
        lengths_to_condition_on_raw=sampled_raw_lengths_for_gen_cond,
        output_seq_csv=f"generated_sequences_physchem_length_conditioned.csv",
        output_metrics_csv=f"generation_metrics_physchem_length_conditioned.csv",
        batch_size_gen=BATCH_SIZE, temperature=1.0, top_k=20, top_p=None,
        train_dataset_for_sampling=train_ds_conditioned,
        is_unconditioned_model=False
    )
    print("Conditioned Model Generation and evaluation finished.")
    print("Conditioned Model Generation metrics:\n", gen_metrics_cond)


    # =========================================================================
    # TRAIN AND EVALUATE THE UNCONDITIONED MODEL  ---
    # =========================================================================
    print("\n\n" + "="*80)
    print("    PHASE 2: TRAINING AND EVALUATING THE UNCONDITIONED MODEL (ABLATION)")
    print("="*80 + "\n")

    # Datasets for unconditioned model
    train_ds_uncond = AMPDataset(
        csv_path=TRAIN_CSV, token_to_idx=token_to_idx, pad_idx=pad_idx, eos_idx=eos_idx,
        max_len=MAX_SEQUENCE_LENGTH_FOR_DATASET, properties_cols=None, 
        is_unconditioned=True 
    )
    val_ds_uncond = AMPDataset(
        csv_path=VAL_CSV, token_to_idx=token_to_idx, pad_idx=pad_idx, eos_idx=eos_idx,
        max_len=MAX_SEQUENCE_LENGTH_FOR_DATASET, properties_cols=None, 
        is_unconditioned=True
    )
    test_ds_uncond = AMPDataset(
        csv_path=TEST_CSV, token_to_idx=token_to_idx, pad_idx=pad_idx, eos_idx=eos_idx,
        max_len=MAX_SEQUENCE_LENGTH_FOR_DATASET, properties_cols=None, 
        is_unconditioned=True
    )

    
    train_dataloader_collate_fn_uncond = partial(AMPDataset.collate_fn, pad_idx=pad_idx, property_scaler=property_scaler, length_scaler=length_scaler, is_unconditioned_batch=True)
    val_dataloader_collate_fn_uncond = partial(AMPDataset.collate_fn, pad_idx=pad_idx, property_scaler=property_scaler, length_scaler=length_scaler, is_unconditioned_batch=True)
    test_dataloader_collate_fn_uncond = partial(AMPDataset.collate_fn, pad_idx=pad_idx, property_scaler=property_scaler, length_scaler=length_scaler, is_unconditioned_batch=True)

    train_loader_uncond = DataLoader(train_ds_uncond, batch_size=BATCH_SIZE, shuffle=True, collate_fn=train_dataloader_collate_fn_uncond, num_workers=num_workers, pin_memory=True)
    val_loader_uncond = DataLoader(val_ds_uncond, batch_size=BATCH_SIZE, shuffle=False, collate_fn=val_dataloader_collate_fn_uncond, num_workers=num_workers, pin_memory=True)
    test_loader_uncond = DataLoader(test_ds_uncond, batch_size=BATCH_SIZE, shuffle=False, collate_fn=test_dataloader_collate_fn_uncond, num_workers=num_workers, pin_memory=True)

    print(f"Unconditioned Train dataset size: {len(train_ds_uncond)}")
    print(f"Unconditioned Validation dataset size: {len(val_ds_uncond)}")
    print(f"Unconditioned Test dataset size: {len(test_ds_uncond)}")

    # Model & Optimizer for unconditioned model
    model_uncond = TransformerDecoderOnlyUnconditioned(
        embedding_dim=EMBEDDING_DIM, vocab_size=VOCAB_SIZE, pad_idx=pad_idx,
        num_decoder_layers=NUM_DECODER_LAYERS, nhead=NHEAD, dropout=DROPOUT,
        max_seq_len_decoder=MAX_LEN_DECODER
    ).to(device)

    optimizer_uncond = AdamW(
        params=model_uncond.parameters(), lr=LEARNING_RATE, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY
    )

    print("Starting unconditioned model training...")
    train_losses_uncond, val_losses_uncond, train_accuracies_uncond, val_accuracies_uncond, _, _ = train_model(
        model=model_uncond, train_dataloader=train_loader_uncond, val_dataloader=val_loader_uncond,
        optimizer=optimizer_uncond, criterion=criterion, epochs=NUM_EPOCHS, device=device,
        pad_idx=pad_idx, save_path="best_transformer_decoder_unconditioned.pth",
        log_interval=100, property_scaler=property_scaler, length_scaler=length_scaler, 
        start_idx=start_idx, eos_idx=eos_idx,
        metrics_csv_path="training_validation_metrics_unconditioned.csv", 
        is_unconditioned_model=True 
    )
    print("Unconditioned model training finished.")

    plot_loss_accuracy_curves(
        train_losses_uncond, val_losses_uncond, train_accuracies_uncond, val_accuracies_uncond,
        filename_loss="reconstruction_loss_curve_unconditioned.png", 
        filename_acc="reconstruction_accuracy_curve_unconditioned.png"
    )

    print("\n--- Starting Unconditioned Model Testing Phase ---")
    best_model_path_uncond = "best_transformer_decoder_unconditioned.pth"
    if os.path.exists(best_model_path_uncond):
        checkpoint_uncond = torch.load(best_model_path_uncond, map_location=device)
        model_config_uncond = checkpoint_uncond.get('model_config', {})
       
        if 'is_unconditioned' in model_config_uncond:
            del model_config_uncond['is_unconditioned']
      
        model_uncond_loaded = TransformerDecoderOnlyUnconditioned(vocab_size=VOCAB_SIZE, pad_idx=pad_idx, **model_config_uncond).to(device)
        model_uncond_loaded.load_state_dict(checkpoint_uncond['model_state_dict'])
        
        property_scaler_loaded_uncond = checkpoint_uncond['property_scaler']
        length_scaler_loaded_uncond = checkpoint_uncond['length_scaler']
        print(f"Loaded best unconditioned model from {best_model_path_uncond}")
    else:
        print(f"Warning: Best unconditioned model checkpoint not found at {best_model_path_uncond}. Skipping unconditioned testing.")
        model_uncond_loaded = model_uncond 
        property_scaler_loaded_uncond = property_scaler
        length_scaler_loaded_uncond = length_scaler

    test_df_uncond = test_model(
        model=model_uncond_loaded, test_loader=test_loader_uncond, device=device,
        property_scaler=property_scaler_loaded_uncond, length_scaler=length_scaler_loaded_uncond,
        save_path="final_test_metrics_unconditioned.csv", pad_idx=pad_idx,
        is_unconditioned_model=True
    )
    print("Unconditioned Model Final Test metrics:")
    print(test_df_uncond)

    print("\n--- Starting Unconditioned Model Generation Phase ---")
   
    gen_metrics_uncond = generate_and_evaluate(
        model=model_uncond_loaded, num_sequences=NUM_SEQUENCES_FOR_GENERATION,
        start_token_idx=start_idx, eos_token_idx=eos_idx, pad_idx=pad_idx, idx_to_token=idx_to_token,
        max_len_dataset=MAX_SEQUENCE_LENGTH_FOR_DATASET,
        min_gen_len_aa=MIN_GENERATION_LENGTH_AA, 
        max_gen_len_aa=MAX_GENERATION_LENGTH_AA, 
        device=device,
        ref_csv_path=COMBINED_CSV, property_scaler=property_scaler_loaded_uncond, length_scaler=length_scaler_loaded_uncond,
        properties_cols=PHYSCHEM_PROPERTIES_COLS, 
        properties_to_condition_on=None, 
        lengths_to_condition_on_raw=None, 
        output_seq_csv=f"generated_sequences_unconditioned.csv", 
        output_metrics_csv=f"generation_metrics_unconditioned.csv",
        batch_size_gen=BATCH_SIZE, temperature=1.0, top_k=20, top_p=None,
        train_dataset_for_sampling=None, 
        is_unconditioned_model=True 
    )
    print("Unconditioned Model Generation and evaluation finished.")
    print("Unconditioned Model Generation metrics:\n", gen_metrics_uncond)

    print("\n--- All Training, Testing, and Generation Complete ---")
    print("\nComparison results will be in the respective '_conditioned.csv' and '_unconditioned.csv' files.")
