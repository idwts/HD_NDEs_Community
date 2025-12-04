import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from tqdm import tqdm
import pickle
from sklearn.preprocessing import StandardScaler


def extract_hidden_states(model, tokenizer, text: str, layer: int = -1, device: str = 'cuda'):
    """Extract hidden states from text."""
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    
    # (1, seq_len, hidden_dim) -> (seq_len, hidden_dim)
    hidden = outputs.hidden_states[layer].squeeze(0).cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'].squeeze(0).tolist())
    
    return tokens, hidden


def main():
    parser = argparse.ArgumentParser(description='Extract hidden states from LLMs')
    parser.add_argument('--model_name_or_path', type=str, required=True)
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--layer', type=int, default=-1, help='-1 for last layer')
    parser.add_argument('--pca_dim', type=int, default=1024, help='PCA target dimension')
    parser.add_argument('--text_field', type=str, default='text')
    parser.add_argument('--dtype', type=str, default='float16', choices=['float16', 'bfloat16', 'float32'])
    parser.add_argument('--max_samples', type=int, default=None, help='Max samples to process')
    args = parser.parse_args()
    
    dtype_map = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    print(f"Loading model: {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype_map[args.dtype],
        device_map='auto',
        trust_remote_code=True
    )
    model.eval()
    
    # Load dataset
    print(f"Loading dataset from {args.dataset_path}")
    samples = []
    with open(args.dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    
    if args.max_samples:
        samples = samples[:args.max_samples]
    
    print(f"Processing {len(samples)} samples...")
    
    # ============== Phase 1: Extract all hidden states ==============
    all_results = []
    all_hidden_flat = []  # For PCA fitting
    
    for i, sample in enumerate(tqdm(samples, desc="Extracting hidden states")):
        text = sample.get(args.text_field) or sample.get('text') or sample.get('sentence') or sample.get('statement')
        if not text:
            print(f"Warning: No text at index {i}")
            continue
        
        try:
            tokens, hidden = extract_hidden_states(model, tokenizer, text, args.layer, device)
            
            all_results.append({
                'id': sample.get('id', i),
                'tokens': tokens,
                'hidden': hidden,  # numpy array (seq_len, hidden_dim)
                'label': int(sample.get('label', -1))
            })
            
            # Collect all token vectors for PCA
            all_hidden_flat.append(hidden)
            
        except Exception as e:
            print(f"Error at {i}: {e}")
    
    # ============== Phase 2: Fit PCA on all tokens ==============
    print(f"\nFitting PCA: {all_results[0]['hidden'].shape[1]} -> {args.pca_dim} dimensions...")
    
    # Concatenate all hidden states: (total_tokens, hidden_dim)
    all_hidden_concat = np.vstack(all_hidden_flat)
    print(f"Total tokens for PCA: {all_hidden_concat.shape[0]}")
    
    # Fit PCA
    n_components = min(args.pca_dim, all_hidden_concat.shape[0], all_hidden_concat.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    # pca.fit(all_hidden_concat)

    hidden_pca_raw = pca.fit_transform(all_hidden_concat)

    scaler = StandardScaler()
    scaler.fit(hidden_pca_raw)
    print(f"Scaler mean: {scaler.mean_[:5]}...")
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    # ============== Phase 3: Transform and save ==============
    print(f"\nTransforming and saving to {args.output_path}...")
    
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(args.output_path, 'w', encoding='utf-8') as f:
        for result in tqdm(all_results, desc="Saving"):
            # Apply PCA: (seq_len, hidden_dim) -> (seq_len, pca_dim)
            hidden_pca = pca.transform(result['hidden'])
            hidden_normalized = scaler.transform(hidden_pca) 
            
            output = {
                'id': result['id'],
                'tokens': result['tokens'],
                # 'hidden': hidden_pca.tolist(),  # (seq_len, pca_dim)
                'hidden': hidden_normalized.tolist(),
                'label': result['label']
            }
            f.write(json.dumps(output, ensure_ascii=False) + '\n')
    
    # Save PCA model
    pca_path = args.output_path.replace('.jsonl', '_pca.pkl')
    with open(pca_path, 'wb') as f:
        pickle.dump(pca, f)
    print(f"PCA model saved to {pca_path}")
    
    print(f"\nDone! Saved {len(all_results)} samples")
    print(f"Hidden state shape: (seq_len, {n_components})")


if __name__ == '__main__':
    main()