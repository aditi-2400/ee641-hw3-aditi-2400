"""
Analysis and visualization of attention patterns.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import argparse
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")

from model import Seq2SeqTransformer
from dataset import create_dataloaders, get_vocab_size
from attention import create_causal_mask


def extract_attention_weights(model, dataloader, device, num_samples=100):
    """
    Extract attention weights from model for analysis.

    Args:
        model: Trained transformer model
        dataloader: Data loader
        device: Device to run on
        num_samples: Number of samples to analyze

    Returns:
        Dictionary containing attention weights and sample data
    """
    model.eval()

    all_encoder_attentions = []
    all_decoder_self_attentions = []
    all_decoder_cross_attentions = []
    all_inputs = []
    all_targets = []

    samples_collected = 0
    pad_token = 11

    with torch.no_grad():
        for batch in dataloader:
            if samples_collected >= num_samples:
                break

            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            batch_size = inputs.size(0)

            # TODO: Modify model forward pass to return attention weights
            # This requires updating the model to store/return attention weights

            # For now, we'll need to hook into the attention layers
            encoder_attentions = []
            decoder_self_attentions = []
            decoder_cross_attentions = []

            # Register hooks to capture attention weights
            def make_hook(attention_list, idx):
                def hook(module, input, output):
                    # output is (attention_output, attention_weights)
                    attention_list[idx] = output[1].detach().cpu()
                return hook

            # TODO: Register hooks on attention layers
            # You'll need to access model.encoder_layers[i].self_attn
            # and model.decoder_layers[i].self_attn, cross_attn
            enc_hooks = []
            dec_self_hooks = []
            dec_cross_hooks = []

            # Pre-allocate per-layer slots so hooks can assign by index
            encoder_attentions = [None] * len(model.encoder_layers)
            decoder_self_attentions = [None] * len(model.decoder_layers)
            decoder_cross_attentions = [None] * len(model.decoder_layers)

            for i, layer in enumerate(model.encoder_layers):
                h = layer.self_attn.register_forward_hook(make_hook(encoder_attentions, i))
                enc_hooks.append(h)
            for i, layer in enumerate(model.decoder_layers):
                h1 = layer.self_attn.register_forward_hook(make_hook(decoder_self_attentions, i))
                h2 = layer.cross_attn.register_forward_hook(make_hook(decoder_cross_attentions, i))
                dec_self_hooks.append(h1)
                dec_cross_hooks.append(h2)


            # Forward pass
            # TODO: Run model forward pass
            decoder_input = targets[:, :-1].contiguous()
            L = decoder_input.size(1)
            causal = create_causal_mask(L, device=device).bool()  # [1,1,L,L]
            tgt_key_keep = (decoder_input != pad_token).unsqueeze(1).unsqueeze(1)
            tgt_mask = causal * tgt_key_keep
            src_mask = (inputs != pad_token)

            _ = model(inputs, decoder_input, src_mask=src_mask, tgt_mask=tgt_mask)

            # Remove hooks to avoid leaks
            for h in enc_hooks + dec_self_hooks + dec_cross_hooks:
                h.remove()

            # Collect samples
            samples_to_take = min(batch_size, num_samples - samples_collected)
            all_inputs.extend(inputs[:samples_to_take].cpu().numpy())
            all_targets.extend(targets[:samples_to_take].cpu().numpy())

            # TODO: Collect attention weights from hooks
            def slice_per_layer(attn_list):
                out = []
                for attn in attn_list:
                    if attn is None:
                        out.append(None)
                    else:
                        out.append(attn[:samples_to_take])  # [b,h,Lq,Lk] -> [samples_to_take,...]
                return out

            all_encoder_attentions.append(slice_per_layer(encoder_attentions))
            all_decoder_self_attentions.append(slice_per_layer(decoder_self_attentions))
            all_decoder_cross_attentions.append(slice_per_layer(decoder_cross_attentions))


            samples_collected += samples_to_take

    return {
        'encoder_attention': all_encoder_attentions,
        'decoder_self_attention': all_decoder_self_attentions,
        'decoder_cross_attention': all_decoder_cross_attentions,
        'inputs': all_inputs,
        'targets': all_targets
    }


def visualize_attention_pattern(attention_weights, input_tokens, output_tokens,
                               title="Attention Pattern", save_path=None):
    """
    Visualize attention weights as heatmap.

    Args:
        attention_weights: Attention weights [num_heads, out_len, in_len]
        input_tokens: Input token labels
        output_tokens: Output token labels
        title: Plot title
        save_path: Path to save figure
    """
    num_heads = attention_weights.shape[0]

    # Create figure with subplots for each head
    fig, axes = plt.subplots(
        2, (num_heads + 1) // 2,
        figsize=(5 * ((num_heads + 1) // 2), 8)
    )
    axes = axes.flatten()

    for head_idx in range(num_heads):
        ax = axes[head_idx]

        # Plot heatmap
        sns.heatmap(
            attention_weights[head_idx],
            ax=ax,
            cmap='Blues',
            cbar=True,
            square=True,
            xticklabels=input_tokens,
            yticklabels=output_tokens,
            vmin=0,
            vmax=1
        )

        ax.set_title(f'Head {head_idx + 1}')
        ax.set_xlabel('Input Position')
        ax.set_ylabel('Output Position')

    # Hide unused subplots
    for idx in range(num_heads, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def analyze_head_specialization(attention_data, output_dir):
    """
    Analyze what each attention head specializes in.

    Args:
        attention_data: Dictionary with attention weights and samples
        output_dir: Directory to save analysis results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Analyze encoder self-attention
    print("Analyzing encoder self-attention patterns...")

    # TODO: For each head, compute statistics:
    # - Average attention to operator token
    # - Average attention to same position (diagonal)
    # - Average attention to carry positions
    # - Entropy of attention distribution

    head_stats = {}

    # TODO: Implement analysis
    # We aggregate over batches and layers.
    def soft_entropy(p, eps=1e-12):
        # p: [..., Lk], sum over last dim
        q = p.clamp_min(eps)
        return -(q * q.log()).sum(dim=-1)

    # Example heuristic indices: assume '+' token id == 10, pad == 11
    plus_token_id = 10
    pad_token = 11

    enc_batches = attention_data['encoder_attention']  # list of [layers] with tensors [b,h,L,L]
    if enc_batches:
        # Initialize accumulators per layer, per head
        num_layers = len(enc_batches[0])
        per_layer = [{} for _ in range(num_layers)]

        for batch_idx, layers_list in enumerate(enc_batches):
            for li, attn in enumerate(layers_list):
                if attn is None:
                    continue
                # attn: [b,h,Lq,Lk] with Lq==Lk for encoder self-attn
                b, h, Lq, Lk = attn.shape
                # Build masks for operator token positions on keys
                # We need the actual token sequences to identify where '+' appears.
                # Pull aligned inputs
                # This is approximate since we concatenated across batches; OK for heuristic.
                start = sum(len(x) == len(attention_data['inputs'][0]) for x in attention_data['inputs'][:0])
                # Build key indicators from the first b samples of this batch window
                # Compute per-example '+' positions from stored inputs
                plus_mask_batch = []
                for bi in range(b):
                    seq = attention_data['inputs'][bi]  # numpy array
                    plus_mask = torch.tensor((seq == plus_token_id), dtype=torch.float32).unsqueeze(0)  
                    plus_mask_batch.append(plus_mask)
                if len(plus_mask_batch) == 0:
                    continue
                plus_mask = torch.cat(plus_mask_batch, dim=0).to(attn.device)  
                # Average attention paid to '+' across queries and heads
                plus_attn = (attn * plus_mask.unsqueeze(1).unsqueeze(1)).sum(dim=-1)  
                plus_attn = plus_attn.mean(dim=(0, 2))  

                # Diagonal attention (same position)
                diag = attn.diagonal(dim1=-2, dim2=-1)  
                diag_mean = diag.mean(dim=(0, 2)) 

                # Entropy over keys per query then averaged
                ent = soft_entropy(attn).mean(dim=(0, 2))  

                per_layer[li].setdefault('plus_attention', []).append(plus_attn.cpu().numpy().tolist())
                per_layer[li].setdefault('diag_attention', []).append(diag_mean.cpu().numpy().tolist())
                per_layer[li].setdefault('entropy', []).append(ent.cpu().numpy().tolist())

        # Reduce lists by averaging
        for li, d in enumerate(per_layer):
            layer_stat = {}
            for k, vlist in d.items():
                # vlist: list over batches of [h] lists
                arr = np.array(vlist, dtype=object)
                arr = np.stack([np.array(v, dtype=float) for v in vlist], axis=0)  
                layer_stat[k] = arr.mean(axis=0).tolist()  
            head_stats[f'encoder_layer_{li}'] = layer_stat

    # Save analysis results
    with open(output_dir / 'head_analysis.json', 'w') as f:
        json.dump(head_stats, f, indent=2)

    return head_stats


def ablation_study(model, dataloader, device, output_dir):
    """
    Perform head ablation study.

    Test model performance when individual heads are disabled.

    Args:
        model: Trained model
        dataloader: Test dataloader
        device: Device to run on
        output_dir: Directory to save results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Running head ablation study...")

    # Get baseline accuracy
    baseline_acc = evaluate_model(model, dataloader, device)
    print(f"Baseline accuracy: {baseline_acc:.2%}")

    ablation_results = {'baseline': baseline_acc}

    # TODO: For each layer and head:
    # 1. Temporarily zero out the head's output
    # 2. Evaluate model performance
    # 3. Restore the head
    # 4. Record the performance drop

    def ablate_head_and_eval(mha_module, head_index):
        d_k = mha_module.d_k
        start = head_index * d_k
        end = start + d_k
        W = mha_module.W_o.weight
        # Backup
        backup = W[:, start:end].detach().clone()
        with torch.no_grad():
            W[:, start:end].zero_()
        acc = evaluate_model(model, dataloader, device)
        # Restore
        with torch.no_grad():
            W[:, start:end].copy_(backup)
        return acc
    
    # Encoder self-attn
    for li, layer in enumerate(model.encoder_layers):
        h = layer.self_attn.num_heads
        for hi in range(h):
            acc = ablate_head_and_eval(layer.self_attn, hi)
            ablation_results[f'enc_l{li}_h{hi}'] = acc

    # Decoder self-attn
    for li, layer in enumerate(model.decoder_layers):
        h = layer.self_attn.num_heads
        for hi in range(h):
            acc = ablate_head_and_eval(layer.self_attn, hi)
            ablation_results[f'dec_self_l{li}_h{hi}'] = acc

    # Decoder cross-attn
    for li, layer in enumerate(model.decoder_layers):
        h = layer.cross_attn.num_heads
        for hi in range(h):
            acc = ablate_head_and_eval(layer.cross_attn, hi)
            ablation_results[f'dec_cross_l{li}_h{hi}'] = acc


    # Save ablation results
    with open(output_dir / 'ablation_results.json', 'w') as f:
        json.dump(ablation_results, f, indent=2)

    # Create visualization of head importance
    plot_head_importance(ablation_results, output_dir / 'head_importance.png')

    return ablation_results


def evaluate_model(model, dataloader, device):
    """
    Evaluate model accuracy.

    Args:
        model: Model to evaluate
        dataloader: Test dataloader
        device: Device to run on

    Returns:
        Accuracy
    """
    model.eval()
    correct = 0
    total = 0
    pad_token = 11

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)

            # TODO: Generate predictions
            # TODO: Compare with targets
            # TODO: Count correct sequences
            max_len = targets.size(1)
            preds = model.generate(inputs, max_len=max_len)  
            # Compare only on non-pad positions
            mask = (targets != pad_token)
            # Exact match across all non-pad positions per sequence
            seq_correct = ((preds == targets) | (~mask)).all(dim=1)  
            correct += seq_correct.sum().item()
            total += targets.size(0)

    return correct / max(total, 1)


def plot_head_importance(ablation_results, save_path):
    """
    Visualize head importance from ablation study.

    Args:
        ablation_results: Dictionary of ablation results
        save_path: Path to save figure
    """
    # Extract performance drops for each head
    baseline = ablation_results['baseline']

    # TODO: Create bar plot showing accuracy drop when each head is removed
    labels = []
    drops = []
    for k, v in ablation_results.items():
        if k == 'baseline':
            continue
        labels.append(k)
        drops.append(max(baseline - v, 0.0))

    plt.figure(figsize=(12, 6))

    # TODO: Plot bars for each head
    idx = np.arange(len(labels))
    plt.bar(idx, drops)
    plt.xticks(idx, labels, rotation=60, ha='right')
    plt.xlabel('Head')
    plt.ylabel('Accuracy Drop')
    plt.title('Head Importance (Accuracy Drop When Removed)')
    plt.xticks(rotation=45)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_example_predictions(model, dataloader, device, output_dir, num_examples=5):
    """
    Visualize model predictions on example inputs.

    Args:
        model: Trained model
        dataloader: Data loader
        device: Device to run on
        output_dir: Directory to save visualizations
        num_examples: Number of examples to visualize
    """
    output_dir = Path(output_dir)
    (output_dir / 'examples').mkdir(parents=True, exist_ok=True)

    model.eval()
    pad_token = 11

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= num_examples:
                break

            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)

            # Take first sample from batch
            input_seq = inputs[0:1]
            target_seq = targets[0]

            # Generate prediction
            # TODO: Use model.generate() to get prediction
            prediction = model.generate(input_seq, max_len=target_seq.size(0))

            # Convert to strings for visualization
            PAD, SOS = 11, 12
            token_map = {10: '+', 11: '<PAD>', 12: '<SOS>'}

            def render(seq):
                return ''.join(token_map.get(int(t), str(int(t))) for t in seq)

            def strip_tokens(seq):
                return [t for t in seq if t not in (PAD, SOS)]

            input_tokens = input_seq[0].cpu().tolist()
            target_tokens = target_seq.cpu().tolist()
            pred_tokens = prediction[0].cpu().tolist()

            tgt_clean = strip_tokens(target_seq.cpu().tolist())
            pred_clean = strip_tokens(prediction[0].cpu().tolist())

# truncate pred to target length (no EOS token in this task)
            pred_clean = pred_clean[:len(tgt_clean)]

            print(f"\nExample {batch_idx + 1}:")
            print(f"  Input:  {render(input_tokens)}")
            print(f"  Target: {render(target_tokens)}")
            print(f"  Pred:   {render(pred_tokens)}")
            print(f"  Correct: {tgt_clean == pred_clean}")

            # TODO: Extract and visualize attention for this example
            # Save attention heatmaps to output_dir / 'examples' / f'example_{batch_idx}.png'
            dec_self = [None] * len(model.decoder_layers)
            dec_cross = [None] * len(model.decoder_layers)

            def make_hook(store, idx):
                def hook(module, inp, out):
                    store[idx] = out[1].detach().cpu()
                return hook

            h1 = model.decoder_layers[-1].self_attn.register_forward_hook(make_hook(dec_self, -1))
            h2 = model.decoder_layers[-1].cross_attn.register_forward_hook(make_hook(dec_cross, -1))

            # Run a single forward pass with teacher forcing on the predicted tokens
            dec_inp = prediction[:, :-1]
            L = dec_inp.size(1)
            causal = create_causal_mask(L, device=device).bool()  # [1,1,L,L]
            tgt_key_keep = (dec_inp != pad_token).unsqueeze(1).unsqueeze(1)
            tgt_mask = causal * tgt_key_keep
            src_mask = (input_seq != pad_token)

            _ = model(input_seq, dec_inp, src_mask=src_mask, tgt_mask=tgt_mask)

            h1.remove(); h2.remove()

            # Labels
            inp_tokens = list(map(str, input_seq[0].cpu().numpy()))
            pred_tokens = list(map(str, prediction[0, :L].cpu().numpy()))

            # Extract attention for this example, last layer, all heads
            self_attn = dec_self[-1][0].numpy()   # [h, L, L]
            cross_attn = dec_cross[-1][0].numpy() # [h, L, S]

            ex_dir = output_dir / 'examples'
            visualize_attention_pattern(
                self_attn,
                input_tokens=pred_tokens,
                output_tokens=pred_tokens,
                title=f"Decoder Self-Attention (example {batch_idx+1})",
                save_path=ex_dir / f'example_{batch_idx+1}_dec_self.png'
            )
            visualize_attention_pattern(
                cross_attn,
                input_tokens=inp_tokens,
                output_tokens=pred_tokens,
                title=f"Decoder Cross-Attention (example {batch_idx+1})",
                save_path=ex_dir / f'example_{batch_idx+1}_dec_cross.png'
            )


def main():
    parser = argparse.ArgumentParser(description='Analyze attention patterns')
    parser.add_argument('--model-path', default='results/best_model.pth', help='Path to trained model')
    parser.add_argument('--data-dir', default='data', help='Data directory')
    parser.add_argument('--output-dir', default='results', help='Output directory')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of samples to analyze')
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')

    args = parser.parse_args()

    # Load model
    vocab_size = get_vocab_size()
    model = Seq2SeqTransformer(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=512
    ).to(args.device)

    model.load_state_dict(torch.load(args.model_path))
    print(f"Loaded model from {args.model_path}")

    # Load data
    _, _, test_loader = create_dataloaders(args.data_dir, args.batch_size)

    # Create output directories
    output_dir = Path(args.output_dir)
    (output_dir / 'attention_patterns').mkdir(parents=True, exist_ok=True)
    (output_dir / 'head_analysis').mkdir(parents=True, exist_ok=True)

    # Extract attention weights
    print("Extracting attention weights...")
    attention_data = extract_attention_weights(
        model, test_loader, args.device, args.num_samples
    )

    # Analyze head specialization
    head_stats = analyze_head_specialization(
        attention_data, output_dir / 'head_analysis'
    )

    # Run ablation study
    ablation_results = ablation_study(
        model, test_loader, args.device, output_dir / 'head_analysis'
    )

    # Visualize example predictions
    visualize_example_predictions(
        model, test_loader, args.device, output_dir, num_examples=5
    )

    print(f"\nAnalysis complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()