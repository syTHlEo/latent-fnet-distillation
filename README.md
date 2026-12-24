# Latent FNet-Wavelet Distillation

## 1. Project Purpose
Layer-wise knowledge distillation combining a shared Autoencoder (AE), FNet (Fourier mixing), and Wavelet Networks to compress large transformer models efficiently into a compact latent space.

## 2. Core Architecture
- **Layer Architecture**: FNet (Fourier Token Mixing) → Wavelet Network (learnable Morlet/Mexican Hat/Shannon basis bank).
- **Cross-Layer Aggregation**: Layer $n$ receives a learnable softmax-weighted sum of all preceding outputs $0 \dots n-1$ ($\sum_{k=0}^{n-1} w_{n,k} h_k$).
- **Latent Round-Trip $f(X)$**: $f(X) = \text{AE.encode}(\text{Teacher}(\text{AE.decode}(X)))$.

## 3. Two-Phase Distillation Pipeline
The training pipeline consists of two sequential phases:

```text
[Phase 1: Layer-wise Surface Distillation]
For each layer l = 0 .. L-1:
   Train FNetWaveletBlock independently on Z_l -> Z_{l+1}
   + Surface Gradient Descent (find fixed-point convergence anchors on f(X))
   + Distance-weighted MSE loss
   + Periodic Hessian second-derivative zero search for sample refinement
   -> Save checkpoints/pipeline/layers/layer_{l}_model.pt

                     │
                     ▼
[Phase 2: Full Chained End-to-End Distillation]
   Initialize FNetWaveletStudent with Cross-Layer Aggregation
   Load all pre-trained layer weights from Phase 1
   Fine-tune entire student chain end-to-end (Autoregressive or Teacher-Forced)
   -> Save checkpoints/pipeline/full_student/student_full.pt
```

## 4. Quick Start / CLI Usage

### Step 0: Colab / Environment Setup
```bash
# In Google Colab:
!apt-get -y install git-lfs && git lfs install
!git clone <YOUR_REPO_URL>
%cd latent-fnet-distillation
!pip install -e .
```

### One-Command End-to-End Execution (After `pip install -e .`)
Run the entire pipeline (Autoencoder training → Latent extraction → Two-Phase Distillation → Evaluation) in a single command:
```bash
latent-fnet
# (or short alias: lfd)
```
Useful options:
```bash
# Quick smoke test with synthetic dummy teacher
latent-fnet --use-dummy-teacher --max-samples 32

# Custom teacher / dataset / resume
latent-fnet --teacher-model <HF_ID_OR_GGUF> --dataset <DATASET> --mode autoregressive --resume

# Individual stages via subcommands or standalone CLI aliases
latent-fnet train-ae --config configs/ae.yaml
latent-fnet extract --config configs/extraction.yaml --ae-checkpoint checkpoints/ae/ae_full.pt
latent-fnet train-pipeline --config configs/student.yaml --latent-dir data/latent --ae-checkpoint checkpoints/ae/ae_full.pt
latent-fnet eval --experiment full_student --student-checkpoint checkpoints/pipeline/full_student/student_full.pt --latent-dir data/latent
```

### Step 1: Train Autoencoder (from Tokenizer JSON, Embedding, or GGUF Teacher)
```bash
# Option A: From Tokenizer JSON
python training/train_autoencoder.py \
  --config configs/ae.yaml \
  --tokenizer-json path/to/tokenizer.json \
  --output-dir checkpoints/ae

# Option B: Directly from teacher.gguf_url configured in configs/extraction.yaml
python training/train_autoencoder.py \
  --config configs/ae.yaml \
  --extraction-config configs/extraction.yaml \
  --output-dir checkpoints/ae
```

### Step 2: Extract Teacher Latent Representations (GGUF Download → Execute)
Set your GGUF download URL in `configs/extraction.yaml` (committed via Git):
```yaml
teacher:
  gguf_url: "https://huggingface.co/owner/model-gguf"  # Git repo URL or direct .gguf URL
  gguf_filename: "*Q8_0.gguf"                          # Optional filename/glob in Git repo
  gguf_cache_dir: "checkpoints/gguf"
```
Then run extraction (which automatically runs **Download → Execute**):
```bash
python training/extract_latents.py \
  --config configs/extraction.yaml \
  --ae-checkpoint checkpoints/ae/ae_full.pt \
  --output-dir data/latent
```
You can also test or run the GGUF download stage standalone:
```bash
python -m teacher.gguf_downloader --url <git-or-gguf-url> --filename "*Q8_0.gguf"
```

### Step 3: Run Master Two-Phase Training Pipeline
```bash
python training/train_pipeline.py \
  --config configs/student.yaml \
  --latent-dir data/latent \
  --ae-checkpoint checkpoints/ae/ae_full.pt \
  --output-dir checkpoints/pipeline \
  --mode autoregressive
```

*Alternatively, execute phases separately:*
- **Phase 1 (Single Layer)**:
  ```bash
  python training/train_layer.py --config configs/student.yaml --layer-index 0 --latent-dir data/latent --use-surface-training --ae-checkpoint checkpoints/ae/ae_full.pt
  ```
- **Phase 2 (Full Student with Pre-trained Layers)**:
  ```bash
  python training/train_student.py --config configs/student.yaml --latent-dir data/latent --load-pretrained-layers checkpoints/pipeline/layers --mode autoregressive
  ```

### Step 4: Evaluate Models
```bash
python evaluate.py --experiment full_student --student-checkpoint checkpoints/pipeline/full_student/student_full.pt --latent-dir data/latent
```

## 5. Key Metrics
- **MSE**: Mean Squared Error between teacher target latents and student predicted latents.
- **Cosine Similarity**: Angular alignment in latent space.
- **Relative Error**: Ratio of prediction error norm to true norm.
