# Zero-MELO

Project page: https://zero-melo.github.io/Zero-MELO/

Code for **Zero-MELO: Test-Time Evidence Calibration with Multimodal LLMs for Zero-Shot Micro-Gesture Recognition** (ACM MM 2026), on iMiGUE with the Qwen2.5-VL-7B-Instruct backbone.

Zero-MELO is training-free. For each test clip it:

1. selects a motion window and samples 16 frames;
2. localizes the body-part cues of each candidate label with a cue-guided spatial **Tree Search**;
3. scores every label option by its NLL on the global video and on the local cue views, calibrated against blank and frozen reference videos;
4. fuses the global and per-cue scores into the final prediction.

## Installation

```bash
pip install -r requirements.txt
```

The code was developed with Python 3.12, PyTorch 2.7 (CUDA), and transformers 4.57.3. The model is loaded with Flash Attention 2, so `flash-attn` is required.

## Data and model

- **iMiGUE**: request the dataset from its authors (Liu et al., *iMiGUE: An Identity-free Video Dataset for Micro-Gesture Understanding and Emotion Analysis*, CVPR 2021). The code expects the processed layout:
  ```text
  iMiGUE_processed_data/
    labels_test_protocol2.csv        # only its video_id column is used (selects the test videos)
    <video_id>/sample_clips.txt      # start_frame,end_frame,label_idx_0based,mp4_path,...
    <video_id>/clips/<start>-<end>.mp4
  ```
  The annotation files list 4539 test clips. Five of them appear twice with conflicting labels. The loader keeps the first occurrence, which gives the 4534-clip test set used in the paper.
- **Model**: [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).

## Running on one machine

```bash
python run_imigue.py \
  --model_path /path/to/Qwen2.5-VL-7B-Instruct \
  --data_root /path/to/iMiGUE_processed_data \
  --gpu_ids 0 \
  --out_jsonl outputs/run1/predictions.jsonl

python evaluate.py --jsonl outputs/run1/predictions.jsonl
```

All method hyperparameters are fixed to the paper setting in `run_imigue.py` (16 frames from a 48-frame motion window, tree search on 3 anchor frames, dual blank/frozen calibration). `--gpu_ids 0,1,2,3` runs one model replica per GPU and merges their outputs into `--out_jsonl`. To split the test set over several machines, add `--num_nodes N --node_rank R` (outputs get a `.nodeRR` suffix) and concatenate the per-node files before running `evaluate.py`. `--max_samples 8` gives a quick smoke test.

Each output line holds the ground truth and the description-only label scores (NLL, and its differences to the blank and frozen references) for the global view and for every cue view. `evaluate.py` applies the final fusion rule (dual-reference softmin, score centering, compatible-cue fusion and near-tie refinement) and prints mCA@1 and mCA@5; `--per_class_csv` writes per-class accuracy.

Tree search is the expensive part: every clip needs many MLLM forward passes, so a full test-set run needs many GPUs in parallel.

## Running on a Slurm cluster

`scripts/slurm_run.sh` runs one model replica per GPU (one Slurm task per GPU), concatenates the outputs, and runs `evaluate.py`. Activate the Python environment, then submit from the repository root:

```bash
export MODEL_PATH=/path/to/Qwen2.5-VL-7B-Instruct
export DATA_ROOT=/path/to/iMiGUE_processed_data

MAX_SAMPLES=8 sbatch --time=01:00:00 scripts/slurm_run.sh   # smoke test, 1 node x 8 GPUs
sbatch --nodes=50 scripts/slurm_run.sh                       # full test set, 400 GPUs
```

Add `--partition` and `--account` as your cluster requires, and change `--ntasks-per-node` in the script if a node has a different number of GPUs. Results go to `outputs/slurm/job<id>/`: `predictions.jsonl`, `metrics.txt` (the output of `evaluate.py`) and `per_class.csv`.

## Repository layout

| Path | Content |
|---|---|
| `run_imigue.py` | Loads the iMiGUE test set, splits it over nodes/GPUs, runs Zero-MELO, writes JSONL |
| `evaluate.py` | Final fusion and metrics |
| `zero_melo/pipeline.py` | Zero-MELO: motion window, cue-guided tree search on anchor frames, cue box aggregation, global/local label scoring with calibration |
| `zero_melo/qwen_model.py` | Qwen2.5-VL wrapper: video inputs, Yes/No confidence for the search, NLL label scoring |
| `zero_melo/tree.py` | Spatial patch tree |
| `scripts/slurm_run.sh` | Slurm launcher (one task per GPU, then `evaluate.py`) |

The code in `zero_melo/` is adapted from [ZoomEye](https://github.com/om-ai-lab/ZoomEye) (Shen et al., *ZoomEye: Enhancing Multimodal LLMs with Human-Like Zooming Capabilities through Tree-Based Image Exploration*, EMNLP 2025).

## Citation

```bibtex
@inproceedings{wang2026zero,
  title={Zero-MELO: Test-Time Evidence Calibration with Multimodal LLMs for Zero-Shot Micro-Gesture Recognition},
  author={Wang, Chengyan and Xie, Hanliang and Yang, Yueyi and Chen, Haoyu},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  pages={9861--9870},
  year={2026}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). It includes code adapted from ZoomEye (Apache License 2.0); see [NOTICE](NOTICE). The paper is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
