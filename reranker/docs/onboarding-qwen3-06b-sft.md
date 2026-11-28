# Reproducing Qwen3 0.6B SFT on Modal

## Setup

Clone the repo and configure a [Modal](https://modal.com/docs/guide/getting-started) profile for your own workspace:

```bash
git clone https://github.com/castorini/project-greenhouse.git
cd project-greenhouse
python -m pip install modal
modal setup
modal profile list
export MODAL_PROFILE=your-modal-profile
```

Replace `your-modal-profile` with the name shown by `profile list`. Run the commands below from the repo root. This run uses the prepared RLHN-250K data staged by the [Gaggle 0.6B reproduction](https://github.com/castorini/project-greenhouse/pull/4); run its `--stage stage` command in the same Modal workspace first.

## Train the reranker

Stage the Qwen3-0.6B-Base weights, check the inputs, then deploy the trainer:

```bash
modal run reranker/modal_qwen3_06b_sft.py --stage stage
modal run reranker/modal_qwen3_06b_sft.py --stage preflight
modal deploy reranker/modal_qwen3_06b_sft.py
python -c 'import modal; call = modal.Function.from_name("greenhouse-qwen3-06b-rlhn-sft", "train").spawn(); print(call.object_id)'
```

The detached H200 job runs `configs/experiments/qwen3_06b_lce.yaml` for 1,928 updates. It uses the Gaggle run's prepared data, batch plan, loss, and optimizer settings. A resumable checkpoint is saved every 200 updates in the `greenhouse-qwen3-06b-sft` Volume. If the job pauses, submit the detached call again. The final checkpoint is `qwen3_06b_lce_rlhn250k_20261127/milestones/step01928_q247449.pt`.

## Compare the rerankers

Complete the Gaggle reproduction's DL and BEIR comparisons first. This script checks their saved candidates and scores, then scores the final Qwen checkpoint on the same inputs:

```bash
modal run reranker/modal_qwen3_06b_compare.py --stage prepare
modal deploy reranker/modal_qwen3_06b_compare.py
python -c 'import modal; call = modal.Function.from_name("greenhouse-qwen3-06b-sft-compare", "compare").spawn("dl"); print(call.object_id)'
modal volume get greenhouse-qwen3-06b-sft \
  qwen3_06b_lce_rlhn250k_20261127/comparison_gaggle/dl/summary.json \
  /tmp/qwen3-06b-dl-comparison.json
```

After DL finishes, run the BEIR comparison:

```bash
python -c 'import modal; call = modal.Function.from_name("greenhouse-qwen3-06b-sft-compare", "compare").spawn("beir"); print(call.object_id)'
modal volume get greenhouse-qwen3-06b-sft \
  qwen3_06b_lce_rlhn250k_20261127/comparison_gaggle/beir/summary.json \
  /tmp/qwen3-06b-beir-comparison.json
```

## Results

Both models were trained for 1,928 updates on RLHN-250K. These are nDCG@10 scores from the final checkpoints:

| Collection | Gaggle 0.6B | Qwen3 0.6B | Qwen − Gaggle |
|---|---:|---:|---:|
| DL19 | 0.7581 | 0.7498 | −0.0083 |
| DL20 | 0.7083 | 0.6939 | −0.0144 |
| DL21 | 0.7020 | 0.6840 | −0.0180 |
| DL22 | 0.5232 | 0.5169 | −0.0063 |
| DL23 | 0.4688 | 0.4598 | −0.0090 |
| TREC DL mean | 0.6321 | 0.6209 | −0.0112 |

| Collection | Gaggle 0.6B | Qwen3 0.6B | Qwen − Gaggle |
|---|---:|---:|---:|
| COVID | 0.8462 | 0.8556 | +0.0094 |
| TREC-News | 0.5205 | 0.5036 | −0.0169 |
| Robust04 | 0.5557 | 0.5539 | −0.0018 |
| NFCorpus | 0.3756 | 0.3664 | −0.0092 |
| SciFact | 0.7762 | 0.7710 | −0.0052 |
| SCIDOCS | 0.2236 | 0.2274 | +0.0038 |
| FiQA | 0.4314 | 0.4272 | −0.0042 |
| BEIR mean | 0.5327 | 0.5293 | −0.0034 |

Both means are unweighted. Gaggle leads on all five DL sets and five of seven BEIR sets at the shared 5×10⁻⁵ peak learning rate. [Section 7.1 of the paper](https://arxiv.org/pdf/2610.11922) found that rate too high for Gemma and MiniCPM; a lower-rate Qwen run is needed before attributing this gap to the backbone. COVID and TREC-News candidate text differs from the paper's digests; candidate IDs, order, and qrels match, and both 0.6B models were scored on the same inputs.

+ Results reproduced by [@MankyDanky](https://github.com/MankyDanky) on 2026-11-28 using a Modal H200.
