# Arabic News Summarization with ALLaM-7B: Fine-Tuning and Quantization Benchmark

Does fine-tuning help an Arabic LLM write news summaries, and how much quality is lost when the model is compressed to run on smaller hardware?

This project fine-tunes **ALLaM-7B-Instruct** with **QLoRA** on Arabic news summarization (XL-Sum), quantizes the fine-tuned model to **Q8_0** and **Q4_K_M** with llama.cpp, and benchmarks **6 model versions** (3 precisions, before and after fine-tuning) on the same 200 held-out articles.

## Key results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg. words | Size |
|---|---|---|---|---|---|
| Base BF16 | 0.205 | 0.068 | 0.162 | 37.8 | 14.0 GB |
| Base Q8_0 | 0.216 | 0.071 | 0.166 | 40.8 | 7.4 GB |
| Base Q4_K_M | 0.213 | 0.068 | 0.165 | 41.6 | 4.3 GB |
| Fine-tuned BF16 | 0.317 | 0.149 | 0.277 | 20.2 | 14.0 GB |
| Fine-tuned Q8_0 | 0.344 | 0.161 | 0.297 | 19.6 | 7.4 GB |
| **Fine-tuned Q4_K_M** | **0.342** | **0.164** | **0.299** | **18.9** | **4.3 GB** |

![ROUGE-L before and after fine-tuning](results/rougeL_before_after.png)

- **Fine-tuning helps a lot:** ROUGE-L rose by about 0.12 in every precision, and summaries shrank from about 38 words to about 20, matching the 22-word reference summaries. The model learned the BBC summary style.
- **Quantization did not hurt:** after fine-tuning, Q4_K_M is 3.3× smaller than BF16 with the same quality. Its small lead over BF16 is within noise for 200 articles.

## Pipeline

1. **Data:** load XL-Sum Arabic, keep articles of 300–2,000 characters, remove duplicates, and sample 2,000 train / 100 validation / 200 test articles from the official splits.
2. **Baseline:** score the 3 base models (BF16 with transformers, Q8_0 and Q4_K_M with llama.cpp).
3. **Fine-tuning:** QLoRA on the BF16 model for 1 epoch.
4. **Merge:** merge the LoRA adapter into the BF16 weights.
5. **Quantize:** convert the merged model to GGUF and quantize it to Q8_0 and Q4_K_M.
6. **Evaluate:** score the 3 fine-tuned models with the same prompt, settings and test set.
7. **Add-on:** a temperature sweep (0 to 1.3) on 20 test articles.

## Method

**Model:** [`humain-ai/ALLaM-7B-Instruct-preview`](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview), chosen because it is trained heavily on Arabic and is available both in BF16 and as GGUF.

**Fine-tuning (QLoRA):**

| Setting | Value |
|---|---|
| Base model loading | 4-bit NF4 (bitsandbytes) |
| LoRA rank / alpha | 16 / 32, on all 7 attention and MLP projections |
| Learning rate | 2e-4, cosine schedule |
| Effective batch size | 16 |
| Max sequence length | 1,024 tokens |
| Epochs | 1 |
| Loss | computed on the summary only, not the article (prompt/completion format in TRL's `SFTTrainer`) |
| Hardware | single 24 GB NVIDIA L4 GPU (Google Colab) |

**Quantization:** GGUF models can't be trained, so the fine-tuned BF16 model was converted with llama.cpp's `convert_hf_to_gguf.py` and compressed with `llama-quantize`. The chat template is carried into the GGUF file, so prompts are formatted the same way in transformers and llama.cpp.

**Evaluation:**
- Greedy decoding, repetition penalty 1.1, up to 96 new tokens, so every model is tested the same way and results can be repeated.
- ROUGE-1, ROUGE-2 and ROUGE-L with a **custom Arabic tokenizer**. The default `rouge_score` tokenizer deletes Arabic characters and scores everything 0, so this one strips diacritics and normalises alef forms.
- Summary length and side-by-side examples, because ROUGE only measures word overlap with one reference.

## Temperature sweep (add-on)

All 6 models were also run at temperatures 0, 0.3, 0.7, 1.0 and 1.3 on the first 20 test articles. The fine-tuned model was retrained for this notebook with the same data, seed and settings, so its scores at temperature 0 differ slightly from the main benchmark.

| Model | T = 0 | T = 0.3 | T = 0.7 | T = 1.0 | T = 1.3 |
|---|---|---|---|---|---|
| Base BF16 | 0.177 | 0.173 | 0.116 | 0.112 | 0.028 |
| Base Q8_0 | 0.165 | 0.164 | 0.175 | 0.116 | 0.066 |
| Base Q4_K_M | 0.170 | 0.185 | 0.156 | 0.133 | 0.068 |
| Fine-tuned BF16 | 0.223 | 0.236 | 0.232 | 0.158 | 0.044 |
| Fine-tuned Q8_0 | 0.264 | 0.250 | 0.229 | 0.156 | 0.048 |
| Fine-tuned Q4_K_M | 0.263 | 0.250 | 0.211 | 0.169 | 0.046 |

*ROUGE-L on 20 test articles.*

- **Up to 0.3**, scores stay about the same as greedy decoding.
- **From 0.7 to 1.0**, ROUGE-L drops for most models and the summaries get longer.
- **At 1.3**, every model collapses (ROUGE-L 0.07 or lower): the summaries lose coherence and some mix in English words.
- The fine-tuned models stay ahead of the base models at every temperature below 1.3.

This supports using greedy decoding (temperature 0) for the main benchmark: it scores as well as low temperatures and gives the same output every run.

## Limitations

- ROUGE counts word overlap with a single reference. A good summary in different words can score low, and a high score doesn't prove the summary is factually correct.
- 200 test articles is enough for clear differences (base vs fine-tuned) but not for small ones (BF16 vs Q4_K_M after fine-tuning).
- Speed isn't comparable across backends: BF16 ran in batches of 8, while the GGUF models ran one article at a time.

## Repository structure

```
.
├── notebooks/
│   ├── allam_summarization_benchmark.ipynb   # full pipeline: data, baseline, QLoRA, quantization, evaluation
│   └── allam_temperature_sweep.ipynb         # temperature add-on
├── results/                                  # ROUGE-L chart
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

1. Open `notebooks/allam_summarization_benchmark.ipynb` in Google Colab with a GPU runtime (24 GB, such as an L4, is enough for QLoRA).
2. Add your Hugging Face token to Colab Secrets as `HF_TOKEN`.
3. Run the cells in order. The notebook installs the libraries it needs.

## Tools

Python, PyTorch, Hugging Face Transformers, Datasets, PEFT, TRL, bitsandbytes, llama.cpp (llama-cpp-python), rouge-score, pandas, Matplotlib.

## Data and model licenses

- **Dataset:** [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum) (Hasan et al., 2021), Arabic subset. Check its license before reusing the data.
- **Model:** ALLaM-7B-Instruct-preview by HUMAIN. Check the license on its model page before reusing it.
- **Code in this repository:** MIT License.

## Author

**Layan Alshedokhi**, Data Science & Artificial Intelligence Diploma, Tuwaiq Academy (2026)

[LinkedIn](https://www.linkedin.com/in/layan-alshedokhi) · [GitHub](https://github.com/layanalshedokhi)
