# Porting neuron-lens to GLM-4-32B-Base: implementation plan

Written 2026-11-11 (evening) while both GPUs were fitting the S-lens and the R-lens refit. This is a plan only: nothing
here has been implemented or run. Every claim about "their" pipeline cites the cloned source; every cost is an
estimate from measured speeds on this box (wiki page 11) or a FLOP count, and is marked as such.

## Decisions (the user, 2026-11-11 evening)

**Aim first: see whether this is insightful for our own work.** A catalog to share comes later.
- **Lens corpus:** our rollouts (`data/mixed_ids.bin`), as for tonight's fits.
- **Activation corpora:** our rollouts plus FineWeb (`fineweb_ids.bin`).
- **Later, only if we decide to share with the neuron-lens authors:** DCLM for the lenses, their four activation corpora, and the exact export (section 2 / stage 7). The export stays specified but is not the first target.
- **Q4 (`[gMASK]<sop>` document prefix):** no. Documents start as they do everywhere else in our stack.
- **Q5 (reusing their code):** yes. Reviewed functions may be copied from their MIT code with their copyright and licence notice kept.
- **Q1 (exact probing):** not decided yet. It matters only for the `mid`-point refit.
- **Tonight's R-lens refit:** keeps running (no change requested).

**Lean first pass.**
1. Stage 1 weight reads with tonight's lenses. Output reads use the R-lens v2 at the block output, which is the right point. Input reads use the S-lens at block l−1's output, which misses attention l: an approximation until a `mid` refit exists.
2. Stage 2 activation pass (top firings per neuron and head) on rollouts + FineWeb.
3. Look at the neurons that matter to our experiments, for example those writing along the L40-43 probe and regulated directions.
4. Then decide on stages 3-5 and the `mid` refit.

Sources read:

- `neuron-lens-src/` = github.com/stdlogits/neuron-lens at commit `849bfe1` (cloned 2026-11-11, depth 50, MIT). Paths
  below without a prefix are relative to it (for example `scripts/06_activations.py:505`).
- `neuron-lens.com/` = the site source at HEAD `c284998` (AGPL-3.0). Cited as `site:<path>:<line>`.
- The Hub catalog `stdlogits/neuron-lens` (CC BY 4.0): its file listing with sizes, its dataset card, the whole of
  `qwen3-8b/heads/labels.parquet`, and only the parquet footers (schemas) of one file of every other table. These
  3.3 MB are in `neuron-lens-src-hf/` (untrusted data; read with `python3 -I` from the scratchpad).
- Our stack: wiki pages 01, 03, 11; `llama.cpp/tools/jspace/{jlens.h,jlens-graph.cpp,jlens-fit.cpp,jlens-readout.cpp}`,
  `tools/server/server-jlens.cpp`, `tools/homeo/homeo-capture.cpp`, `base-model-welfare/runs/lensfit_chain.sh`, and
  the GGUF header of the model file (read on the CPU with gguf-py).

---

## 0. Summary

**What we produce.** A folder `glm-4-32b-base-32k/` laid out exactly like one model folder of the Hub dataset
`stdlogits/neuron-lens`. It holds `neurons/{reads,acts,drivers,edges,firings,sources}/L00..L60.parquet`,
`heads/{reads,acts,drivers,sources}.parquet`, `docs.parquet` and `token_counts.pt`. The `labels` tables come later.
The model's `tokenizer.json` goes with it. Every column name, dtype, list length, padding value, row order and
string format matches their release (section 2). The site never reads this parquet: the maintainers run
`site:scripts/neurons/build-neuron-catalog.py` on the folder to make the site's JSON and binary files. On their side,
adding a model also needs a builder profile and a `models.ts` entry; we can supply both, filled in (section 10).

**The biggest technical gap.** Their lenses are fitted at two points per layer: `out`, the layer output, and `mid`,
the MLP input after attention. Ours only exist at `out`. Every input-side read, every head's write read and the
`firings` reads need `mid`. So both lenses must be refitted anyway. When we do, three things should change:

- add `mid` targets to `jlens-fit`;
- set the R-lens target to the last block (60), as theirs is, not 59;
- fit on their corpus, the first 1,000 DCLM documents.

Tonight's two fits then become a corpus-dependence cross-check, like their chat-vs-DCLM comparison.

**The biggest quality gap.** Tonight's fits use 16 random probes per window, about 63k probes in all. That leaves
roughly 30% relative Frobenius noise per lens, so we would expect a split-half difference of about 0.6. Theirs is at
most 0.06, from exact basis probing on 1,000 documents. At equal GPU time, exact probing has about 2-3 times less
noise than random probing (section 3.4). It is also a small change to `jlens-fit` (`--basis`), and it removes most of
the accumulation cost. I recommend it, but it is the user's decision.

**Stages on our stack.**

| stage | where | main new code | GPU wall time (both 3090s), estimate |
|---|---|---|---|
| 0 lens refits (`mid`, target 60, DCLM) | `jlens-fit` (C++) | `--mid`, `--basis`, pinned downloads | about 21 h at the recommended 32 + 24 windows (12-35 h by window count; section 3.4) |
| 0 corpus, tokens, kept set | Python | corpus builder from their provenance ids | none |
| 1 weight reads | Python + torch (CPU or one GPU) | port of `08_reads.py`, GLM geometry, GGUF dequant | 0.5-1 h on one GPU, or 4-6 h on CPU |
| 2 activation pass | new `jspace` tool (C++) + Python tables | per-layer taps in `glm_block`, CPU histograms | 2.5-3.5 h |
| 3 token drivers | same tool, prefix-cached multi-sequence chunks | multi-sequence mask, in-graph reductions | 2.5-3.5 h |
| 4 weight edges | Python + torch | port of `16_edges.py` | 0.3-0.5 h on one GPU, or 4-5 h on CPU |
| 5 firings + sources | new `jspace` tool (C++) | full-stack taps per document, source splits through quantized weights (`out_prod`) | 5-12 h |
| 7 export + checks | Python | schema validator, cards, profile | none (plus about 1-1.5 h for the optional steering check) |

Total: **about 35-40 h of both GPUs at the recommended settings** (70-80 GPU-hours; about 23-57 h across the ranges
above), with the lens refits the largest single item. That excludes development runs and labels (section 11: 1-2
weeks of both GPUs for every neuron with a local model).

**Time-sensitive.** `runs/lensfit_chain.sh` deletes the even/odd shard files once each merge is complete. The S-lens
shards go first, around 23:00 tonight (shard 1 is the slower one). Those shards are exactly the even/odd split halves,
which is what a split-half reliability check needs, and once deleted that check is lost for tonight's fits. To keep
them, hard-link the shards after the fits finish and before the `rm`. A hard link made now would point at an old
checkpoint inode, because each checkpoint is a write to `.tmp` followed by a rename. A watcher that waits for
`jlns_merge.py` to start would do it, for example:

```sh
until pgrep -f 'jlns_merg[e].py .*slens_rollout_mixed.jlns' >/dev/null; do sleep 15; done
ln lensfit/slens_rollout_mixed.s0of2.jlns lensfit/keep.slens.s0of2.jlns
ln lensfit/slens_rollout_mixed.s1of2.jlns lensfit/keep.slens.s1of2.jlns
```

Run it from `~/prog/llm-tests`, in the background. The `[e]` stops the pattern matching the watcher's own command
line. The R-lens refit's shards are merged and deleted the same way around 08:00. Use the same loop with
`rlens_rollout_mixed_v2` in place of `slens_rollout_mixed`. It can run alongside the S-lens loop, because its
pattern only matches the R-lens merge. Keeping both shards costs 18.4 GB per lens of the 130 GB free on
this disk. This plan did not do it: the processes were not to be touched. If the shards are lost, the
refit's shards serve the same purpose (section 3.5).

---

## 1. Facts about our model that the port depends on

Read from the GGUF header (`GLM-4-32B-Base-32K.i1-Q4_K_S.gguf`):

- **Source model.** `general.source.url = arcee-ai/GLM-4-32B-Base-32K`, a 32K-context version of
  `THUDM/GLM-4-32B-Base-0414`. `general.license = mit`. Arcee's own model card still needs checking for its licence.
- **Shape.** 61 blocks, `n_embd` 6144, `n_ff` 23040, 48 query heads, 2 KV heads (so 24 query heads share each KV
  head), head dim 128, `rope.dimension_count` 64 (half of each head rotates), `rope.freq_base` 10000, RMS eps
  `1e-5`.
- **Tensors.** 613 = 3 + 61 × 10. There are **no projection biases** (no `attn_q.bias` etc.). That matters because
  neuron-lens refuses projection biases (`neuron_lens/layers.py:460-490`).
- **Quant types.** `token_embd` Q4_K, `output` Q6_K (untied), `attn_q`, `attn_k`, `attn_output` and `ffn_up` Q4_K,
  `attn_v` and `ffn_down` Q4_K or Q5_K by layer. The norms are F32.
- **Vocabulary.** `tokenizer.ggml.tokens` has **151,343** entries, and `output.weight` has 151,343 rows (the padded
  151,552 rows of the HF checkpoint are gone). Every id we write must be below 151,343, which the site builder
  requires (`site:scripts/neurons/build-neuron-catalog.py:137-148`).
- **Fused MLP.** `ffn_up` is `[6144, 46080]`. Rows 0..23039 are the gate and rows 23040..46079 are the up projection
  (`jlens-graph.cpp:219-224`, `:863-866`; HF's `gate_up_proj.chunk(2)` puts the gate first). The activation is
  `silu(gate) · up`, and neuron `n` is coordinate `n` of `ffn_down`'s input.
- **Sandwich norms.** Each block computes `h_mid = h + post_attention_norm(attn(attn_norm(h)))` and then
  `h_out = h_mid + post_ffw_norm(mlp(ffn_norm(h_mid)))` (`jlens-graph.cpp:205-252`). That is Gemma 4's layout
  without the layer scalar, so every place their code branches on Gemma's post-norms applies to GLM:
  - a neuron's write is `γ_post_ffw ⊙ W_down[:, n]` (`neuron_lens/neurons.py:27-37`, `arch.py:223-228`);
  - a head's write is `γ_post_attn ⊙ W_O^h` (`arch.py:209-214`);
  - the per-position scales `rsqrt(mean(x²) + eps)` of the post-norms are held as the LN rule holds them
    (`arch.attn_scale`, `arch.mlp_scale`: `arch.py:217-234`).
  
  `mid` is the input of `ffn_norm`, which is `ffn_inp` in our graph.
- **RoPE.** NORM mode (adjacent pairs `2i, 2i+1`) on the first 64 dims of each head, angle `pos · 10000^(-2i/64)`.
  Their `heads.rope_mean` (`neuron_lens/heads.py:34-41`) assumes the other layout (rotate-half, `cat([f, f])`). GLM
  needs an interleaved variant: `repeat_interleave(2)` of the 32 frequencies, pair rotation, and identity on dims
  64..127.
- **No q/k norms.** Their QK reads average the q/k norms' true derivative (`heads.norm_derivative`, fed by
  `06_activations.py:219-230`). For GLM that factor is only the input norm's scale, a positive scalar per head, and
  every QK output is a z-score, which a positive scale doesn't change. So `Aq = Ak = I` is exact for our purposes.
- **Final norm.** Plain `x · rsqrt(mean(x²) + eps) · γ` with no softcap. Their reads use `eps = 1e-6` whatever the
  model (`neuron_lens/readout.py:12-14`), so we use 1e-6 too, to match their probabilities, not the model's 1e-5.
- **Tokenizer.** In our stack no BOS is added (wiki 01). The HF tokenizer of the 0414 models may prepend
  `[gMASK]<sop>` through its post-processor; this needs checking when we fetch `tokenizer.json`. The plan is
  bare text, always tokenized with `add_special_tokens=False`. That matches every lens fit and experiment here, and
  it makes position 0 the sink, as in Qwen3-8B, so their `NEURON_FROM = 1` applies unchanged
  (`scripts/06_activations.py:89`). This is an open decision (section 15). Tokenization happens once, in Python with
  HF `tokenizers`, and the ids go to the C++ tools, so llama.cpp's GLM4 pre-tokenizer never enters. A one-off check
  that llama.cpp's tokenizer gives the same ids on the corpus is still worth running.

---

## 2. The target: their catalog format, exactly

### 2.1 Two layers of contract

What the browser reads (JSON, fixed-width `graph.bin` records, deflated unit packs on Cloudflare R2) is made by
`site:scripts/neurons/build-neuron-catalog.py` from a folder laid out like the Hub release plus a `tokenizer.json`.
So what we deliver is the Hub-release folder. Their release script stages exactly that folder: `catalog_files()` at
`scripts/12_release.py:178-189` lists `neurons/<t>/L*.parquet`, `heads/<t>.parquet`, `docs.parquet`,
`token_counts.pt` and `causal/causal.pt`.

The builder takes the model from the folder's name (`MODEL = basename(catalog)`; `P = PROFILES[MODEL]`,
`site:build-neuron-catalog.py:130-131`). The name must be a key of `PROFILES` (`:69-80`), or the build crashes. Their
own naming rule is the model id's last path segment, lowercased (`catalog_dir`, `neuron_lens/catalog.py:42-43`). For
`arcee-ai/GLM-4-32B-Base-32K` that gives **`glm-4-32b-base-32k`**. The same slug has to appear in the folder name,
in `PROFILES`, in `index.json`'s `id`, as the `catalog.json` key and in the URL (`site:src/lib/data.ts:13`,
`lens.svelte.ts:91`).

### 2.2 Folder layout (`glm-4-32b-base-32k/`)

| path | rows | required by the builder | made by |
|---|---|---|---|
| `neurons/reads/L{LL}.parquet` | 46,080 per layer (2 × 23,040) | yes (a missing layer is skipped and shown as missing) | stage 1 |
| `neurons/acts/L{LL}.parquet` | 46,080 | yes (the build crashes without it) | stage 2 |
| `neurons/drivers/L{LL}.parquet` | 46,080 | yes | stage 3 |
| `neurons/edges/L{LL}.parquet` | 46,080 | optional | stage 4 |
| `neurons/firings/L{LL}.parquet` | 46,080 | optional | stage 5 |
| `neurons/sources/L{LL}.parquet` | 46,080, **L01-L60 only** (theirs: L01-L35 for Qwen) | optional | stage 5 |
| `neurons/labels/L{LL}.parquet` | 46,080 | optional (titles fall back to peak tokens) | stage 6 (later) |
| `heads/reads.parquet` | 2,928 (61 × 48) | yes | stage 1 |
| `heads/acts.parquet` | 2,928 | yes | stage 2 |
| `heads/drivers.parquet` | 2,928 | yes | stage 3 |
| `heads/sources.parquet` | 2,928; must cover every `layer·48+head` | optional | stage 5 |
| `heads/labels.parquet` | 2,928 | optional (its presence sets `labelled`) | stage 6 |
| `docs.parquet` | about 64k | release file (not read by the builder) | stage 2 |
| `token_counts.pt` | — | release file | stage 0 |
| `causal/causal.pt` | — | release file, optional | the steering check (section 12) |

`L{LL}` is two-digit (`neuron_table`, `neuron_lens/catalog.py:97-98`). Both GLM's 61 layers and its neuron ids fit
every id pattern on the site. Layers are `\d{1,2}` and neurons `\d{1,5}`. The largest pole id, 2,810,879, fits a
u32, and the largest head id, 2,927, fits under the 28-bit channel shift.

**Size estimate.** Qwen3-8B's neuron tables total 11.6 GB: reads 4.60, firings 3.55, sources 1.06, edges 0.81,
drivers 0.78, acts 0.70 and labels 0.12. Scaled by poles (×3.18), GLM's would be about **37 GB of parquet**. Heads
add about 45 MB. On the site side, `graph.bin` alone would be 2 × 23,040 × 800 B × 61 ≈ 2.25 GB, and the whole site
build perhaps 6-8 GB. Their R2 free tier is 10 GB and already holds about 6 GB, per the site agent's reading of
`site:AGENTS.md:121,177`. Hosting is the maintainers' cost to weigh.

### 2.3 Conventions every table follows

- **Row order.**
  - Neuron tables: the + poles of neurons 0..23039, then the − poles, in blocks rather than interleaved
    (`neuron_keys`, `neuron_lens/catalog.py:168-171`). Key columns come first: `layer` int16, `neuron` int16,
    `pole` int8 (+1 / −1).
  - Head tables: layer-major, with `layer` int16, `head` int16 and `kv_head` int16. For GLM, `kv_head = head // 24`
    (`head_keys`, `catalog.py:174-180`).
  - The builder relies on these orders by position (`site:build-neuron-catalog.py:508,613`).
- **Token lists** (`put`, `catalog.py:161-165`) are three columns per read:
  - `<read>_ids`: `fixed_size_list<int32>[64]`;
  - `<read>_val`: `fixed_size_list<float32>[64]`;
  - `<read>_str`: the first 8 entries decoded, ` | `-joined (`joined`, `catalog.py:156-158`). Decoding is
    `tok.decode([i])` with `\n → ⏎` and `\r → ␍` (`vocab`, `catalog.py:119-122`).
  
  A short list is padded with −1 and NaN (`catalog.py:10-11`). The builder needs every list column to have the same
  length, 64 (`mat()`, build:222-225). Weight-read lists must be full, because the builder doesn't filter −1 there
  (build:543,697,722).
- **The kept set.** Every token list covers only the kept tokens: those seen at least 5 times in the four activation
  corpora, minus tokens whose decode contains `�` (`kept`, `catalog.py:126-134`; `MIN_COUNT`, `:35`). Counts come from
  whole documents, not truncated to 256 tokens (`scripts/03_token_counts.py:31-33`). Qwen keeps 103,830 of 151,669
  tokens and Gemma 123,774 of 262,144. GLM's vocabulary is Qwen-sized, so expect roughly 100-115k.
- **`TOP = 64`** for every ranked list (`catalog.py:34`).
- **Contexts.** `context()` (`catalog.py:188-202`) gives 12 tokens before, the firing token in `⟦ ⟧`, then 3
  tokens after. For heads, the attended token is wrapped in `⟪ ⟫`, and if it is more than 12 back, its own 4 + 1 + 2
  tokens come first, then ` … `. Newlines become `⏎`. The first `N_CONTEXTS = 5` contexts are joined by ` ‖ `
  (`catalog.py:37`).
- **Peak-token strings.** `peak_tokens`, `next_tokens` and `src_tokens` are `f"{tok.decode([t])!r}×{k}"` for the 5
  commonest, ` | `-joined (`scripts/06_activations.py:526-528, 576-578`). That is Python `repr`, and the builder
  parses it back as such (build:264-279). Writing the tables from Python reproduces this byte for byte.
- **Files.** One row group per file, written by pyarrow (their footers say `parquet-cpp-arrow 26.0.x`; ours is 21.0,
  which is fine).

### 2.4 Schemas (from the release's footers)

These are copied from the footers of `qwen3-8b/*` files. `fsl<T>[64]` means `fixed_size_list<T>[64]`.

- **`neurons/reads`**:
  - keys;
  - float32 columns `w_norm`, `cos_gate_up`, `cos_write_gate`, `cos_write_up`, `null_share`, `vocab_skew`,
    `vocab_kurt`;
  - `{_ids,_val,_str}` for each of `write_R`, `write_R_z`, `write_S`, `write_S_z`, `write_orth_R`,
    `write_orth_R_z`, `write_orth_S`, `write_orth_S_z`, `read_R`, `read_R_z`, `read_S`, `read_S_z`.
- **`neurons/acts`**:
  - keys;
  - float32 columns `act_top`, `act_max`, `pos_share`, `rate`, `rate_dclm`, `rate_zh`, `rate_code`, `rate_chat`,
    `q50`, `q90`, `q99`, `q999`, `mean`, `std`, `neg_lobe`;
  - strings `peak_tokens`, `next_tokens`, `contexts`;
  - `top_doc` fsl<int32>[64], `top_pos` fsl<int16>[64], `top_val` fsl<float>[64], `top_gate` fsl<halffloat>[64];
  - `first_max` float, `first_tokens` string, `first_chat` float, `cur_mode` float, `next_mode` float.
- **`neurons/drivers`**: keys; `drivers_{ids,val,str}`, `drivers_sum_{ids,val,str}`.
- **`neurons/edges`**: keys; for `in_` and `out_`, each of `layer` fsl<int16>, `neuron` fsl<int16>, `pole`
  fsl<int8>, `push` fsl<float> and `cos` fsl<float>.
- **`neurons/firings`**:
  - keys; `n_firings` int16, `parallel` float, `orthogonal` float;
  - `{_ids,_val,_str}` for `before_R`, `before_R_z`, `before_S`, `before_S_z`, `mlp_R`, `mlp_R_z`, `mlp_S`, `mlp_S_z`,
    `pred`, `pred_z`.
- **`neurons/sources`**:
  - keys; `n_contexts` int16; `emb_share`, `neurons_share`, `heads_share` float;
  - `driven_head_layer` fsl<int16>, `driven_head` fsl<int16>, `driven_head_share` fsl<float>;
  - `driven_layer` fsl<int16>, `driven_neuron` fsl<int16>, `driven_pole` fsl<int8>, `driven_share` fsl<float>;
  - `with_layer`, `with_neuron`, `with_pole`, `with_lift`, `with_co`, with the same types.
- **`neurons/labels`**: keys; `fires` string, `fires_conf` float, `writes` string, `writes_conf` float, `note` string.
- **`heads/acts`**:
  - keys;
  - float columns `out_top`, `out_max`, `rate`, `rate_dclm`, `rate_zh`, `rate_code`, `rate_chat`, `q50`, `q90`,
    `q99`, `q999`, `mean`, `std`, `sink`, `prev`, `self`, `induction`, `duplicate`;
  - `top_doc` fsl<int32>, `top_pos` fsl<int16>, `top_val` fsl<float>, `src_pos` fsl<int16>;
  - strings `peak_tokens`, `src_tokens`, `contexts`;
  - `out_R_z_{ids,val,str}`; `cur_mode` float, `src_mode` float.
- **`heads/drivers`**: keys; `drivers_{ids,val,str}`, `keys_{ids,val,str}`.
- **`heads/reads`**:
  - keys;
  - floats `ov_R_copy`, `ov_S_copy`, `qk_self_S`, `qk_self_R`, `qk_ctx_rho`, `qk_ov_rho`;
  - `{_ids,_val,_str}` for `ov_R`, `ov_R_neg`, `ov_R_z`, `ov_R_neg_z`, `ov_S`, `ov_S_neg`, `ov_S_z`, `ov_S_neg_z`,
    `qk_S`, `qk_S_neg`, `qk_S_z`, `qk_S_neg_z`, `qk_self_S`, `qk_self_S_z`, `qk_self_R`, `qk_self_R_z`. That is 16
    lists. The scalar `qk_self_S` and `qk_self_R` sit next to their list columns, whose names end in `_ids` etc.
- **`heads/sources`**:
  - keys; `n_contexts` int16;
  - per channel `c` in `v`, `q`, `k`: `{c}_emb_share`, `{c}_neurons_share`, `{c}_heads_share` float; the lists
    `{c}_driven_head_layer`, `{c}_driven_head`, `{c}_driven_head_share`, `{c}_driven_layer`, `{c}_driven_neuron`,
    `{c}_driven_pole`, `{c}_driven_share`;
  - `with_{layer,neuron,pole,lift,co}`.
- **`heads/labels`**: keys; `fires`, `fires_conf`, `attends`, `attends_conf`, `writes`, `writes_conf`, `note`.
- **`docs.parquet`**: `doc` int32, `slice` string, `line` int32, `tokens` int16. Qwen's has 63,990 rows.
- **`token_counts.pt`**: `torch.save({"counts": [vocab] int64, "by_slice": {slice: [vocab]}, "tokenizer": id})`
  (`scripts/03_token_counts.py:37`).

We write every column, so that the folder also works with their Python API (`neuron_lens.catalog`) and their dataset
card. The builder reads only a subset (2.5).

### 2.5 What the site builder reads from each table

Taken from `site:scripts/neurons/build-neuron-catalog.py` (reading of 2026-11-11). Line references are to that file.

**Neuron tables** (`:465-475, :600-604`):

- **`reads`** (required):
  - `neuron`, `pole`, `vocab_skew`, `vocab_kurt`, `cos_write_gate`, `cos_write_up`;
  - `_ids` and `_val` of `read_S`, `read_S_z`, `read_R`, `read_R_z`, `write_S`, `write_S_z`, `write_R`, `write_R_z`,
    `write_orth_R`, `write_orth_R_z`, `write_orth_S`, `write_orth_S_z`.
  
  The `_str` columns are not read.
- **`acts`** (required): `act_top`, `act_max`, `rate`, `rate_dclm`, `rate_zh`, `rate_code`, `rate_chat`,
  `pos_share`, `peak_tokens`, `next_tokens`, `contexts`, `cur_mode`, `next_mode`.
- **`drivers`** (required): `drivers_ids`, `drivers_val`.
- **`labels`** (optional): `fires`, `writes`, `note`, `fires_conf`, `writes_conf`.
- **`firings`** (optional): `_ids` and `_val` of `before_R`, `before_S`, `mlp_R`, `mlp_S`, `pred` and their `_z`;
  `parallel`, `orthogonal`, `n_firings`.
- **`edges`** (optional): `in_layer`, `in_neuron`, `in_pole`, `in_push` and the same for `out_`.
- **`sources`** (optional): `driven_layer`, `driven_neuron`, `driven_pole`, `driven_share`, `driven_head_layer`,
  `driven_head`, `driven_head_share`, `with_layer`, `with_neuron`, `with_pole`, `with_co`, `neurons_share`,
  `heads_share`, `emb_share`.

**Head tables** (`:663-679, :701-744`):

- **`acts`** (required): `layer`, `head`, `kv_head`, `out_top`, `out_max`, `rate`, the four `rate_*`,
  `peak_tokens`, `src_tokens`, `contexts`, `sink`, `prev`, `self`, `induction`, `duplicate`, `cur_mode`,
  `src_mode`, `out_R_z_ids`.
- **`drivers`** (required): `drivers_ids`, `drivers_val`, `keys_ids`, `keys_val`.
- **`reads`** (required): `_ids` and `_val` of all 16 lists in `HEAD_READS` (`:93-94`), plus `ov_R_copy`,
  `ov_S_copy`, `qk_self_S`, `qk_self_R`, `qk_ov_rho`, `qk_ctx_rho`.
- **`labels`** (optional).
- **`sources`** (optional): the `v`, `q`, `k` lists and shares, plus `with_*`.

**What the builder computes from these:**

- Strength percentiles: the mean of the top-8 `_val` within the layer for poles, and over all heads for heads.
- A hub filter (`HUB = 0.03`, `:88`).
- `SILENT = 0.05` applied to `act_top` (`:90`). This is an absolute threshold, so our activation scale matters. GLM's
  residual grows to |h| ≈ 1,237 at L59 (wiki 01), but MLP activations, not residuals, are what count here.
- The 16 strongest links per relation (`K = 16`, `put_wires`, `:331-333`).
- Which reads to trust at each depth (`BAND_LENSES`, `:82`, through the profile's bands).
- Agreement flags between lenses, or between a lens and a measurement.

**What changes for GLM.** Only the profile's numbers, with no code changes, provided the folder obeys 2.3.

---

## 3. Lenses: their conventions, ours, and how to make them comparable

### 3.1 Their estimator

From `neuron_lens/transport.py` and `docs/design.md:33-93`:

- **R-lens.** `J_L = mean_t Σ_{t'≥t} ∂h_final(t') / ∂h_L(t)`, where `h_final` is the **last** layer's output before
  the final norm (`transport.py:5-9, 191-223`).
  - It has two source points per layer (`TARGETS`, `transport.py:45`): `out`, the outputs of layers 0..n−2 (the last
    layer's row is the identity in the release, `scripts/12_release.py:143-147`), and `mid`, the MLP input of every
    layer.
  - It is read with `W_U` after the final norm (`readout.layer_reads`).
- **S-lens.** `K_L = mean_t Σ_{s≤t} ∂h_L(t) / ∂e(s)`, with targets `mid` and `out` for every layer
  (`transport.py:150-188`). A covector `c` scores token `v` as `c · K_L (e_v − ē)`. The mean `ē` is taken over the
  **kept** tokens' embeddings (`scripts/08_reads.py:114-115`).
- **Rules (RelP).**
  - Every decoder RMSNorm holds its rsqrt (LN rule); `silu(g)` becomes `sigmoid(g)·dg` (identity rule); `silu(g)·u`
    passes half of each factor's change (half rule, β = 0.5).
  - Attention and the q/k norms keep the true derivative (`neuron_lens/layers.py:1-26`, `rules.py:36`).
  - Ours (wiki 03) are the same rules on the same four GLM norms, and `--slens` is the exact transpose of the R-lens
    backward after the 2026-11-11 fix. **This matches.**
- **Positions.**
  - Seeds and reads go at `[16, T−1)` (`transport.py:30-35, 90-93`), and the seed is the same vector at every valid
    position (the J-lens's sum over offsets).
  - Ours, `--xpos --skip-first 16`, does the same. **This matches.**
- **Normalization.**
  - Each document contributes its mean over positions; documents weigh equally, and the lens is the mean over
    documents (`Accumulator.mean`, `transport.py:59-62`).
  - Ours is `M / n_positions`, with n_positions = probes × valid positions (`jlens-fit.cpp:55-60, 384`). With
    equal-length windows that is the same estimator. **This matches.**
- **Probing.**
  - **Theirs is exact.** Every one of the `d_model` basis directions goes through every document, `dim_batch` at a
    time (`_seed`, `transport.py:142-147`; `design.md:47-48`).
  - **Ours is random:** 16 Gaussian probes per window (`jlens-fit.cpp:357-366`). **This does not match.** See 3.4.
- **Corpus.**
  - Theirs: rows [0, 1000) of `HuggingFaceFW/dclm_100BT-shuffled` at revision `2fa015e4`, each cut to 4,000
    characters and 128 tokens, dropping rows under 18 tokens (`scripts/02_fit.py:132`, `neuron_lens/corpus.py:22-34`,
    `data/corpus/dclm.provenance.json`).
  - Ours: `mixed_ids.bin`, 3,941 windows of model rollouts sampled with min_p 0.05, some of them multilingual.
    **This does not match.**
- **Precision.** Theirs is bf16 maps with fp32 sums. Ours uses Q4_K_S weights, with tangent matmuls in f16/TF32.
  This should be noted, but it is not a comparability problem in itself: their own bf16-vs-fp32 difference is 0.7%
  (`design.md:112`).

### 3.2 Mismatches and what to do about each

| # | mismatch | effect if ignored | resolution |
|---|---|---|---|
| M1 | **No `mid` targets** | `read_R`, `read_S`, `ov_R`, `ov_S`, `out_R_z`, `before_R` and `before_S` have no lens. Any substitute, such as `J^out_{L−1}` (which adds layer L's attention path) or `K^out_{L−1}` (which drops it), is what their "lens rule" calls an extrapolation (`design.md:55-56`) | **Add `--mid` to `jlens-fit` and refit both lenses.** In the S-lens tangent graph, `mid` is `dffn` in `glm_block_tangent` (`jlens-graph.cpp:855-856`); expose it as `dl_mid[il]`. In the R backward, read `ggml_graph_get_grad(gb, ffn_inp[il])` next to `l_out[il]` (`jlens-fit.cpp:611-612`), which means exposing `ffn_inp` from `glm_block` in `jlens_forward` (`jlens.h:100`). Write each target to its own `.jlns` file, so the format and `jlns_merge.py` stay one target per file; add a `site` field (0 out, 1 mid) to the config trailer after the shard fields, and have readers and the merge refuse a mismatch |
| M2 | **R target is block 59** (block 60 empty) | Their `J_out` maps to the last layer's output. With ours, L59's `write_R` reads as identity and L60's as nothing, and `J^mid_60` can't exist | Refit with the default target, the final block (60): don't pass `--target-layer 59`. For L60's `write_R`, use the logit lens exactly (their `None` at the last layer, `scripts/08_reads.py:137`), not `M_60/n`, which is identity plus noise |
| M3 | **Corpus** | Their §1 shows a different lens corpus changes the token order but not the concepts (chat vs DCLM: top-1 agreement 0.31-0.51 early). For a cross-model site, the cleanest choice is the same corpus | Fit the catalog lenses on their DCLM rows (section 4.1). Keep tonight's rollout fits as a cross-check: "rollout-fitted vs DCLM-fitted", as in their §1 |
| M4 | **Probing / noise** | Split-half about 0.6 against their ≤0.06; the tails of the top-64 lists and the `_z` reads become noisy | Exact basis probing (3.4); always report the split-half and read-level agreement per layer (3.5) |
| M5 | Q4_K_S weights | Reads come from dequantized 4-6-bit weights; activations come from quantized matmuls, with about 1-2% per-forward noise between layouts (wiki 11) | Note it in the export card: "all weights and passes from the i1-Q4_K_S GGUF". This is the model the user works with, and requanting is out of scope |
| M6 | Readout eps | Their reads use eps 1e-6 (`readout.py:12-14`) | Use 1e-6 in our port |
| M7 | Matrix orientation | Reading the `.jlns` layout the wrong way round transposes every read | Read the `n_embd²` floats of a layer as a row-major `(n, n)` array `A`. Then **`J = A.T / n_positions`** and **`K = A.T / n_positions`**, in their orientation (J: `[d_final, d_layer]`; K: `[d_layer, d_emb]`). The file stores M[i,j] at `i + j·n` (`jlens-fit.cpp:55-57`), with i the target row (R) or the block-l row (S). Check it numerically with section 12.2, item 2 |

### 3.3 Our model's input norm weight

Their R-lens read of an input direction failed on Gemma 4. They traced it to the non-uniform input-norm weight γ:
std/mean 1.1-4.8, against 0.1-0.3 for Qwen (`docs/findings.md:965-972`). Measured on our GGUF:

- `ffn_norm.weight` has std/mean 0.49-0.58 at L0-L4, 0.25-0.29 at L16-L40 and 0.06-0.12 from L44, with max/median
  at most 3.3.
- So GLM is Qwen-like, and `read_R` with rows × γ should work. The profile's `broken` stays empty unless
  `reads_at_firings` says otherwise.
- `post_ffw_norm` has max/median up to 62 (L4). That concentrates writes on a few dimensions, which is worth
  keeping in mind for `write_R` early, but it is no reason to change anything.

### 3.4 Probing: random (as tonight) versus exact (as theirs)

Noise model:

- **Random probes.** Each lens is a mean of rank-1 terms `J v vᵀ`, so the relative Frobenius error is about
  `sqrt(d / P)` for P probes. The split-half difference between two halves of P/2 probes is about
  `sqrt(2) · sqrt(2d/P)`. Tonight's lenses have P ≈ 63k, so 0.31 per lens and about 0.6 split-half. The wiki's
  figure is 33% (wiki 03).
- **Exact basis probing.** The error is only the between-document variance. Their two documents differ by 65%, and
  their split-half is `0.65 / sqrt(N_docs / 2)`, which is 0.03 at 1,000 documents (`findings.md:49-51`).
- **At equal compute** (P = d · N_docs): random has a split-half of about `1.41 · sqrt(2d/P)`, exact about
  `0.65 · sqrt(2d/P)`. Exact is about 2.2× better, provided the per-document deviation for GLM on DCLM is like
  Qwen's. This is their own conclusion (`design.md:120-122`).
- **Accumulation cost largely disappears with basis seeds.** Each pass needs only the mean over positions of the
  tangent (S) or cotangent (R) per layer: 61 × 6144 × (directions) floats, against 61 out_prods of `6144²` and a
  9.2 GB download per pass now. `mid` costs almost nothing on top.

Cost per 128-token window, exact, from measured speeds (wiki 11; S: 4.55 s compute per pass of 16 directions on GPU0,
2.6 s per pass of 8 on GPU1; R: 0.62 s per backward):

| lens | per window, GPU0 | per window, GPU1 | windows per hour, both GPUs | split-half at N windows |
|---|---|---|---|---|
| S (6144 directions) | 384 passes × 4.55 s ≈ 29 min | 768 × 2.6 s ≈ 33 min | about 3.9 | N=32: 0.16; N=64: 0.11 |
| R (6144 backwards) | 6144 × 0.62 s ≈ 64 min | about 70 min (est.) | about 1.8 | N=18: 0.22; N=32: 0.16 |

Random probing at equal time, for comparison:

- S at 8 h on both GPUs is about 100k probes (0.48 split-half), against 32 exact windows (0.16).
- R at 10 h on both GPUs is about 55-70k probes (0.6-0.67; tonight's R fit took 9.1 h for 63k probes without
  `mid`), against 18 exact windows (0.22).

**Recommendation.** Add `--basis` (exact probing) and `--mid` to `jlens-fit`.

- **S-lens:** 64 DCLM windows (about 16 h on both GPUs), or 32 windows (about 8 h).
- **R-lens:** 32 windows (about 18 h) or 18 windows (about 10 h).

**A reasonable first budget is S 32 windows + R 24 windows ≈ 21 h of both GPUs**, giving split-halves of about 0.16
and 0.19. That is 3-6× their noise, but 3× better than random probing at the same cost.

Two improvements are optional:

- A batched cotangent backward, as the R-lens map written as the explicit transpose of `glm_block_tangent`, would
  bring R down to S's cost per window, about twice as many windows. It is 2-3 days of work, and `--tangent-check`
  can test it.
- Pinned host buffers for the accumulator downloads matter if we stay with random probing (wiki 11: pinned D2H is
  14× faster).

Notes:

- With exact probing a window must see all 6144 directions, so shards go by window. Use `--shard i/2` with
  `c % 2`: that is exactly their even/odd documents (`transport.py:37-38`).
- Choosing only 32 windows means the first 32 eligible rows (≥128 tokens) of their 1,000. Their `--docs` extension
  keeps the same list (`scripts/01_lens_corpus.py`), so ours is a prefix of theirs.
- If the user prefers random probing (no new code, tonight's settings), use at least 64 probes per DCLM window
  (64k probes, about 6-7 h S + 11-12 h R with `mid`), and expect a split-half around 0.6.

### 3.5 Lens validation we should report (as their §1 does)

- **Split-half per layer**, `‖mean_even − mean_odd‖ / ‖mean‖` (`Accumulator.split_half`, `transport.py:64-72`),
  for each lens and target. Their release stores it as `provenance.split_half` in each lens file
  (`scripts/12_release.py:91-106`).
  - This needs the two shard files kept until it is computed. That means changing the chain so it does not delete
    them after the merge.
  - Disk: four targets × 2 shards × 9.2 GB = 74 GB at the peak if all are kept at once, so compute and delete one
    lens at a time (section 13.3).
- **Read-level agreement** between halves: the share of poles whose write read has the same top-1 token, and top-10
  overlap, at a dozen layers. Theirs is 0.89-0.99 top-1 (`findings.md:52-62`). This is the number that says whether
  our noise matters to the catalog.
- **DCLM vs rollout cross-check.** The same read-level agreement between the new DCLM lens and tonight's
  `slens_rollout_mixed` / `rlens_rollout_mixed_v2`, both `out`. The S-lenses compare directly. For the R-lenses the
  targets differ (59 against 60), so their difference also contains block 60's own effect; read it as an upper
  bound on the corpus effect.

---

## 4. Stage 0: prerequisites

### 4.1 Corpora (Python, CPU, network)

Reproduce their rows from the provenance files (`neuron-lens-src/data/corpus/*.provenance.json`). These are data
files, so they are read, not executed.

| slice | source, revision | rows (their provenance) | our file |
|---|---|---|---|
| lens | `HuggingFaceFW/dclm_100BT-shuffled@2fa015e4`, rows [0, 1000) | 1,000 ids | `ourdata/corpus/dclm.jsonl` (or only the first N≥128-token rows for exact probing) |
| dclm | same dataset, rows [1000, 41000) | 40,000 ids | `act-dclm.jsonl` |
| zh | `HuggingFaceFW/fineweb-2` `cmn_Hani@af9c1333`, first rows | 8,000 ids | `act-zh.jsonl` |
| code | `codeparrot/codeparrot-clean@35a59fb0`, first rows, leading comment and blank lines stripped (`05_act_corpus.py:42-47`) | 8,000 ids (7,990 survive the length filter) | `act-code.jsonl` |
| chat | `HuggingFaceH4/ultrachat_200k@8049631c`, `test_sft`, first 8,000, as plain `User: …\n\nAssistant: …\n\n` turns (the base-model branch, `05_act_corpus.py:76-77`, as for Gemma) | 8,000 ids | `act-chat-glm-4-32b-base-32k.jsonl` |

- **Writer.** Our own script `base-model-welfare/homeo/nl_corpus.py` streams with `datasets` (row groups over HTTP
  range, as theirs does) and asserts each id against the provenance list.
- **Download size.** Likely 0.5-1.5 GB in streamed parquet/json.gz. The full shards are larger (FineWeb-2 cmn_Hani
  shards are 4.8 GB each, codeparrot's first file 246 MB), but streaming reads only the row groups it needs.
- **Location.** Write under `~/prog/llm-tests/neuronlens/` (new, on the 3.5 TB disk), **never** under `data/`.
- **Tokenization.** `tok(text[:max(4000, 8·256)])["input_ids"][:256]` per document, dropping documents under 9
  tokens (`corpus._rows`, `corpus.py:12-19`; `act_docs`, `:48-60`; min_len `NEURON_FROM + 8`,
  `06_activations.py:630`), in slice order dclm, zh, code, chat (`ACT_SLICES`, `corpus.py:9`). Use
  `add_special_tokens=False` (see section 1). Write flat `int32` ids, doc starts, slice and line, which become
  `docs.parquet` (`06_activations.py:637-639`).
- **Lens corpus.** The first 128 tokens of each DCLM lens row. jlens-fit takes fixed-length windows, so keep only
  rows with at least 128 tokens. Theirs keep rows with at least 18 tokens; most DCLM rows are long, so count the
  dropped ones and note it. Write them concatenated at stride 128 as a `--tokens-file`. That needs no jlens-fit
  change.

### 4.2 Token counts and the kept set (CPU)

`token_counts.pt` comes from all four slices over **whole** documents (`03_token_counts.py:31-33`). The kept set is
`counts ≥ 5`, minus decodes containing `�` (`catalog.py:126-134`). Kept ids are listed in ascending order, which is
the order `put` and `lists` index into. The drivers' sweep order is that set permuted by `randperm(seed 0)`
(`07_drivers.py:60-63`). Use torch's generator to get the same tie-breaking.

### 4.3 The tokenizer file

Fetch `tokenizer.json` from `arcee-ai/GLM-4-32B-Base-32K` (a few MB) into `neuronlens/hf/`, and check:

- `get_vocab_size()` is 151,343;
- the ids match the GGUF's `tokenizer.ggml.tokens`;
- the post-processor behaves as expected (the `[gMASK]<sop>` question in section 1).

It is shipped with the export: the builder decodes every id with it (`site:build-neuron-catalog.py:137-148`).

### 4.4 Dequantized weights (CPU)

Stages 1 and 4 need f32 (or f16) copies of:

- `ffn_up`, split into gate and up;
- `ffn_down`;
- `attn_q`, `attn_k`, `attn_v`, `attn_output`;
- `token_embd`, `output`;
- the norms.

Use gguf-py's `quants.dequantize` (numpy; `import torch` first on this box) one tensor at a time. Cache per layer as
`.npy` f16 in `neuronlens/w/`: about 2 × 31B params at 2 B = **64 GB if cached whole**. Either dequantize on the fly
per layer (seconds each) or cache only `ffn_up`/`ffn_down` (61 × (283M + 142M) × 2 B ≈ 52 GB, too much on top of the
rest). **On the fly is recommended.** A small C++ helper using ggml's `to_float` would be faster, but it isn't needed.

### 4.5 The lens refits (GPU, section 3)

`runs/nl_lensfit.sh` (new): S then R, each `--basis --mid --xpos --skip-first 16`, R with the default target (60),
`--shard i/2` on both GPUs. It keeps the shards, computes the split-half, merges, then converts each lens's mean to
f16 `.npy` per layer (4.6 GB per target) for the readers, and deletes the shards.

---

## 5. Stage 1: weight-only reads

### 5.1 What they compute: neurons (`scripts/08_reads.py:105-163`)

Per layer L, with `wd = write [d, f]`, `a = gate rows × γ_mid`, `b = up rows × γ_mid`, then normalized to unit rows
(`:120-125`, `neurons.directions`, `neurons.py:27-37`):

- **`w_norm`** `= ‖write[:, n]‖`; **`cos_gate_up`** `= â · b̂` (`:128-131`). Both are duplicated for the two poles.
- **`cos_write_gate`, `cos_write_up`** (`neurons.write_cosines`, `neurons.py:54-60`): the cosine of the unit write
  with â and b̂. For the − pole: `−x` on the gate and `+y` on up. Both are multiplied by the lobe sign (−1 for poles
  with `neg_lobe > 0.5`; `catalog.lobe_signs`, `catalog.py:101-105`). **This needs stage 2.**
- **`null_share`** (`:133`): the share of `‖w‖²` in the bottom 1% of eigenvectors of `(W_U diag γ_f)ᵀ(W_U diag γ_f)`,
  over the **full** vocabulary (`:111-112`; `NULL_SHARE = 0.01`, `:98`). For d = 6144 that is the bottom 61
  directions.
- **`vocab_skew`, `vocab_kurt`** (`:134-136`): skew and kurtosis over the kept vocabulary of the logit lens of `+w`
  (renormed by the final norm). The − pole gets `−skew` and the same kurtosis.
- **`write_R`, `write_R_z`** (`:137-139`), via `readout.layer_reads` (`readout.py:85-140`):
  - logits `= unembed[kept] (fp16) @ rms_norm_columns(J_out[L] @ wd, γ_f)`, with eps 1e-6;
  - for the + pole, top-64 of `softmax(logits)` (the softmax runs over the kept tokens only); for the − pole,
    `softmax(−logits)`;
  - `_val` are probabilities;
  - `_z`: each token's logit z-scored across the layer's **f columns**, using the + sign logits. The + pole takes the
    top-64 of z, the − pole the top-64 of −z.
  - At the last layer, J is `None` (logit lens).
- **`write_S`, `write_S_z`** (`:140-143`, `readout.s_tops`, `readout.py:143-160`):
  - `sw = (K_out[L]ᵀ wd)ᵀ` (the write used as a covector on the layer output), each row normalized to unit length;
  - scores `= sw · emb_c[kept]ᵀ` in fp16, where `emb_c` is the kept embeddings minus their mean;
  - raw top-64 for each sign (sign × score); z across the f rows per token, then top-64 per sign.
- **`write_orth_R`, `write_orth_S`** with `_z` (`:144-152`): the same of `orthogonal_write` (`neurons.py:63-69`). It
  removes the write's components along â and along `b̂` orthogonalized against â.
- **`read_R`, `read_R_z`** (`:153-157`):
  - `c = read_rows(â, b̂, lobe)` (`neurons.py:46-51`): `â + b̂` for + poles and `â − b̂` for − poles, and the up row
    alone, `∓b̂`, for negative-lobe poles. It is **not renormalized**, because `layer_reads` renormalizes after
    `J_mid`.
  - It is transported **as a vector** by `J_mid[L]`, with sign + only.
  - The z-score is taken **separately within the + half and the − half** (two `layer_reads` calls, `:154-155`).
- **`read_S`, `read_S_z`** (`:158-161`): `cs = c @ K_mid[L]`, unit rows, sign + only, with the z-score taken
  **across all 2f rows together**.

GLM differences:

- `γ_mid` is `ffn_norm`; the write includes `γ_post_ffw` (section 1).
- There is no softcap.
- Embeddings are unscaled (`arch.embed_scale` is 1).
- The vocabulary is 151,343 and the kept set about 100-115k.

### 5.2 What they compute: heads (`scripts/08_reads.py:179-274`)

Per layer L, with `V` kept tokens:

- `E = emb[kept] − mean` and `Wu = unembed[kept] × γ_f`.
- Each token's footprint where the head reads: `X = E @ K_out[L−1]ᵀ`, or `E` at L0 (`:203`).
- **OV.**
  - `Bv = X @ (W_V diag γ_attn)ᵀ` per KV head, repeated over the group (`:206-211`).
  - For `ov_R`: `A = Wu @ (J_mid[L] @ Wo)`. For `ov_S`: `A = E @ (K_mid[L]ᵀ @ Wo)`. In both, `Wo = diag(γ_post_attn)
    W_O` (`:213`, `arch.ov`, `arch.py:82-94`).
  - `own_token_z(A, B)` (`heads.py:15-24`): each token's z in its own column of `M = A Bᵀ`, from the mean and
    covariance of A's rows. The 151k² map is never formed.
  - `copy_score` (`heads.py:27-31`): `Σλ/Σ|λ|` of the 128×128 matrix `BᵀA`.
- **QK.**
  - `Xu = X / ‖X‖` (`:220`).
  - `Kv = Ak (Xu Wkᵀ)`, repeated; `Kr = R̄ Kv`, with `R̄ = rope_mean(offsets)` (`heads.py:34-41`).
  - `Qv = Aq (Xu Wqᵀ)` (`:222-231`).
  - **`qk_S`**: `a = Kr · q̄`, where `q̄` is the mean query from stage 2, z-scored over the vocabulary (`:232-233`).
  - **`qk_self_S`** `= own_token_z(Kr, Qv)` (`:234`).
  - **`qk_self_R`**: the query is `Ru = Wu @ J_out[L−1]`, normalized (`:236-241`); empty at L0.
- **`lists`** (`:166-176`): top-64 by z; top-64 by z z-scored across the layer's 48 heads (`_z`); and, for `ov_R`,
  `ov_S`, `qk_S`, the bottom 64 (`_neg`, values kept signed). The scalar `qk_self_S` and `qk_self_R` are the medians
  of the diagonals.
- **`qk_ctx_rho`**: Spearman between `qk_S` z and in-context attention received (`recv / pairs`), over tokens seen as
  keys at least 10 times (`MIN_OCC`, `:99`; `:247-261`). **`qk_ov_rho`**: Spearman between `qk_S` z and `ov_R` z.

GLM differences:

- `Aq = Ak = I` (no q/k norms, section 1).
- `rope_mean` in the interleaved, half-rotary layout.
- `kv = 2`, so `B` repeats each KV head 24 times.
- **`R̄` needs `offset` statistics, `q̄`, `recv`, `pairs` and `occ` from stage 2.** So head reads cannot run before
  stage 2.

### 5.3 Outputs

- `neurons/reads/L{LL}.parquet` (schema in 2.4; builder columns in 2.5).
- `heads/reads.parquet`.
- `data/heads/<model>-token-z.pt`: their per-token z of the five head reads, `[L, H, V]` in fp16, used by the
  checks.
- `data/summary/reads_<model>.{log,json}`: per-band head summaries (`08_reads.py:244-306`).

We keep the last two in `neuronlens/summary/`, because the `reads_at_firings` check needs the token-z file.

### 5.4 Dependencies: two sub-stages

- **1a**, which needs only the lenses and weights: `w_norm`, `cos_gate_up`, `null_share`, `vocab_skew`,
  `vocab_kurt`, `write_R`, `write_S`, `write_orth_R`, `write_orth_S` (and their `_z`).
- **1b**, which needs stage 2:
  - `read_R`, `read_S` and `cos_write_*`, through the lobe signs;
  - every head read, through the QK statistics and `recv`.
  
  The parquet `reads` file is written once, after 1b.

### 5.5 On our stack

Python (`base-model-welfare/homeo/neuronlens/reads.py`), torch on CPU or one GPU once the fits are done:

- **Lenses.** Load the f16 means (`J_out`, `J_mid`, `K_out`, `K_mid`) from section 4.5. 151 MB per layer per lens in
  f32.
- **Weights.** Dequantize per layer from the GGUF (4.4).
- **Port, not run.** `layer_reads`, `s_tops`, `own_token_z`, `copy_score`, `lists` and the cosines are short and
  pure. Port them line for line (MIT, with their copyright notice in the file header) so the numbers are computed
  identically. Write our own GLM `rope_mean`. Do not import their package (the untrusted-code rule; section 15 asks
  whether reviewed copies are acceptable).
- **Cost, estimated.**
  - Neurons, per layer: three R reads at about 31 TFLOP each (unembed 110k × 6144 × 23040 × 2), four `s_tops` calls
    at about 62 TFLOP each (scores computed twice), and the logit lens, about 370 TFLOP in all. Over 61 layers that
    is **about 23 PFLOP**.
    - On one 3090 in fp16 that is about 7 min of matmul plus top-k over 110k for about 46k columns per read: **about
      30-60 min**.
    - On the CPU (about 2 TFLOP/s f32) it is **about 3-4 h** plus top-k, so **4-6 h**. Their H100 cost was 5-7 min
      for Qwen (`README.md:557`).
  - Heads: about 50-60 TFLOP per layer (3.5 PFLOP in all). Minutes on a GPU, under 1 h on the CPU.
- **Memory.** A layer's logits `[110k, 23040]` in fp16 are 5 GB. Chunk them on the GPU, as `layer_reads` already does
  for the softcap.

---

## 6. Stage 2: activation pass

### 6.1 What they compute (`scripts/06_activations.py`)

One bf16 forward with eager attention over every activation document (about 15.4M positions; `docs.parquet`). Hooks
are at `down_proj`'s input, `gate_proj`'s output, the input norm, the q/k norms, `o_proj`'s input and the attention
module (`hooks`, `:279-292`).

**Neurons** (`Collector.neuron`, `:178-213`):

- **Activation** = `down_proj` input = `silu(gate)·up`, signed. The + pole is `+act` and the − pole `−act`.
- Only positions ≥ 1 count (`NEURON_FROM = 1`, `:89`; the mask is at `:299`).
- **Exact counts**, per slice and pole, of `|act|` on the quarter-octave grid `EDGES = [0] + 2^(k/4)` for k = −40..40
  (82 edges, 83 bins; `:90-91`). The counting reads the bf16 bit pattern through a 65,536-entry table
  (`bf16_bins`, `:100-103`; `count`, `:167-176`).
- `sum` and `sumsq` per neuron, per slice.
- **Top firings.** Per pole, the **extreme within each document**: the max of `sign·act` over the document's valid
  positions, with its position. The 64 best documents are kept, with the **gate pre-activation** at that position
  (fp16; `:199-213`).

**Neuron table** (`_neuron_layer`, `:484-542`):

- `act_top` = the median of the top 24 (`TYPICAL`, `catalog.py:39`), clamped at ≥0 (`:505`). `act_max` = the top 1.
- `pos_share` = the share of positions where the sign holds (`E[p,0]/n`).
- **`rate`** = the share past `act_top/4`, interpolated linearly between grid points (`interp`, `:418-424`), plus
  `rate_<slice>` per slice.
- `q50`..`q999`: quantiles of `sign·act` from the grid survival function (`quantiles`, `:427-435`).
- `mean`, `std` of the raw activation, the same for both poles.
- **`neg_lobe`** = the activation-weighted share of top firings with gate < 0 (`:521-522`).
- `peak_tokens` and `next_tokens`: the 5 commonest tokens at, and after, the fired top firings (those with
  `val > 0`).
- `contexts`: the first 5 fired firings (`:523-530`).
- `top_doc`, `top_pos`, `top_val`, `top_gate` (`:533-534`).
- `cur_mode`, `next_mode`: modal shares (`neuron_modes`, `:446-455`).

**Mini-passes** (`:388-410`):

- Every kept token alone at position 0. This gives `first_max` (the top-1 value per pole over tokens) and
  `first_tokens` (the top 3 as `repr(dec) value:.3g`; `FIRST_K = 3`).
- `first_chat`: the activation on the chat-open token alone, which for a base model is the first token of `"User:"`
  (`arch.chat_open`, `arch.py:261-267`).
- 64 sequences of 64 random kept tokens said twice (`REP_SEQS`, `REP_LEN`, `:94`). Attention from the second copy to
  the token after the first occurrence gives `induction`; to the first occurrence itself, `duplicate` (`:232-238`).

**Heads** (`Collector.attention`, `:232-277`):

- Positions ≥ 16 (`HEAD_FROM = SKIP_FIRST`).
- The "activation" is the output norm `‖W_O^h z_h‖`, computed as `zᵀ G_h z` with `G_h = W_Oᵀ W_O` per head.
  Gemma-type models (and GLM) first scale z by the post-attention norm's scale at the position and fold `γ_post` into
  W_O (`:245-249`, `arch.head_write`).
- Counts, sum and sumsq of the norm.
- Top firing per document: the max norm position `t`. Each top firing records the most attended source past
  position 0 (`src`) and the output vector `o = W_O^h z_h` (fp16, d-dim) for `out_R_z`.
- `sink`, `self`, `prev`: mean attention to position 0, the diagonal and the subdiagonal.
- `recv`: per key token, attention received, renormalized without the sink and multiplied by the number of keys
  (`:272-276`); `offset` histograms; `pairs`, `occ` (`batch`, `:304-306`).
- QK statistics: the mean query after q_norm, and the norm-derivative sums (`qk_norm`, `:219-230`).

**Head table** (`head_tables`, `:545-602`):

- `out_top`, `out_max`, `rate`, `rate_*`, the quantiles (one-sided), `mean`, `std`, `sink`, `prev`, `self`,
  `induction`, `duplicate`, `top_*`, `src_pos`, `peak_tokens`, `src_tokens`, `contexts` (with the source marked).
- **`out_R_z`**: the stored top-firing outputs through `J_mid[l]` and the final norm. Each token's logit is z-scored
  across the layer's H·64 firings, then averaged over each head's 64 (`:582-599`). **This needs the R-lens `mid`.**
- `cur_mode`, `src_mode`.

**Corpus statistics they report:** Qwen 63,990 documents and 15,367,795 positions; Gemma 63,992 and 15,409,492
(dataset card).

**Outputs.**

- `neurons/acts/L{LL}.parquet` and `heads/acts.parquet` (2.4);
- `docs.parquet`;
- `data/acts/<model>.pt`, the full collected state: totals, top lists, extras, flat tokens and document starts
  (`06_activations.py:351-359`). Stages 8, 16 and 17 and the checks reuse it, and it is never released.

The site reads the acts columns listed in 2.5. In particular `contexts` is shown as the unit's examples,
`peak_tokens`/`next_tokens` as chips, and `rate_*` as the four slice bars.

### 6.2 On our stack: a new `jspace` capture tool

This doesn't fit libllama's `cb_eval` well:

- `homeo-capture` uses flash attention, so attention probabilities never exist.
- Copying `ffn_swiglu` out as f32 for 61 layers is 5.6 MB a token.
- Every reduction would have to happen on the host.

The hand-built graph in `tools/jspace` is ours to extend, and it is the graph the lenses were fitted on. So: add an
optional `jlens_taps` argument to `glm_block` (`jlens-graph.cpp:35-41`) that names and returns its internals per
layer:

- `ffn_inp` (= `h_mid`);
- `gate`, `up`, the `swiglu` output;
- the raw attention output before `post_attention_norm`, and the raw MLP output before `post_ffw_norm`;
- `kqv` (= z per head, `[128·48, T]`);
- the pre-rope `q`;
- `P` (`[n_kv, n_q, 48]`, explicit attention, `:179`).

New tool `jlens-acts` (in `tools/jspace`, built like `jlens-fit`). Per graph, it handles several documents packed
into T = 512 rows with a block-diagonal causal mask (the mask is an input, `jlens.h:94`) and positions restarting per
document. It adds these in-graph reductions per layer, marked as outputs:

- **Neurons.**
  - `act` cast to **BF16** and downloaded whole (`[23040, T]`, 2 B each: 2.8 MB per token for 61 layers). The CPU
    does the bf16-bin counting exactly as theirs (same table, same edges), plus sum and sumsq.
  - The bf16 cast is also what makes our counts use the same grid quantization as their bf16 model.
  - Per document and pole: the max and its position, plus the gate there. Compute this in-graph with a hard
    "softmax one-hot" (`soft_max_ext` with a large scale and a mask over padding and position 0, over each
    document's positions), multiplied with gate and act and summed. That avoids downloading the gate. `ggml_argmax`
    gives the position.
  - On a tie (rare), the one-hot averages; fall back to the CPU for documents where the one-hot weight is below
    0.999.
  - The simpler alternative is to download `gate` as bf16 too. That doubles the transfer to 5.6 MB per token, about
    8 GB/s across both GPUs, which PCIe 4.0 can carry. Then the CPU picks the gate at its own argmax. Choose this if
    the one-hot trick proves fiddly. Activations span about 6 orders of magnitude across neurons, so the softmax
    scale has to be set per layer.
- **Heads.**
  - `norm[h, t]² = z_hᵀ G_h z_h · r_pa(t)²`, with `G_h = W_Oᵀ diag(γ_pa²) W_O` precomputed per layer as
    `[128, 128, 48]` f32 (3 MB per layer, uploaded once from dequantized `attn_output`) and `r_pa` the post-attention
    norm's scale. The output is `[48, T]` per layer.
  - Per document and head, the argmax position and z at it, by the same one-hot trick (`[128, 48]`). The CPU later
    forms `o = γ_pa ⊙ W_O^h z_h · r_pa` only for entries that reach a top-64.
  - The attention row's argmax past position 0 at every query (`ggml_argmax` on `P` with column 0 masked), giving
    `src` for each top firing.
  - `sink`, `self`, `prev`: `P` times constant `[T, T]` masks, then `sum_rows`.
  - `recv[k] = Σ_q P̃[q, k] · w_q` through a mul_mat, with `P̃` renormalized without the sink as at their `:273-275`.
    The CPU index-adds it by key token id.
  - Mean query: the sum over valid positions of the pre-rope `q`.
  - `offset` histograms (needed only for `R̄`): download `P` in f16 for one document in 16 (about 4k documents) and
    accumulate on the CPU. **This departs from their full-corpus histogram.** It is a sample of a smooth
    per-head average, so it should be noted, but it is harmless.
- **Edge statistics, done here once.** `rms_M`, the median RMS of `h_mid` per layer, and the median post-ffw scale
  per layer, over 64 documents spread through the corpus (`docs[::len//64][:64]`, positions ≥ 1;
  `16_edges.py:59-85`).

Other choices:

- **Two processes, one per GPU,** each taking every second document batch. The CPU merges at the end: counts and
  sums add, and top-64 lists merge. This is data-parallel; both GPUs hold the full 16.7 GiB model.
  - GPU1 has about 4.3 GB of headroom, so it may need T = 256 there.
- **Host side.** A thread pool for the bf16 histograms: about 2 G values/s across both processes at 700 tok/s each.
  Counts are kept as `[slice][layer][sign·bin][neuron]` uint32. The top-64 merges run on the CPU.
  - Checkpoint the state to `neuronlens/state/acts-*.bin` every 10 minutes (about 10 GB: counts 7.5 GB, top lists
    2.2 GB, `recv` 3.5 GB in f64).
- **Tables.** Python writes `neurons/acts/L*.parquet` and `heads/acts.parquet` from the dumped state (a port of
  `_neuron_layer` and `head_tables`). `out_R_z` waits for the R-lens `mid`. Their per-pole string work takes about
  45 s a layer for 30k poles, so expect about 1 h with 16 workers.
- **Mini-passes** in the same tool: single tokens packed 512 per graph with a diagonal mask (about 220 graphs), and
  the repeated-token sequences (64 × 128 tokens).
- **Precision.** Their pass is bf16 activations in HF. Ours is f32 activations through Q4_K MMQ. Top firings and
  rates should agree in distribution; individual near-ties will differ.

**Cost, estimated.**

- Prefill with flash attention measures about 1,450 tok/s per GPU (wiki 11), and `homeo-capture` with 61 layers of
  `l_out` 490-500 tok/s.
- Our graph adds explicit attention at T = 512 (negligible), in-graph reductions and a 1.4 GB download per graph
  (pinned, about 0.12 s). Expect **600-900 tok/s per GPU**, so 15.4M tokens in **2.5-3.5 h on both GPUs**, plus
  minutes for the mini-passes.
- Scaling their published cost gives the same: 70 min on a 4090 for 8B (`README.md:555`), ×4 for parameters and
  ÷0.6 for the 3090, is about 8 h on one 3090, or about 4 h on two.

---

## 7. Stage 3: token drivers

### 7.1 What they compute (`scripts/07_drivers.py`)

- **Documents.** 8 of them: the first 4 full-length (≥128 tokens) DCLM documents, 2 code and 2 chat, each taken from
  the first `4k` rows of its slice and cut to the first 41 tokens (`SLICES`, `:46`; `documents`, `:51-57`).
- **Sweep.** Every kept token, in the seed-0 permutation (`:60-63`), replaces position 24 (`AT = 24`) in all 8
  documents, followed by each document's own next 16 tokens (`AFTER = 16`, `:48`).
- **Prefix caching.** The first 24 positions run once, and every batch continues from a copy of their KV cache
  (`:121-133`).
- **Neurons.** Per pole, the 64 tokens with the largest mean over the 8 documents of the activation **at the token**
  (`drivers`), and of the activation **summed over the token and the 16 after** (`drivers_sum`). Values are
  multiplied by the pole's sign, and the − pole ranks the most negative (`pole_drivers`, `:66-69`; `merge`,
  `:94-97`).
- **Heads.** The 64 tokens with the largest output norm at the token as the query, with the post-attention scale for
  Gemma-type models (`drivers`), and the 64 tokens whose position receives the most attention, averaged over the 16
  later queries (`keys`, `:107-116`).
- **Their cost.** 12 min (Qwen) and 24 min (Gemma) on one H100 (`README.md:556`).
- **Outputs.** `neurons/drivers/L{LL}.parquet` (`drivers_*`, `drivers_sum_*`) and `heads/drivers.parquet`
  (`drivers_*`, `keys_*`), written with `put` (`:138-147`). The site shows the top 12 `drivers` (ids decoded through
  `vocab.json`), and for heads `drivers` and `keys`. `drivers_sum` isn't read by the builder, but it is part of the
  release.

### 7.2 On our stack

The same `jlens-acts` tool, in drivers mode:

- **Prefixes.** Compute the 8 documents' 24-token prefixes once. That gives `k_kv`/`v_kv` per layer
  (`[128, 2, 192]`), using `jlens_build_chunk_forward`'s leaves (`jlens.h:248-265`).
- **Each graph.** B swept tokens × 8 documents × 17 positions, stacked as one chunk of 136·B rows (B = 8 gives 1,088
  rows).
  - Query positions are 24..40 per sequence.
  - The mask lets each query see its own document's 24 prefix keys plus its own sequence's earlier chunk keys. It is
    an input `[n_kv, n_tokens]`, so the existing builder only needs the multi-sequence mask and the prefix leaves
    tiled.
- **In-graph reductions.** For neurons, the mean over documents at the token and of the sum over 17 positions, with
  both signs folded on the CPU: an output of `[23040, 2B]` per layer. For heads, the norm at the token
  (`[48, B]`) and the attention received by position 24 from the 16 later queries (`[48, B]`).
- **Host side.** It keeps running top-64 lists for (61 × 2 × 23040 poles) × 2 keys plus heads. About 5.6M threshold
  comparisons per swept token, which is trivial.
- **Tables.** `neurons/drivers/L*.parquet` and `heads/drivers.parquet` (Python, `put`).

**Cost, estimated.** About 110k tokens × 136 rows ≈ 15M rows, with attention over at most 41 keys. About the same
matmul work as stage 2, with smaller downloads: **2.5-3.5 h on both GPUs.** Scaling their cost (12 min on an H100 for
8B, ×4 for parameters, ×6-8 for an H100 against a 3090) gives about 5-6 h on one 3090, or about 3 h on two.

**Exposure log.** This stage forces about 110k tokens, many of them rare or extreme-surprisal, into 8 contexts, with
16-token continuations, all teacher-forced. Under amendment A1, teacher-forced perturbations count at reduced weight.
Log one row (`manipulation = token substitution sweep`, about 15M positions, 8 contexts, sample size from their
design). There is no free generation. The same goes for the optional steering check (section 12).

---

## 8. Stage 4: weight edges

### 8.1 What they compute (`scripts/16_edges.py`)

- **Write side.** For each pole A of layer L: `w_A`, the unit write, signed by pole (`poles`, `:88-97`), and
  `size_A = act_top_A · ‖write_A‖`.
- **Read side.** For each pole B of a later layer M: `c_B = read_rows(â, b̂, lobe)`, normalized.
- **`cos = c_B · w_A`**, over the 2f × 2f pole pairs (the − pole is `−c`, `:126-127`).
- **`push = cos · size_A · gain / rms_M`** (`:131`):
  - `rms_M` is the median RMS of the residual entering M's MLP norm over 64 documents (positions ≥ 1);
  - `gain` is the median post-MLP norm scale at A's layer times the layer scalars between them. For GLM that is the
    median `r_pf` at L, with no scalars.
- **Floor.** An edge counts only if `|cos| ≥ 5/√d` (0.0638 for d = 6144; `SIGMAS = 5`, `:55`).
- **Lists.** Per pole, the top 64 in-edges (from all earlier layers) and out-edges (to all later layers) by `|push|`
  (`compute`, `:107-142`), stored as `{in,out}_{layer,neuron,pole,push,cos}`. Shorter lists are padded with −1 and
  NaN (`columns`, `:145-154`).
- **Summary.** Per band, to `data/summary/edges_<model>.json`.
- **Outputs.** `neurons/edges/L{LL}.parquet`. The site builds the "Weights" graph from the first 16 `in_*` and
  `out_*` entries: pole id `layer·2·23040 + neuron` (+23040 for a − pole), with value `push` as f16.

### 8.2 On our stack

Port to Python and torch (`neuronlens/edges.py`). This needs stage 2's `act_top`, lobe signs, `rms_M` and `r_pf`
medians.

- **FLOPs.** For each of the 1,830 layer pairs, `[46080 × 6144] @ [6144 × 23040]` is about 13 TFLOP, so **24 PFLOP
  in all**.
- **Top-k.** Over 46k × 46k per pair (2.1·10⁹ entries, twice, for in and out). The `[2f, 2f]` cos, push and score
  matrices are 8.5 GB each in f32, so chunk over B rows. They are built whole on an H100 at `:126-132`.
- **Memory.** All 61 layers' units in fp16 would be 52 GB, so stream per layer from pinned host memory: M outer, L
  inner, about 550 GB of transfer in all.
- **Cost, estimated.** **20-40 min on one GPU, or 4-5 h on the CPU** (matmul plus top-k). Their cost was "minutes".
  The edge stage has no forward pass, so the CPU is a real option while the GPUs run something else.

---

## 9. Stage 5: firings and sources

### 9.1 What they compute: `firings` (`scripts/17_firings.py:101-189`, `neuron_lens/firings.py`)

One fp32 forward with TF32 over every document holding a top firing, which is nearly all of them. At each firing
(`top_doc`, `top_pos` with `top_val > 0`; `firing_plan`, `firings.py:28-34`), per layer and pole:

- **`before`**: `x / rms(x)`, where x is the residual entering the MLP norm, `h_mid` (`firings.py:70-77`).
- **`mlp`**: the MLP output as it reaches the residual (for GLM, the `post_ffw_norm` output), times the same
  `1/rms(x)` (`:90-95`).
- **`pred`**: `h_final / rms(h_final)`, from the final norm's input (`:97-101`).
- **`parallel`, `orthogonal`** (`self_map`, `:79-88`):
  - `g` and `u` at the firing, with `k = 1/rms(x)`;
  - `s = φ(g)/g`;
  - `cg = ½ s u k`, `cu = ½ s g k`;
  - `parallel = cg (r_g·w) + cu (r_u·w)`, with the write `w = γ_pf ⊙ W_down[:, n]`;
  - `orthogonal = sqrt(‖c‖²‖w‖² − parallel²)`;
  - for Gemma-type models, both are multiplied by the post-MLP norm scale at the firing (`:95`).
  
  These are means over firings.
- **Tables** (`tables`, `17_firings.py:157-189`): the mean of each site over the pole's firings, then read as in
  stage 1.
  - `before_R`, `before_S` through `J_mid` and `K_mid`;
  - `mlp_R`, `mlp_S` through `J_out` and `K_out` (the logit lens at the last layer);
  - `pred` through the unembedding without renormalizing (`renorm=False`, `:185`).
  - `_z` across the layer's poles that fired.
  - `n_firings` (−1, NaN and empty for poles without any).

### 9.2 What they compute: `sources` (`neuron_lens/sources.py`)

At each pole's **first 5** top firings (`N_CONTEXTS`; `Sources.__init__`, `:181-199`):

- **The residual as a sum.** The residual entering layer M's MLP norm splits exactly into:
  - the embedding;
  - every head's write at layers ≤ M, each `W_O^h z_h` times the post-attention scale at that position;
  - every neuron's write at layers < M, each `w_n a_n` times the post-MLP scale.
  
  (`Stream`, `:43-98`; `split`, `:100-125`.)
- **The split.** With the norm's scale and `φ(g)/g` held, each source X contributes `½ s (g u_X + u g_X)` to the
  activation `a = φ(g) u`. The shares sum to 1 (`err`, `17_firings.py:197`, is the largest departure).
- **`driven_*`.** The top 64 upstream poles by `|mean share|`. Each pole is named by the sign of its activation at
  the firing. Per firing, `RANK = 256` candidates are kept (`:37`).
- **Heads and kinds.** `driven_head_*`, the top 64 heads; `emb_share`, `heads_share`, `neurons_share`.
- **`with_*`.** Upstream poles active at `|act| ≥ act_top/4` (`FIRE`, `:39`) at the firing, ranked by lift
  `co/rate`. They must fire at 2 of the pole's firings (or its 1). `RANK_WITH = 1024` candidates per firing
  (`fires_with`, `:142-153`).
- **Head sources** (`HeadSources`, `:283-460`). At each head's first 5 top firings, the same split for three
  "reads" of the residual entering layer M:
  - **value**: o along o, over every attended position, with P, the norms and o held;
  - **query**: the most attended key's margin over the mean key, split over the query position's sources;
  - **key**: the same margin over the key positions' sources.
  
  Each sums to 1.

Their cost was about 2 h for Gemma 4 on an H100 (`README.md:560`).

**Outputs.**

- `neurons/firings/L{LL}.parquet` (all layers);
- `neurons/sources/L{LL}.parquet` (**L1 onward**: `Sources` is built for `l > 0`, `17_firings.py:108`; the release
  has 35 files for Qwen);
- `heads/sources.parquet` (all heads);
- `data/summary/{sources,head_sources}_<model>.json`: the per-layer kind shares and the largest split error.

On the site, `firings` drives the "Stream" tab and "says next"; `sources` drives the graph's driven-by, drives and
fires-with links, and each unit's mix (neurons, heads, embedding).

### 9.3 On our stack: `jlens-firings` (C++, `tools/jspace`), with Python tables

Per document (T = 256, one document per graph), one forward with these stage-2 taps kept for every layer: `h_mid`,
the post-ffw output, `a` (act), `z`, `r_pa` and `r_pf`, plus the embedding and the block-60 output.

- That is about 41.5k values per layer per position, about 5 MB per position for 61 layers in f16 (10 MB in f32), so
  about 1.3 GB per document in f16. It fits GPU0's headroom (about 5.8 GB) and GPU1's (about 4.3 GB).
- `g` and `u` are needed only for the firing neuron itself, so they are recomputed from `h_mid` and that neuron's
  rows (`g = r_g·x·inv`), not tapped for all 23,040 neurons. Tapping them would add 2 × 23,040 values per layer per
  position.

Then:

- **`firings` sums.**
  - Download the needed `(layer, position)` rows of `h_mid/rms`, `mlp/rms` and `h_final/rms`, in f16 or f32.
  - The CPU adds them into `sum[site][layer][2f, d]`: **3 × 61 × 46080 × 6144 × 4 B = 207 GB of f32 in RAM.** This
    box has about 940 GB available. Optionally checkpoint to `/dev/shm`, which is another 207 GB of RAM, or run the
    pass in layer groups.
  - Firings: 2.8M poles × up to 64 = **about 180M** adds of 3 × 6144 floats. Host memory traffic is about 26 TB,
    which is minutes at 100+ GB/s with 32 threads.
  - `parallel` and `orthogonal` are computed on the GPU or CPU from `g`, `u`, `k` and the per-neuron inner products
    (`firings.weights`, `firings.py:37-45`), which are precomputed once from the dequantized weights.
- **`sources`, the expensive part.** Firings ≈ 2.8M poles × 5 ≈ 14M, about 220 per document.
  - Each firing at layer M needs `r_g·w_j` and `r_u·w_j` for all M·23040 upstream neurons, plus the head and
    embedding terms. That is `2 × 6144 × (M·23040)` multiply-adds, **about 240 PFLOP in all**.
  - Compute it per document, batched over the document's firings, as `W_down(l)ᵀ [r_g, r_u …]` for each source layer
    l. That product is exactly the backward of `ffn_down`, and our fork's CUDA `out_prod` accepts **quantized**
    `src0` by dequantizing in chunks (`ggml/src/ggml-cuda/out-prod.cu`, comment at about line 50). So it runs on the
    resident Q4/Q5 weights with no extra VRAM.
  - The result is multiplied elementwise by `a_l(t)·r_pf,l(t)·inv(t)` and turned into shares.
  - The `[n_firings, M·f]` share rows go to the host in f16: about 300 MB per document, or about 20 TB of PCIe
    traffic in all, about 15-30 min per GPU. The CPU does the top-256 per firing and merges. Alternatively, a GPU
    threshold sparsifies them first.
  - Head terms: `r_g·(γ_pa ⊙ W_O)` per layer through the same quantized `out_prod`, then a per-head sum of `⊙ z`.
- **`with_*`** on the GPU: `|a| ≥ act_top/4`, lift `= fires/rate`, top-1024 per firing, sparse pairs to the host.
- **Head sources.** About 14.6k firings, done in the same pass while each document is resident.
  - The Q, K and V covectors follow `HeadSources.reads` (`sources.py:301-339`), with GLM's interleaved partial RoPE
    (the transpose of the rotation at the query or key positions), no q/k norms, no `v_norm`, and γ_attn.
  - Split as above. Cost: negligible.

**Cost, estimated.**

- The forward over all documents is about 15.4M tokens: 2-3 h on both GPUs.
- The source math is 240 PFLOP on TF32 cuBLAS at about 25 TFLOP/s effective per 3090: 1.3-2.7 h on both GPUs.
- Downloads and host work overlap with these.
- **5-6 h if efficient, 10-12 h if not.** Their Python implementation took 2 h on an H100 for Gemma 4, a problem
  about 4-6× smaller (7.4M source firings and about 42 PFLOP, against our 14M and 240).

**Exactness check, built in.** `emb + heads + neurons = 1` per firing, to float tolerance. Log the largest error per
layer, as they do (`source_tables`, `17_firings.py:192-205`).

---

## 10. Stage 7: the export

### 10.1 Writer

`base-model-welfare/homeo/neuronlens/export.py` reads our intermediate dumps (stage 2 state, drivers state, firings
sums, source lists, reads) and writes the folder with pyarrow, using the ported `put`, `fixed`, `joined`, `vocab`,
`context`, `neuron_keys` and `head_keys` (`catalog.py:145-202`). It decodes with the HF tokenizer (`tokenizer.json`),
as their tables do. Python string formatting (`repr`, `:.3g`, `×`, ` | `, ` ‖ `, `⟦⟧`, `⟪⟫`, `⏎`) is copied exactly.

### 10.2 Validator (before anything is sent)

`neuronlens/validate.py` checks:

- **Schema.** Compare the arrow schema of every file with the release footers we fetched (`neuron-lens-src-hf/`):
  names, order, types, list sizes. Row counts must be 46,080 per neuron table and 2,928 per head table.
- **Keys.** Neuron rows in + then − blocks; head rows layer-major; `kv_head = head // 24`.
- **Lists.** All are 64 long. Ids are `< 151,343` and `∈ kept`, or −1 with NaN. Weight-read lists have no −1.
  Edges, sources and `with` lists have at least 16 valid slots where the unit has any (the builder slices 16).
- **Strings.** `peak_tokens` round-trips through `ast.literal_eval` per item; `contexts` holds at most 5 `‖`-joined
  items, each with exactly one `⟦…⟧`.
- **Ranges.** Probabilities in [0, 1], descending; the `_z` and `_val` columns descending; `act_top ≥ 0`;
  `rate ∈ [0,1]`; shares summing to 1 within 1e-3 where `n_contexts > 0`.
- **Builder compatibility.** Their builder is the definitive test. It is untrusted code from the site repo (AGPL),
  so we don't run it unless the user agrees (section 15). If allowed: read the whole file first, then run it with
  `python -I` in a scratch directory on `NEURON_LAYERS=0,30,60`, with a copy of `PROFILES` extended by our entry.

### 10.3 What goes to the authors

- **The folder.** About 37 GB, or a 2-3 layer sample first for their review.
- **`tokenizer.json`.**
- **A dataset-card section for GLM**, in their card's structure (`scripts/12_release.py:529-` builds theirs). It
  covers the model and quant, our corpus rows (their provenance; our chat file), the lens recipe and its deviations
  (M1-M7), the split-half per layer, the kept-token count, positions and documents, and the licences.
- **A proposed builder profile**:

```python
"glm-4-32b-base-32k": {
    "name": "GLM-4-32B-Base", "layers": 61, "mlp": 23040, "heads": 48,
    "bands": [(?, "early"), (?, "middle"), (60, "late")],   # from bands.py on our checks (10.4)
    "broken": [],                       # unless reads_at_firings shows read_R failing (3.3 says it shouldn't)
    "late": ?,                          # first layer whose write shape (prediction/suppression, their §5) is shown (Qwen 21/36, Gemma 33/48)
    "self": [(?, "S"), (60, "R")],      # where qk_self_R starts tracking seeking (head_seek check, optional)
    "global": [], "media": [], "pinned": [],
}
```

- **A proposed `src/lib/models.ts` entry**: `id`, `name`, `layers`, `mlp`, `heads`; three bands with prose; valid
  example ids; `start` layers; `headCard`. Also the two `Record<ModelId, …>` additions that the site agent found
  (`site:src/pages/about/Depth.svelte:15`, `site:scripts/site/meta.ts:18-21`).
- **Facts to flag to them:**
  - The labeller name is hardcoded as "Claude Haiku 5.5" (`site:src/explorer/unit/Faces.svelte:65`,
    `src/explorer/graph/Navigator.svelte:374`, also `src/pages/about/Labels.svelte:47` and `src/pages/Credits.svelte:34`). Our
    labels will come from another model, so they need a per-model labeller field.
  - GQA shows as "Shared by 24 heads".
  - There are no global/sliding layers.
  - The heads atlas will be 48 bars tall.
  - Hosting is about 6-8 GB on R2.
- **Optionally, the lenses** in their `stdlogits/rs-lenses` layout (`scripts/12_release.py:130-176`):
  - `r-lens/lens.pt` (`J` dict with `J[60] = I`, `n_prompts`, `source_layers`, `d_model`, `provenance`);
  - `r-lens/mid.pt`; `s-lens/mid.pt`; `s-lens/out.pt` (the `K` dict, `layers`, `n_prompts`, `d_model`).
  
  That is 4 × 61 × 6144² × 4 B = 37 GB in fp32, or half in fp16. They are not needed by the site.

### 10.4 The checks that set the site's depth bands

`site:scripts/neurons/bands.py:29-41` needs two summary files:

- **`reads_at_firings_<model>.json`.** Per layer, `read_S_net` (does the S-lens read of a pole's input name its
  firing token, net of chance) and `silent`. Port `scripts/checks/reads_at_firings.py`. CPU only; it uses stages 1-3.
- **`causal_lens_<model>.json`.** Per layer, `targets["steer 1x"][R]["r_med"]`: the median Pearson r between the
  R-lens read of a write and the measured change in log-probs when that write is added at 1× `act_top`. Port
  `checks/causal_lens.py measure` + `score`.
  - The GPU part: 24 random neurons a layer × 2 poles × 2 doses (1×, 4×) on 16 DCLM contexts of 64 tokens, each
    steered row against an unsteered row in the same batch. Their ablation part is optional.
  - Steering runs through our existing `/steer`-style addition after `post_ffw_norm` (the write as it reaches the
    residual), or a jspace graph with a perturbation slot (`jlens.h:96-98`).
  - About 3M teacher-forced positions, roughly **1-1.5 h on one GPU**.
  - **It is a steering run, so it is logged** (A1), with the dose stated as a multiple of `act_top`.
  - Its output, `causal/causal.pt`, is a release file of theirs (dataset card "Plain files") and could go with the
    export.

Without these two files we can still propose bands by relative depth: Qwen's early band ends at 9% of depth and its
middle at 23%; Gemma's at 21% and 28%. But they asked for measured edges.

---

## 11. Stage 6 (later): labels with the user's local model

**What their labeller sees** (`scripts/10_labels.py:1-60, 100-300`):

- **Neuron cards.** One per neuron, both poles (`cards_layer`, `:220-290`).
  - A per-model, per-depth **reading plan** (`PLANS`, `:110-170`): which of the 8 reads to show at this depth,
    primary first, each with a one-line note on how far to trust it. The plan comes from the `reads_at_firings`
    census, so ours needs that check first.
  - Per pole and read: the tokens in rank tiers (1-8 ‖ 9-24 ‖ 25-64), variants merged by stem (`×n`), the layer's hub
    tokens (in ≥3% of its raw top-64s) dropped from raw reads, and a strength percentile.
  - The tokens shared between reads and between sides.
  - From the profile's `late` layer, a peaked-write note (kurtosis percentile ≥ 90, skew sign).
  - A faint-shadow line for negative-lobe poles under ¼ of the partner's `act_top`.
  - The activation line: `act_top`, `act_max`, `rate` and the four slice rates.
  - The first 5 contexts.
- **Head cards** (`head_cards`, `:302-370`): pattern scores, output scale, OV reads (with `ov_S` through the early
  band), QK reads (`qk_S`, `qk_self_S`, `qk_self_R` from L1), drivers as query and as key, and the first 5 contexts
  with `⟦⟧` and `⟪⟫`.
- **Prompts.** `scripts/prompts/<model>/{neurons,heads}.md`: the system prompt with worked examples. Ours would be a
  GLM version, with our own examples once we have reads.
- **Leak-free rule.** Nothing on a card may summarize top firings past the first 5. Those firings, up to rank 24, are
  held out for the blind checks (`HELD_OUT`, `catalog.py:38`; `AGENTS.md:90-95`). The `firings` table is excluded
  from cards for this reason (`17_firings.py:27-28`).

**What it must output**, per pole: `fires` (12 words or fewer), `fires_conf` (0-1), `writes`, `writes_conf`, `note`.
Per head: `fires`, `fires_conf`, `attends`, `attends_conf`, `writes`, `writes_conf`, `note`. The parquet schemas are
in 2.4. Parse failures fall back to a lenient regex (`lenient`, `:177-180`).

**Plan.**

- `neuronlens/cards.py`: a port of `cards_layer` and `head_cards`, with GLM `PLANS` filled from our
  `reads_at_firings` census.
- `neuronlens/label_local.py`: batched requests to the user's local server (never port 8055 unless the user says so).
- The shards are written into `neurons/labels/` and `heads/labels/`, which the export picks up. The export needs
  nothing else from labels: those tables are optional in the builder, and its `labelled` flag turns on when
  `heads/labels.parquet` appears (`site:build-neuron-catalog.py:135`).

**Cost.** A neuron card is about 0.8-1.2k tokens, so about 1.4M neurons is roughly 1.4B input tokens plus about 170M
output tokens. On our 3090s with a 32B-class model:

- prefill at about 1,450 tok/s per GPU takes about 5-6 days on both;
- batched decode at about 160 tok/s per GPU takes about 6 days.

So **labelling every neuron locally is 1-2 weeks of both GPUs.** Heads (2,928) take minutes. Options:

- label heads, plus the builder's 40 curated neurons per layer, plus a random sample;
- use a smaller local model for the bulk;
- shrink the cards (their cards cap read tokens at 64 per read).

---

## 12. Validation and brute-force checks to replicate

### 12.1 What they test

- **Estimators against brute-force autograd Jacobians** (`tests/test_transport.py`).
  - The model is a "realistic" tiny Qwen3: 4 q heads, 2 KV heads, random norm weights in [0.3, 2]
    (`realistic_model`, `:24-33`).
  - Under RelP patched by `rules.relp_rules`, each of `r.mean("out")`, `r.mean("mid")`, `s.mean("mid")` and
    `s.mean("out")` matches `autograd.functional.jacobian` at 1e-4. The test runs with 7 and 8 valid positions, to
    exercise key padding (`:75-107`).
- `tests/test_gemma4.py` and `tests/test_qwen35.py` do the same for Gemma 4 and Qwen3.5.
- `checks/gemma4_smoke.py`: the layer maps against autograd on the real model (relative error 1e-6).
- `checks/media_fit_check.py`: a fitted S-lens against reads computed without fitting
  (`input_reads_doc`, `neuron_lens/transport.py:226-253`).
- Split-half reliability and read-level half agreement (§1).
- The source split's sum-to-1 error.

### 12.2 What we replicate

1. **Transpose consistency** (exists): `jlens-fit --tangent-check` gives `u·D(v) = v·VJP(u)` at chosen blocks, 4-7e-4
   after the fix (wiki 03). Rerun it at blocks 0, 20, 40 and 60, **for the new `mid` outputs too**, by having
   `--tangent-check` compare `dl_mid` with the grad at `ffn_inp`.
2. **Exact reads against the fitted lens, on the same windows** (new, cheap, catches orientation and normalization
   errors). For a few covectors c at a block, the R-rule VJP seeded with c at every valid position of that block (out
   or mid), pulled down to the embeddings and summed over sources, then averaged over the fit's windows, must equal
   `c·K` from the merged file. With basis probing the agreement is exact up to float error; with random probes,
   within the probe noise. Likewise for the R-lens: seed a fixed covector u at the target and compare `uᵀ J_L` with
   the averaged exact VJP. This is our version of their `media_fit_check`.
3. **Brute-force Jacobian on a tiny GLM graph** (optional, stronger). jlens-graph builds any GLM-4 shape from a
   `jlens_weights`, so synthesize a 2-block, d = 64 GLM with random weights and sandwich norms (an in-memory
   `jlens_weights`). Compare the basis-probed `mid`/`out` S and R estimates against finite-difference-free exact
   Jacobians: the R backward over all d basis cotangents at every position, and the tangent over all basis seeds,
   assembled into the full `[T·d, T·d]` maps and averaged as in their definitions. This needs an f32 path: the `tmm`
   f16 casts must be off, or the tolerance loose. About 1 day of work.
4. **Split-half and read-level agreement** per layer (3.5), reported in the card.
5. **Source split sum-to-1** per layer (9.3), and **firings sanity**: `before` at L0 should read the firing token
   under `before_S`.
6. **Cross-check with existing instruments.** The R-lens `write_R` for a few neurons, against `/jlens`-style
   readouts of the same vector through `server-jlens.cpp`'s path (`ggml_mul_mat(out_w, rms_norm(J a)·γ)`,
   `server-jlens.cpp:800-810, 960-970`), using the old target-59 lens. This checks our Python readout against the
   C++ one.
7. **Their population checks**: `reads_at_firings` (needed for the bands anyway) and the steering correlation
   (10.4). These say whether GLM's reads behave like Qwen's before anything is sent.

---

## 13. Run order, shared passes and budgets

### 13.1 Dependencies

```text
corpus + tokenize (0) ──► token counts / kept (0) ──┬──► stage 3 drivers (GPU)
                                                    ├──► stage 2 acts (GPU) ──┬──► stage 1b reads (needs lenses)
lens refits (GPU, 0) ───► stage 1a reads ───────────┘                        ├──► stage 4 edges
                                                                             ├──► stage 5 firings+sources (GPU)
                                                                             └──► heads out_R_z (needs R mid)
stages 1-3 ──► reads_at_firings check ──► bands, label plan
stage 2 ──► causal steering check (GPU, optional) ──► bands
everything ──► export (7) ──► validator ──► (labels later, 6)
```

### 13.2 Which steps share a model pass

- **Stage 2's main pass** collects everything per position: neuron counts, top lists, head norms, attention
  statistics, mean queries, `recv`, sampled `P` for offsets, and the edges' `rms_M` and `r_pf` medians. It replaces
  their separate RMS pass (`16_edges.residual_stats`). The single-token and repeated-token mini-passes run in the
  same process.
- **Stage 5's pass** covers both `firings` (all 64 top firings) and `sources` (first 5, neurons and heads). It
  cannot merge with stage 2, which has to finish first so the top firings are known.
- **Stage 3** is its own synthetic pass. It is independent of stage 2, so the two can run at the same time, one GPU
  each, if neither is sharded.
- **The lens refits** are separate: backward and tangent graphs.

### 13.3 Budgets

| step | GPU (both 3090s, wall) | CPU | RAM | disk (llm-tests, 130 GB free now) |
|---|---|---|---|---|
| lens refits, exact (S 32 + R 24 windows) | about 21 h (12-35 h by window count) | merge, split-half | under 40 GB | shards 2 × 9.2 GB per target at a time; keep per-target f16 means, 4 × 4.6 = 18.4 GB |
| corpus + counts | — | about 1 h | small | about 2 GB |
| stage 2 | 2.5-3.5 h | histograms (8-16 cores), about 1 h of tables | about 15 GB | state about 10 GB; acts parquet about 2.2 GB |
| stage 3 | 2.5-3.5 h | small | small | drivers parquet about 2.5 GB |
| stage 1 (a+b) | 0.5-1 h (or 4-6 h CPU) | | about 30 GB | reads parquet about 15 GB |
| stage 4 | 0.3-0.5 h (or 4-5 h CPU) | | about 60 GB pinned staging | edges parquet about 2.6 GB |
| stage 5 | 5-12 h | heavy (top-k, adds) | **about 210-420 GB** | firings about 11 GB, sources about 3.4 GB parquet |
| steering check (optional) | 1-1.5 h (1 GPU) | | | causal.pt about 5-10 GB |
| export + validation | — | about 1 h | | the folder is the files above (about 37 GB) |

**Disk is the binding constraint.**

- Tonight's two merged fits are 18.4 GB; delete them, or move them to `/data2` (21 GB free) after the cross-check.
- The refit peak is about 37 GB of shards plus 18 GB of `.tmp`.
- The catalog is about 37 GB and the states about 15 GB.
- Run lenses → stage 2 → 3 → 1 → 4 → 5 → export, deleting intermediate states once their tables exist. Never use
  `data/` (`/mnt/models`, 32 GB free).

### 13.4 Recommended order of running, once the code exists

1. Lens refits overnight (both GPUs). Write the corpus and counts on the CPU in parallel.
2. Stage 2 (both GPUs, about 3 h); then stage 3 (both GPUs, about 3 h). Or run them at the same time, one per GPU,
   over about 6 h.
3. Stage 1 and stage 4 on one GPU (about 1.5 h), or on the CPU while stage 3 runs.
4. Stage 5 (both GPUs, 5-12 h; overnight).
5. Checks: reads_at_firings (CPU) and the steering run (1 GPU, about 1.5 h).
6. Export, then the validator, then a 3-layer sample to the authors, then the full folder.

---

## 14. Licences

- **neuron-lens code and docs: MIT**, "Copyright (c) 2026 a9lim and treetowntree" (`LICENSE`).
  - Porting functions into `base-model-welfare` (MIT too) is allowed with that notice kept in each ported file.
  - Their `CITATION.cff` asks for citation of the catalog, lenses or code.
- **Their Hub lenses and catalog: CC BY 4.0** (dataset card front matter; `README.md:625-627`). We redistribute none
  of it. The footers and schemas we read are facts about the format.
- **neuron-lens.com: AGPL-3.0** (`site:LICENSE`). We don't copy or modify it. Running the builder locally for
  validation is private use, which AGPL doesn't restrict, but it is untrusted code; see section 15.
- **The model.** The GGUF says MIT (`general.license`), and THUDM's GLM-4-0414 series is MIT. The arcee-ai 32K
  derivative's card should be checked before release.
- **Corpora**, quoted in `contexts`:
  - DCLM: CC BY 4.0;
  - FineWeb-2: ODC-By 1.0;
  - codeparrot-clean: code under its repositories' licences;
  - UltraChat-200k: MIT.
  
  Their card states this the same way, and ours should too.
- **Our export.** Recommend **CC BY 4.0**, to match theirs so they can host it under one licence. It should credit
  the method to neuron-lens (cite it), name the model and quant, and carry the corpus terms above. Code we write
  stays in `base-model-welfare` under MIT.

---

## 15. Open questions and decisions for the user

1. **Lens probing.** Exact basis probing (`--basis`, recommended: about 3× less noise per GPU-hour, about 21 h for
   S 32 + R 24 windows), or random probes (no estimator change, split-half about 0.6)? And how many windows?
2. **Lens corpus.** Their DCLM rows (recommended, for cross-model comparability), or our `mixed_ids` rollouts ("our
   existing dataset")? Either way `mid` and a target-60 R-lens mean a refit, so the choice costs nothing extra.
3. **Activation corpus.** Their exact four slices (recommended; the site's slice names are fixed as Web, Chinese,
   Code, Chat, `site:src/explorer/unit/evidence.ts:85`), or substitute our local FineWeb for the DCLM slice?
4. **Prefix tokens.** Bare text, as in our stack (recommended), or the HF tokenizer's `[gMASK]<sop>` if it adds it?
5. **Slug.** `glm-4-32b-base-32k` (their naming rule) or something shorter? And should the card say "i1-Q4_K_S"
   prominently? It changes what the numbers mean.
6. **Code reuse.** May we copy reviewed MIT functions from neuron-lens into our repo, with their notice? The
   alternative is a clean reimplementation, which carries a higher risk of off-by-one differences in formats.
7. **The site builder.** May we read `build-neuron-catalog.py` fully and run it locally (`python -I`, scratch
   directory, our data) as the final compatibility test? Or should we validate against schemas only?
8. **Steering check.** Run their causal steering check (about 1 h, logged under A1) so the bands are measured? Ship
   `causal/causal.pt`?
9. **Labels.** Which local model, and all 1.4M neurons (1-2 weeks of both GPUs) or heads plus a subset? The site's
   hardcoded "Claude Haiku 5.5" attribution needs a change on their side.
10. **Exposure logging** for stage 3 (about 15M teacher-forced positions with substituted tokens) and the steering
    check. Confirm the row format.
11. **Tonight's shards.** Keep them, with the watcher in section 0, for a split-half on the rollout lenses? Delete
    or move tonight's merged lenses once the DCLM lenses are cross-checked (disk)?
12. **Lenses to the authors** in their `rs-lenses` format too (37 GB fp32 or 18 GB fp16)? Not needed by the site.
13. **Does the user want the J-lens/K-lens variants** fitted for a "logit vs R vs J" comparison, like their §3? Not
    needed for the catalog.

---

## 16. Recommended order of implementation, with rough effort

The estimates are for an agent working through it, including tests; they are not wall-clock commitments.

| # | piece | where | effort |
|---|---|---|---|
| 1 | `jlens-fit --mid` (S `dl_mid`, R grad at `ffn_inp`), `--basis`, the `site` trailer field, `jlns_merge.py` support, pinned downloads; tangent-check on `mid` | `tools/jspace`, `homeo/jlns_merge.py` | 1-1.5 days |
| 2 | Lens readers: `.jlns` → f16 means with orientation (M7); split-half and read-agreement scripts; exact-read check (12.2(2)) | `homeo/neuronlens/lenses.py` | 1 day |
| 3 | Corpus builder from provenance, tokenizer checks, tokenization, `docs.parquet`, `token_counts.pt`, kept set | `homeo/neuronlens/corpus.py` | 0.5-1 day |
| 4 | Stage 1a/1b reads (ports of `layer_reads`, `s_tops`, the heads functions; GLM `rope_mean`; GGUF dequant) | `homeo/neuronlens/reads.py` | 1.5-2 days |
| 5 | `glm_block` taps + `jlens-acts` stage-2 mode (block-diagonal packing, in-graph reductions, bf16 download, CPU histograms, top lists, checkpoints, mini-passes) | `tools/jspace` | 3-4 days |
| 6 | Stage-2 tables (ports of `_neuron_layer`, `head_tables`, contexts, modes) | `homeo/neuronlens/acts.py` | 1 day |
| 7 | `jlens-acts` drivers mode (prefix leaves, multi-sequence mask) + tables | `tools/jspace`, `homeo/neuronlens/drivers.py` | 1.5-2 days |
| 8 | Stage 4 edges | `homeo/neuronlens/edges.py` | 0.5-1 day |
| 9 | `jlens-firings`: full taps, firings sums, the quantized-`out_prod` source split, `with`, head sources; host merger | `tools/jspace` + `homeo/neuronlens/sources.py` | 4-6 days |
| 10 | Export writer + validator + card + profile/`models.ts` proposal | `homeo/neuronlens/export.py`, `validate.py` | 1.5-2 days |
| 11 | Checks: `reads_at_firings` port; causal steering (optional) | `homeo/neuronlens/checks/` | 1-2 days |
| 12 | (Later) cards + local labeller + label shards | `homeo/neuronlens/cards.py`, `label_local.py` | 2-3 days, plus the GPU time in 11 |

**Total: about 3 weeks of implementation**, plus about 35-40 h of both GPUs for the production passes (section 13).
Items 1-3 can start as soon as the user decides questions 1-6. The GPUs are only needed for item 1's refits and for
tests of items 5, 7 and 9.

A sensible milestone is a **3-layer vertical slice** (L0, L30, L60) of every table, built from:

- a short lens refit (a few windows);
- a 1,000-document activation pass;
- a 2,000-token drivers sweep.

Run it through the validator and, if allowed, through their builder before any full run. It exercises every format
and every GLM-specific path (sandwich norms, GQA, interleaved RoPE, the fused gate/up) in about a day of GPU time.

---

## Appendix A. Where each of their computations lives

| what | file:lines |
|---|---|
| catalog constants (`TOP`, `MIN_COUNT`, contexts, `N_CONTEXTS`, `HELD_OUT`, `TYPICAL`) | `neuron_lens/catalog.py:34-39` |
| kept tokens / vocab decode / `put` / keys / `context` | `catalog.py:119-134, 156-202` |
| corpus cut (4,000 chars, `seq_len`), slices, `act_docs` | `neuron_lens/corpus.py:8-60` |
| estimator, targets, positions, halves | `neuron_lens/transport.py:44-258` |
| layer maps, `mid` definition, sandwich norms, RelP | `neuron_lens/layers.py:1-26, 194-200, 440-457, 493-581, 942-969`; `rules.py:36, 56, 201` |
| geometry helpers (post norms, writes, `mid_norm`, `chat_open`) | `neuron_lens/arch.py:82-105, 209-267` |
| neuron directions, read rows, write cosines, orthogonal write | `neuron_lens/neurons.py:27-69` |
| lens readout, z, `s_tops` | `neuron_lens/readout.py:12-160` |
| head token maps, copy score, `rope_mean` | `neuron_lens/heads.py:15-50` |
| activation pass and tables | `scripts/06_activations.py:88-639` |
| drivers | `scripts/07_drivers.py:46-147` |
| reads (neurons, heads) | `scripts/08_reads.py:98-274` |
| edges | `scripts/16_edges.py:55-154` |
| firings pass / tables | `scripts/17_firings.py:89-226`; `neuron_lens/firings.py:28-121` |
| sources (neurons, heads) | `neuron_lens/sources.py:37-460` |
| labels (cards, plans, schema) | `scripts/10_labels.py:95-370` |
| release layout, lens files | `scripts/12_release.py:1-36, 91-189` |
| tests | `tests/test_transport.py:24-107` |
| site builder (profile, bands, inputs) | `site:scripts/neurons/build-neuron-catalog.py:1-46, 69-148, 222-336`; `site:scripts/neurons/bands.py:25-41` |
| site data contract | `site:src/lib/data.ts`, `site:src/lib/models.ts:8-128`, `site:src/lib/catalog.json` |
