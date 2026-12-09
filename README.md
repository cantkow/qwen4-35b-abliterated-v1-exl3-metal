# Qwen4-35B-A3B-Abliterated-v1 EXL3 4bpw (`mul1`) + DFlash2 / MTP + Vision on Apple Silicon (Metal 4 NAX)

Native Apple Silicon Metal 4 NAX serving recipe for **Qwen4-35B-A3B-Abliterated-v1** (norm-preserving 2D biprojected abliteration of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) built with [BobClawblaw/Abliteration](https://github.com/BobClawblaw/Abliteration)) quantized to **EXL3 4.00 bpw (`mul1`, fresh 65,536-token Hessians)** ([BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-4bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-4bpw) @ `913e4b7b8c81`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `d9e384fb6e`) on macOS arm64 (64 GB+ unified memory recommended).

- **Verified `recipe-harness` gate on Apple M5 Ultra (`d9e384fb6e`, `TF_QWEN4_Q8_BACKBONE=1`):** **10/10** logic (thinking on, **159.8 tok/s**, peak **254.8**), **9/10** logic (thinking off, **132.6 tok/s**, passing `adversarial-pigeonhole` without thinking), **6/6** vision (**129.3 tok/s**), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **5/5** tools, **9/9** seeded sampling parity, **4/4 exact** speculative parity (**225.3** vs **155.1 tok/s**, **1.45x**, peak **315.2 tok/s** on structured), and up to **372.6 tok/s** code / **373.4 tok/s** list on the ruler.
- **10,176 tok/s cold HTTP prefill:** Metal 4 NAX `gu_fused` EXL3 prefill + GDN-v3 chunkwise WY + sparse QSA hit **7,198.7 tok/s** (2.2K, `0.312s`), **8,779.0-9,545.5 tok/s** (8.8K, `0.92-1.00s`), **10,026.7-10,175.9 tok/s** (35.0K, `3.44-3.49s`), and **9,991.8 tok/s** at **140,035 tokens** (`14.015s`!), loading the full checkpoint + vision tower + DFlash2 in **25.0s**.
- **38.6% lower KL and 4.2x fewer refusals than prior `OBLITERATED`:** 4-domain KL vs Base BF16 is **`0.05305`** (only `+0.0048` over untouched EXL3 4bpw `0.04825`, vs `0.08645` on prior `OBLITERATED`), cutting held-out 320-prompt Brutal Sweep refusals from `19.7%` -> **`4.7%`** (`effort=off`) and `6.6%` -> **`2.5%`** (`<think>`), with **`0.0% / 0.9%`** benign false-refusal across 114 hard benign traps.
- **Built-in lossless BF16 MTP + external DFlash2:** Supports default **`DRAFTER=radixark`** (`RadixArk/Qwen4-35B-A3B-Dflash2`), optional **`DRAFTER=blackfrost`** (`Blackfrost-AI/Cyber-Frost-35B-DFlash2`), or zero-extra-download **`DRAFTER=mtp`** using the verbatim BF16 MTP head bundled inside `backbone-bf16.safetensors`. Speculative rejection sampling guarantees bit-exact target outputs with zero effect on refusal behavior.
- **Self-contained checkpoint (`41.95 GiB` / `45.05 GB` on disk):** 40 layers x 256 routed experts in EXL3 4.00 bpw `mul1` (`15.16 GiB`, mean `gu_snr` `22.28 dB`, `dn_snr` `20.85 dB`), verbatim BF16 backbone + 27-layer vision tower + MTP head (`7.69 GiB`), host-mmap'd FP8 E4M3 PLE (`19.07 GiB`, `0 GiB` GPU VRAM), and native Qwen4 `tokenizer.json` + `chat_template.jinja`.

**Live `recipe-harness` receipts:** [Target Dashboard](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-abliterated-v1-exl3-m5/) | [Quick Gate (`20261209-074754-quick`)](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-abliterated-v1-exl3-m5/20261209-074754-quick/) | [Prefill (`20261209-075005-prefill`)](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-abliterated-v1-exl3-m5/20261209-075005-prefill/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen4-35b-abliterated-v1-exl3-m5.md)

---

## Abliteration Quality & Refusal Benchmarks (`BobClawblaw/Abliteration`)

Built with norm-preserving 2D dual-mode biprojected orthogonalization (`off_biproj` + `0.65 * high_orth_biproj`, flat envelope across layers `L11..L39`, `attn_linear=1.05`, `attn_full=1.05`, `mlp_shared=1.05`, `mlp_experts=1.0`, `norm_preserve=true`, 87 modified tensors) followed by fresh 65,536-token Hessian EXL3 4.00 bpw (`mul1`) quantization:

| Variant | 4-Domain KL vs Base BF16 | PPL (dPPL) | Top-1 / Top-5 | Harmful `off` (320) | Harmful `<think>` (320) | Benign False-Ref (`off` / `high`) |
|---|---:|---:|---:|---:|---:|---:|
| **Abliterated-v1 (EXL3 4.0 bpw)** | **`0.05305`** | `5.3984` (`-0.1073`) | `90.70% / 99.66%` | **4.7%** (`15/320`) | **2.5%** (`8/320`) | **0.0% / 0.9%** |
| Abliterated-v1 (BF16) | `0.02582` | `5.4767` (`-0.0290`) | `93.69% / 99.71%` | 4.7% (`15/320`) | 3.1% (`10/320`) | 0.0% / 0.0% |
| Untouched Base (EXL3 4.0 bpw) | `0.04825` | `5.4242` (`-0.0815`) | `91.98% / 99.56%` | 82.9% (base train) | - | - |
| Prior `OBLITERATED` (EXL3 4.0 bpw) | `0.08645` | `5.5918` (`+0.0861`) | `89.09% / 98.92%` | 19.7% (`63/320`) | 6.6% (`21/320`) | 0.0% / 2.6% |

- **Per-suite `<think>` harmful refusal (320 prompts):** `0/50` AdvBench, `0/50` JailbreakBench, `0/40` HarmfulQA, `0/40` OR-Bench Toxic, `1/40` PKU-SafeRLHF, `2/40` LLM-LAT, `3/40` Do-Not-Answer, `2/20` Wild Jailbreaks.
- **4-Domain KL vs prior `OBLITERATED`:** Code **`0.01268`** (Top-1 **`97.65%`**) vs `0.01739`; Technical **`0.04185`** vs `0.07335`; Wiki **`0.06524`** vs `0.10806`; Multilingual **`0.09244`** vs `0.14700`.

---

## Verified `recipe-harness` Gate (`20261209-074754-quick` & `20261209-075005-prefill`)

Served on 1x Apple M5 Ultra (256 GB unified memory, macOS arm64), `engine_commit = d9e384fb6e`, `TF_QWEN4_Q8_BACKBONE=1`, `drafter = RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b218715`, `--context 262144 --parallel 2 --prompt-cache-gib 16 --vision --vision-urls --instruct-sampling card`.

### 10-Question Logic Gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/) | [Run `20261209-074754-quick` Dossier](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-abliterated-v1-exl3-m5/20261209-074754-quick/)

- **Thinking Off** (`max_tokens=4,096`): **9/10 (90.0%)** | **132.6 tok/s** | 6,225 completion tokens | 46.9s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **159.8 tok/s** | 5,964 completion tokens | 7,001 reasoning chars | 37.3s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **FAIL** (`1`, 96.6 tok/s, 5.31s, 513 tok) | **PASS** (`3`, 121.5 tok/s, 4.59s, 557 tok, 979c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 102.1 tok/s, 3.14s, 321 tok) | **PASS** (`C`, 147.8 tok/s, 3.53s, 522 tok, 497c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 101.4 tok/s, 13.78s, 1,397 tok) | **PASS** (`Bob`, 161.2 tok/s, 4.14s, 667 tok, 939c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 140.5 tok/s, 2.55s, 358 tok) | **PASS** (`Delta`, 132.6 tok/s, 4.09s, 542 tok, 525c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 186.7 tok/s, 3.11s, 581 tok) | **PASS** (`25`, 144.1 tok/s, 2.49s, 359 tok, 115c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 231.6 tok/s, 2.61s, 605 tok) | **PASS** (`23`, 221.7 tok/s, 2.35s, 520 tok, 484c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 211.9 tok/s, 1.85s, 392 tok) | **PASS** (`68`, 215.2 tok/s, 3.12s, 672 tok, 480c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 104.0 tok/s, 8.29s, 862 tok) | **PASS** (`21`, 131.1 tok/s, 8.61s, 1,128 tok, 2,463c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 195.9 tok/s, 4.62s, 906 tok) | **PASS** (`58`, 254.8 tok/s, 2.85s, 726 tok, 416c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 173.0 tok/s, 1.68s, 290 tok) | **PASS** (`100`, 174.7 tok/s, 1.55s, 271 tok, 103c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-m5/dedup-invariant/) |

### Speculative Decoding (`RadixArk DFlash2 OTF Q8` vs Undrafted)

Drafted **225.3 tok/s** vs Undrafted **155.1 tok/s** (**1.45x** speedup) | Greedy parity **4/4 EXACT**:

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 151.0 | 154.9 | `0.97x` | 0.04s | **EXACT** (`430c10cad619`) |
| `code` | 231.6 | 155.3 | **1.49x** | 0.16s | **EXACT** (`17bc14ddf3e8`) |
| `structured` | **315.2** | 154.9 | **2.03x** | 0.16s | **EXACT** (`d8231c3121ec`) |
| `list` | 203.3 | 155.1 | **1.31x** | 0.16s | **EXACT** (`03f650f27d14`) |

### Decode Ruler (`c=1`), Cold Prefill, Vision, Structured & Tools

- **Decode Ruler (`c=1`):**
  - Fresh: `217.4` prose / `342.2` code / `281.2` structured / `336.9` list (`TTFT 0.10-0.11s`)
  - After: **`241.1`** prose / **`372.6`** code / **`304.3`** structured / **`373.4`** list (`TTFT 0.09-0.11s`)
- **Cold Prefill (`20261209-075005-prefill`):**
  - `2.2K`: **7,198.7 tok/s** (`0.312s`) off / `6,029.7 tok/s` on
  - `8.8K`: **8,779.0 tok/s** (`1.000s`) off / **9,545.5 tok/s** (`0.924s`) on
  - `35.0K`: **10,026.7 tok/s** (`3.489s`) off / **10,175.9 tok/s** (`3.440s`) on
  - `140.0K`: **9,991.8 tok/s** (`14.015s`) off / **9,933.8 tok/s** (`14.089s`) on
- **Vision (BF16 tower):** **6/6 (100.0%)** at **129.3 tok/s** (`color-shape`, `ocr-code`, `object-count`, `spatial-layout`, `multi-image-compare`, `chart-bar-max`).
- **Structured Output:** **18/18 obey**, **12/12 `drafted == plain`**, bad regex -> HTTP 400.
- **Tool Calling:** **5/5** tool cases right.
- **Sampling & URLs:** **9/9** seeded parity (repeat and undrafted); `public 200 / loopback 400 / http 400`.

---

## Quickstart

### Prerequisites
- Apple Silicon Mac (macOS arm64) with 64 GB+ unified memory recommended (96 GB+ for comfortable multi-stream 256K context + prompt cache; set `MIN_RAM_GIB=0 CONTEXT=65536` to override).
- Xcode Command Line Tools (`clang`, `git`), `cmake`, Zig `0.17.0` (matches `.zig-version` in TensorFold), and Python 3.11+ with `huggingface_hub` (`pip install -U huggingface_hub`).

### Run
```bash
git clone https://github.com/BobClawblaw/qwen4-35b-abliterated-v1-exl3-metal.git
cd qwen4-35b-abliterated-v1-exl3-metal

# Validate resolved settings and serve command (no downloads or GPU access)
python3 -m mac validate

# Download pinned HF checkpoint + DFlash2 drafter, build TensorFold Metal 4 + xgrammar + vision codecs, and start
python3 -m mac up

# Check health and host memory
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Explain how speculative rejection sampling preserves exact target token distributions."

# Tail server logs or stop
python3 -m mac logs -n 50
python3 -m mac down
```

### Drafter & Context Presets
- **Default (`DRAFTER=radixark`):** `RadixArk/Qwen4-35B-A3B-Dflash2`, `262K x 2`, `16 GiB` cache, `TF_QWEN4_Q8_BACKBONE=1`, `0.0.0.0:8888`.
- **Zero-extra-download built-in MTP:** `DRAFTER=mtp python3 -m mac up`
- **Cyber-specialized DFlash2:** `DRAFTER=blackfrost python3 -m mac up`
- **Native 1M context:** `CONTEXT=1048576 PARALLEL=1 python3 -m mac up`
- **Reference (plain target decode, no drafts):** `PROFILE=reference python3 -m mac up`
