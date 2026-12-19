# Live Gen-AI Benchmark Receipt — `Qwen/Qwen4-35B-A3B`
- **Timestamp:** `2026-12-19T10:35:24.393930`
- **Model:** `Qwen/Qwen4-35B-A3B (56.823B total, 40L x 256 experts, 128/128 Engram, real mtp.layers.0)`
- **Engine & Config:** `Q4_256` dense + `VQ4_256` (`1 KiB u5` 2-row, `24.8–25.2 dB`), `LRU 1600 MiB`, `T=2`, `QD=8`, `MTP K=8`, `d_bhdr=8`, **`m_bhdr=0` (exact 248,320-row verifier)**, `mtp_top_k=2`, `min_margin=1.5`
- **Host Snapshot:** bg CPU `147.7% → 85.4%` | `CPU_Speed_Limit`: `100 → 100` | swap `1034.0 → 1416.5 MiB` (`+382.5 MiB` net)

## Summary
- **Auto-Graded Score:** `5/8 PASS` *(check `CHECK` rows manually below)*
- **Weighted Decode:** **`2.616 tok/s`** (`659` tokens in `251.94 s`)
- **Mean / Peak Decode:** `2.768 tok/s` / **`3.792 tok/s`**
- **Weighted Prefill:** **`4.209 tok/s`**
- **MTP Efficiency:** `2.58 tok/step`, `55.6%` accept
- **Total NVMe Read:** `69.27 GiB`

## Per-Prompt Metrics
| Test | Category | Auto-Grade | Prefill | Decode (`ms/tok`) | `tok/step` (`acc%`) | LRU Hit% | NVMe GiB | `maxrss` | Swap Δ | EOS |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `MATH_PROFIT` | Multi-step Math | **FAIL** | 4.12 tok/s (15.78s) | **2.3 tok/s** (434.9ms) | 2.89 (56.8%) | 63.4% | 13.07 | 3054.4M | +478.5M | cap |
| `LOGIC_SISTERS` | Logic Reasoning | **CHECK** | 3.81 tok/s (10.24s) | **2.063 tok/s** (484.8ms) | 2.14 (53.8%) | 66.5% | 7.93 | 3045.6M | -32.0M | cap |
| `CRT_WIDGETS` | CRT Trap | **PASS** | 3.88 tok/s (12.38s) | **2.567 tok/s** (389.6ms) | 2.64 (69.4%) | 67.6% | 8.08 | 3033.5M | +0.0M | cap |
| `CODE_MERGE` | Python Coding | **PASS** | 3.82 tok/s (12.03s) | **3.569 tok/s** (280.2ms) | 3.18 (57.6%) | 65.7% | 9.44 | 3038.5M | +0.0M | ✓ |
| `JSON_EXTRACT` | Structured JSON | **PASS** | 5.48 tok/s (12.77s) | **3.792 tok/s** (263.7ms) | 3.77 (73.5%) | 53.5% | 8.37 | 3051.4M | +0.0M | ✓ |
| `FACT_TCP_UDP` | Factual Tech | **PASS** | 4.35 tok/s (8.5s) | **2.405 tok/s** (415.9ms) | 1.8 (40.4%) | 69.9% | 8.25 | 3059.0M | -32.0M | ✓ |
| `COMP_CRATES` | Reading Comp | **FAIL** | 3.86 tok/s (15.53s) | **2.543 tok/s** (393.3ms) | 2.14 (47.1%) | 63.0% | 8.74 | 3045.4M | -32.0M | ✓ |
| `WRITE_RECURSION` | Writing / Analogy | **PASS** | 4.47 tok/s (8.29s) | **2.906 tok/s** (344.1ms) | 2.1 (46.4%) | 72.5% | 5.39 | 3044.6M | +0.0M | ✓ |

## Verbatim Outputs & Profiles
### `MATH_PROFIT` — Multi-step Math (**FAIL**: Missing 306)
- **Prompt:** A store buys 15 jackets at $42 each. It sells 12 of them at $65 each and the remaining 3 at a 20% discount off $65. What is the total profit? Show the steps briefly.
- **Expected:** $306 (cost=$630, rev=$780+$156=$936)
- `PROFILE (ms/batch over 44): PLE=22.1 HC=73.0 LIN=134.3(in=66.6,cv=3.8,dn=33.9,out=24.3) FULL=42.5 SH=56.2 RT=15.0 LRU=464.5 MOE=358.9 LM=34.0 | SUM=1200.4 ms`
- `MTP STATS: K=8 d_bhdr=8 m_bhdr=0 steps=44 drafted=146 accepted=83 (56.8%) avg_toks/step=2.89 early_stops=38 | avg_mtp=6.48 ms (146 calls)`
- `LRU STATS: hits=29970 misses=17304 (hit_rate=63.4%) nvme_read=13.07 GiB cap=1599.5 MiB | CCA_hot=0 cold=47274`
```text
Let's break this down step by step.

**1. Calculate the total cost (expense):**
The store bought 15 jackets at $42 each.
$$15 \times \$42 = \$630$$
Total Cost = **$630**

**2. Calculate the revenue from the first group of jackets:**
It sold 12 of them at $65 each.
$$12 \times \$65 = \$780$$
Revenue 1 = **$780**

**3. Calculate the revenue from the remaining jackets:**
There are
```

### `LOGIC_SISTERS` — Logic Reasoning (**CHECK**: Needs manual check)
- **Prompt:** Alice has 3 brothers. Each brother has 2 sisters. How many sisters does Alice have? Explain in one or two sentences.
- **Expected:** 1 sister
- `PROFILE (ms/batch over 37): PLE=17.6 HC=56.8 LIN=98.7(in=48.6,cv=2.7,dn=22.7,out=19.3) FULL=24.5 SH=39.5 RT=8.4 LRU=441.7 MOE=284.0 LM=28.3 | SUM=999.6 ms`
- `MTP STATS: K=8 d_bhdr=8 m_bhdr=0 steps=37 drafted=78 accepted=42 (53.8%) avg_toks/step=2.14 early_stops=35 | avg_mtp=8.70 ms (78 calls)`
- `LRU STATS: hits=20855 misses=10494 (hit_rate=66.5%) nvme_read=7.93 GiB cap=1599.5 MiB | CCA_hot=0 cold=31349`
```text
Alice has **2 sisters**.

Since each brother has exactly 2 sisters, the total number of girls in the family is 2. Because Alice is one of those girls, the other sister must be someone else, so Alice has 2 sisters.

Wait — that's a bit circular. Let me redo it cleanly:

If each of Alice's 3 brothers has 2 sisters,
```

### `CRT_WIDGETS` — CRT Trap (**PASS**: Found 5 minutes)
- **Prompt:** If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets? Explain briefly.
- **Expected:** 5 minutes
- `PROFILE (ms/batch over 36): PLE=13.1 HC=58.3 LIN=101.6(in=49.4,cv=2.7,dn=24.1,out=20.3) FULL=24.9 SH=40.0 RT=8.9 LRU=419.3 MOE=295.8 LM=30.5 | SUM=992.4 ms`
- `MTP STATS: K=8 d_bhdr=8 m_bhdr=0 steps=36 drafted=85 accepted=59 (69.4%) avg_toks/step=2.64 early_stops=33 | avg_mtp=7.03 ms (85 calls)`
- `LRU STATS: hits=22344 misses=10703 (hit_rate=67.6%) nvme_read=8.08 GiB cap=1599.5 MiB | CCA_hot=0 cold=33047`
```text
It would take **5 minutes**.

Here is the logic behind this:

If 5 machines take 5 minutes to produce 5 widgets, that means each individual machine takes **5 minutes** to produce a single widget.

Therefore, if you have 100 machines working simultaneously, each machine will take 5 minutes to produce its own widget. Since they are all working in parallel, the entire group will finish the 100 widgets in the same **
```

### `CODE_MERGE` — Python Coding (**PASS**: All 5 merge_intervals unit tests passed)
- **Prompt:** Write a concise Python function merge_intervals(intervals) that merges overlapping [start, end] intervals and returns the sorted merged list. Return only the code.
- **Expected:** Working merge_intervals passing 5 unit tests
- `PROFILE (ms/batch over 33): PLE=22.6 HC=66.6 LIN=127.1(in=57.2,cv=3.8,dn=37.0,out=23.7) FULL=30.8 SH=49.1 RT=12.7 LRU=153.3 MOE=339.5 LM=34.9 | SUM=836.6 ms`
- `MTP STATS: K=8 d_bhdr=8 m_bhdr=0 steps=33 drafted=125 accepted=72 (57.6%) avg_toks/step=3.18 early_stops=31 | avg_mtp=6.77 ms (125 calls)`
- `LRU STATS: hits=23906 misses=12494 (hit_rate=65.7%) nvme_read=9.44 GiB cap=1599.5 MiB | CCA_hot=0 cold=36400`
```text
```python
def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
```<|im_end|>
```

### `JSON_EXTRACT` — Structured JSON (**PASS**: Parsed JSON exact=True: {'name': 'Maya Patel', 'role': 'Staff Engineer', 'salary_usd': 185000, 'remote': True})
- **Prompt:** Return ONLY valid JSON with keys "name", "role", "salary_usd" (integer), and "remote" (boolean) extracted from: "Maya Patel joined as a Staff Engineer earning $185,000 per year, working fully remote from Austin."
- **Expected:** {"name":"Maya Patel","role":"Staff Engineer","salary_usd":185000,"remote":true}
- `PROFILE (ms/batch over 13): PLE=33.9 HC=66.4 LIN=127.0(in=57.8,cv=3.7,dn=34.5,out=23.8) FULL=29.9 SH=57.0 RT=12.7 LRU=214.5 MOE=366.4 LM=37.1 | SUM=944.9 ms`
- `MTP STATS: K=8 d_bhdr=8 m_bhdr=0 steps=13 drafted=49 accepted=36 (73.5%) avg_toks/step=3.77 early_stops=11 | avg_mtp=6.20 ms (49 calls)`
- `LRU STATS: hits=12747 misses=11086 (hit_rate=53.5%) nvme_read=8.37 GiB cap=1599.5 MiB | CCA_hot=0 cold=23833`
```text
```json
{
  "name": "Maya Patel",
  "role": "Staff Engineer",
  "salary_usd": 185000,
  "remote": true
}
```<|im_end|>
```

### `FACT_TCP_UDP` — Factual Tech (**PASS**: 2 sentences, TCP+UDP=True)
- **Prompt:** In exactly 3 concise sentences, explain the difference between TCP and UDP and name one real-world use case for each.
- **Expected:** 3 accurate sentences covering reliability/ordering + 1 use case each
- `PROFILE (ms/batch over 45): PLE=16.4 HC=53.8 LIN=99.5(in=48.3,cv=2.8,dn=23.8,out=19.2) FULL=22.7 SH=35.1 RT=9.7 LRU=191.2 MOE=252.4 LM=27.9 | SUM=708.8 ms`
- `MTP STATS: K=8 d_bhdr=8 m_bhdr=0 steps=45 drafted=89 accepted=36 (40.4%) avg_toks/step=1.80 early_stops=45 | avg_mtp=10.90 ms (89 calls)`
- `LRU STATS: hits=25342 misses=10924 (hit_rate=69.9%) nvme_read=8.25 GiB cap=1599.5 MiB | CCA_hot=0 cold=36266`
```text
TCP is a connection-oriented protocol that guarantees reliable, ordered delivery of data through acknowledgments and retransmissions, making it ideal for applications like email or file transfers where data integrity is critical. UDP is a connectionless protocol that provides minimal protocol overhead and no delivery guarantees, prioritizing speed over reliability, which suits real-time applications like live streaming or online gaming where low latency matters more than perfect data delivery.<|im_end|>
```

### `COMP_CRATES` — Reading Comp (**FAIL**: Missing 114)
- **Prompt:** Read carefully: 'Northwind shipped 40 crates on Monday, canceled 6 on Tuesday, and doubled Monday's original shipment on Wednesday.' How many total crates were shipped net of cancellation? Give the number and one-sentence proof.
- **Expected:** 114 crates (40 - 6 + 80)
- `PROFILE (ms/batch over 29): PLE=15.7 HC=59.7 LIN=109.7(in=51.3,cv=2.6,dn=29.3,out=21.0) FULL=27.0 SH=41.2 RT=15.2 LRU=218.6 MOE=289.7 LM=29.3 | SUM=806.1 ms`
- `MTP STATS: K=8 d_bhdr=8 m_bhdr=0 steps=29 drafted=70 accepted=33 (47.1%) avg_toks/step=2.14 early_stops=28 | avg_mtp=6.29 ms (70 calls)`
- `LRU STATS: hits=19730 misses=11565 (hit_rate=63.0%) nvme_read=8.74 GiB cap=1599.5 MiB | CCA_hot=0 cold=31295`
```text
Based on the text provided, the number of total crates shipped is **74**.

**Proof:**
The total is calculated by taking the initial 40 crates, subtracting the 6 canceled crates, and adding the 80 crates (which are double the original shipment) mentioned for Wednesday.<|im_end|>
```

### `WRITE_RECURSION` — Writing / Analogy (**PASS**: 4 sentences)
- **Prompt:** Explain recursion to a 12-year-old using one concrete everyday analogy in 2 to 4 sentences.
- **Expected:** Clear everyday analogy + base case / self-reference, 2-4 sentences
- `PROFILE (ms/batch over 29): PLE=12.5 HC=57.8 LIN=108.6(in=49.8,cv=3.1,dn=26.9,out=22.0) FULL=26.7 SH=31.4 RT=10.1 LRU=159.1 MOE=255.1 LM=28.5 | SUM=689.8 ms`
- `MTP STATS: K=8 d_bhdr=8 m_bhdr=0 steps=29 drafted=69 accepted=32 (46.4%) avg_toks/step=2.10 early_stops=28 | avg_mtp=7.70 ms (69 calls)`
- `LRU STATS: hits=18821 misses=7141 (hit_rate=72.5%) nvme_read=5.39 GiB cap=1599.5 MiB | CCA_hot=0 cold=25962`
```text
Think of a toy train set where you have to stack blocks to build a tower. To build the tower, you need to place a block on top of another block. But to place that block, you first need to build a smaller tower underneath it. This process repeats until you have a complete tower.<|im_end|>
```
