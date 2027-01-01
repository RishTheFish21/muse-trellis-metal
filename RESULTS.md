# Trellis Metal measurements

[Raw numbers](measurements.json) · [How to run](README.md#install) · [Run a compatibility test](CONTRIBUTING.md) · [Pinned weights](https://huggingface.co/RishTheFish/Muse-Glimmer-1.5-30B-Trellis-Metal/tree/1dacc1d880642090ceb51a3dd8e101e86c4745cf)

## What changed on one M5?

Trellis generated 15.1% more tokens per second than the Ora checkpoint in the same decoder. The increase cost 342 MiB in peak process footprint. Trellis had a longer model load in these runs, so the result applies to generation after loading. On a short, one-off question, startup can dominate.

| MacBook Air M5, 24 GB, macOS 27.0 | Ora 1.9 bpw | Trellis Metal |
| --- | ---: | ---: |
| Text weights | 6.61 GB | 6.60 GB |
| Aggregate decode rate | 2.37 tokens/s | 2.72 tokens/s |
| Median time to first model token after loading | 1.06 s | 0.92 s |
| Model load in the two visits | 9.50 s, 9.05 s | 20.18 s, 19.66 s |
| Peak process footprint | 6.57 GiB | 6.90 GiB |
| Increase in system swap | 0 MiB | 0 MiB |

We ran Ora, Trellis, Trellis, then Ora in separate processes. Both models used the same independent Apple Metal implementation with 256 context slots. We have no timing for Ora’s own serving software. Four 31-token prefixes each produced 32 timed greedy steps per visit after the first token. That gives 256 timed steps per checkpoint. We divided total tokens by total decode seconds before rounding. The two visit pairs improved by 11.5% and 19.0%. Each of the four prompts was faster in aggregate with Trellis. These short runs do not establish sustained speed, long-context performance or speed on other Macs.

## What happened to quality?

| Text checkpoint | Storage | CommonsenseQA ↑ | WikiText-2 perplexity ↓ |
| --- | ---: | ---: | ---: |
| [Meta BF16](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 55.71 GB | 79.38% | 14.58 |
| [ModelLab Mixed GGUF](https://huggingface.co/RishTheFish/Muse-Glimmer-1.5-30B-Mixed-GGUF) | 10.74 GB | 77.50% | 15.62 |
| [Ora 1.9 bpw](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR) | 6.61 GB | 77.81% | 18.67 |
| [Trellis Metal](https://huggingface.co/RishTheFish/Muse-Glimmer-1.5-30B-Trellis-Metal) | 6.60 GB | 78.13% | 18.96 |

Trellis got 250 of 320 questions right. Ora got 249 and original Muse got 254. Against Ora, Trellis gained 13 answers and lost 12. The paired 95% interval on the difference spans −2.81 to +3.44 percentage points. The test cannot distinguish the two reliably.

On WikiText-2, lower is better. Trellis had 1.55% higher perplexity than Ora, with a paired 95% interval from +0.14% to +2.99%. The larger [Mixed GGUF](https://github.com/RishTheFish21/muse-mac) tracked the original more closely on this metric.

We scored five answer options on a development subset of CommonsenseQA and 9,216 next-token predictions across 96 WikiText-2 articles. We used 20,000 paired bootstrap draws by question or article. Previous experiments used these examples. Independent coding, reasoning and long-context evaluations remain open. We evaluated BF16 in sections, so there is no directly comparable live speed or RAM figure for it.

## What did the released runner use?

With 1,024 context slots, the standalone runner peaked at 7,189 MiB (7.02 GiB) of process memory with 5.96 GiB of Metal buffers and zero new swap. Those memory counters overlap. Peak process memory excludes other applications and the rest of macOS. Storage uses decimal GB and memory uses binary GiB.

The standalone check produced a median of 2.91 tokens/s for four short continuations. All four matched the paired Trellis outputs token for token. A separate cold start took 39.79 seconds to load and a reload after compilation took 9.15 seconds. A pair of related arithmetic prompts reused 144 of 164 input tokens. Time to the first model token for the second question fell from 5.44 s to 0.52 s with the cache, with identical 31-token outputs. This example only applies to a matching prefix.

The optimized and reference kernels selected the same next token in 256 fixed positions. That checks the implementation. It does not measure general accuracy. All generation rates include reasoning and formatting tokens. The first visible answer can arrive later than the first model token.
