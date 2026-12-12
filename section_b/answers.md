# Section B · Numerical and conceptual answers

## Q1 · How many LoRA parameters are trainable?

A projection with frozen weight shape `(out, in)` receives LoRA factors `A ∈ ℝ^(r × in)` and `B ∈ ℝ^(out × r)`. With no bias, this adds `r × (in + out)` trainable parameters. The query width is `16 × 128 = 2,048`. Grouped-query attention uses eight key/value heads, so each of K and V has width `8 × 128 = 1,024`. The concatenated attention output for the 16 query heads has width 2,048.

| Projection | Input → output | Calculation | Parameters |
|---|---:|---:|---:|
| q | 2,048 → 2,048 | 16 × 4,096 | 65,536 |
| k | 2,048 → 1,024 | 16 × 3,072 | 49,152 |
| v | 2,048 → 1,024 | 16 × 3,072 | 49,152 |
| o | 2,048 → 2,048 | 16 × 4,096 | 65,536 |
| gate | 2,048 → 6,144 | 16 × 8,192 | 131,072 |
| up | 2,048 → 6,144 | 16 × 8,192 | 131,072 |
| down | 6,144 → 2,048 | 16 × 8,192 | 131,072 |
| **Per layer** | | | **622,592** |
| **28 layers** | | 622,592 × 28 | **17,432,576** |

The arithmetic can be reproduced by summing `16 * (i + o)` for `[(2048, 2048), (2048, 1024), (2048, 1024), (2048, 2048), (2048, 6144), (2048, 6144), (6144, 2048)]`. These dimensions belong to the assignment's hypothetical model.

## Q2 · LoRA and rsLoRA scaling

Standard LoRA multiplies `BA` by `α/r = 32/16 = 2`. Rank-stabilized LoRA instead multiplies `BA` by `α/√r = 32/4 = 8`. For fixed α, the rsLoRA scaling decays with the square root of rank, which attenuates the learned update less at higher ranks.

## Q3 · Why scale attention by √dₖ?

Assume the query and key entries are mutually independent, have zero mean and have unit variance. Each product `qᵢkᵢ` then has mean zero and variance `E[qᵢ²]E[kᵢ²] = 1`. The independent products sum to give `Var(q·k) = dₖ`, hence `Std(q·k) = √dₖ = √128 ≈ 11.314`. Dividing by `√dₖ` puts the score variance back near 1 under the stated assumptions. This reduces the tendency of the softmax to saturate as head size grows and preserves useful gradients.

## Q4 · Initialization and merging

LoRA often initializes A randomly and B to zero. The initial update `ΔW = sBA` is exactly zero, so adding it to the frozen base weights initially preserves the pretrained function. If `G = ∂L/∂ΔW`, then `∂L/∂B = sGAᵀ` can be nonzero at the first step. At B = 0, `∂L/∂A = sBᵀG = 0`. Once B moves, both factors can receive gradients.

`merge_and_unload()` adds the adapter’s learned contribution to each target layer, replacing its effective weight with `W + sBA` and returning a base model without separate adapter layers. This avoids a separate low-rank computation at inference, subject to floating-point rounding. Saving only the adapter is usually smaller and preserves the ability to load alternate adapters. For quantized base weights, merge support and precision depend on the backend. A common deployment path is to merge into a compatible higher-precision base and then quantize the merged result.
