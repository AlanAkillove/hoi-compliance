# Methodology

This document describes the compliance relation formulation, evaluation protocol, Learned State
Fusion (LSF), and selective CLIP inference implemented in `src/hoi_compliance`.

## 1. Person–equipment association

For an equipment box $g$ and person box $p$, let $A(\cdot)$ denote box area, $\mathrm{inter}(g,p)$
intersection area, and $\mathbf{1}_{\mathrm{in}}(g,p)$ indicate whether the center of $g$ lies inside
$p$. The association score is the lexicographic pair

$$
k(g,p) = \left(\mathbf{1}_{\mathrm{in}}(g,p),\; \frac{\mathrm{inter}(g,p)}{\max(A(g), 10^{-9})}\right).
$$

A gear box is attached to $\arg\max_p k(g,p)$ if the winning pair has center-inside true or overlap
fraction at least $0.3$; otherwise it is unattached. A relation pair is formed by the attached person
box, equipment box, and the relation determined by the equipment class (`helmet` → `wear_helmet`,
`no_helmet` → `not_wear_helmet`, `vest` → `wear_vest`, `no_vest` → `not_wear_vest`).

Because the public PPE datasets provide object boxes rather than independent manual person–equipment
pairing annotations, ground-truth relation pairs are derived with this same geometric rule. Label
generation and inference-time association are therefore coupled, so low observed pairing error under
this protocol does not by itself prove that real-world crowded association is solved.

## 2. Relation-level evaluation

Relations are split into head group $\{\text{wear\_helmet}, \text{not\_wear\_helmet}\}$ and torso
group $\{\text{wear\_vest}, \text{not\_wear\_vest}\}$. Predictions with score $s \ge \tau$ (default
$\tau = 0.25$) are matched per image and group against ground-truth pairs. A prediction matches a GT
pair when both person and equipment boxes have IoU $\ge 0.5$:

$$
\operatorname{IoU}(a,b) = \frac{\operatorname{area}(a \cap b)}
{\operatorname{area}(a) + \operatorname{area}(b) - \operatorname{area}(a \cap b)}.
$$

Predictions are processed in descending score order; each GT pair is matched at most once, choosing
the unmatched GT pair maximizing $\min(\mathrm{IoU}_p, \mathrm{IoU}_g)$. An unmatched prediction is a
false positive for its predicted relation; an unmatched GT pair is a false negative for its relation;
a match with the wrong relation contributes one FP to the predicted relation and one FN to the GT
relation. Per-relation precision, recall, and F1 are computed from these counts; macro F1 averages
the four relations; micro F1 aggregates counts over all four relations.

The clean-test subset removes test images flagged by the near-duplicate audit. Confidence intervals
resample images as clusters (image-level bootstrap, $B=2{,}000$, seed 7), so pairs from the same image
are resampled together.

## 3. CLIP crop probes

Given an image $x$ and a box $b$, a padded crop is extracted with 5% padding on each side; crop
embeddings are extracted with a frozen CLIP ViT-B/32 image encoder and L2-normalized. Two binary
linear probes per state group are used in LSF:

- **GT-crop probe** $f_{\mathrm{gt},g}(e)$: class-balanced standardized logistic regression trained
  on GT equipment crops (head/torso positive vs negative relation).
- **Detected-crop probe** $f_{\mathrm{det},g}(e)$: trained on detected equipment crops matched to GT
  equipment boxes (same group, IoU $\ge 0.5$) to account for the crop distribution of detector boxes.

For each probe, the positive-state probability $p = \sigma(w^\top (e - \mu)/\max(\sigma_s, 1) + b)$
is computed from standardized features. Missing or invalid crops fall back to $p = 0.5$.

## 4. Learned State Fusion (LSF)

For each detected equipment candidate, LSF builds a 13-dimensional feature vector (head and torso
models are trained separately):

$$
\phi = \big[
s_{\mathrm{dir}},\;
c_{\mathrm{det}},\;
p_{\mathrm{gt}},\; |p_{\mathrm{gt}}-0.5|,\;
p_{\mathrm{det}},\; |p_{\mathrm{det}}-0.5|,\;
z_1,\ldots,z_7
\big],
$$

where $s_{\mathrm{dir}} = +c_{\mathrm{det}}$ if the detector predicts the positive state
(wear helmet / wear vest) and $-c_{\mathrm{det}}$ otherwise; $c_{\mathrm{det}}$ is the detector
confidence; $p_{\mathrm{gt}}, p_{\mathrm{det}}$ are the two probe positive-state probabilities; and
the seven geometry features $z$ are:

$$
\begin{aligned}
z_1 &= (x_g - x_p)/w_p, &
z_2 &= (y_g - y_p)/h_p,\\
z_3 &= w_g / w_p, &
z_4 &= h_g / h_p,\\
z_5 &= A(g)/A(p), &
z_6 &= \mathrm{inter}(g,p)/A(g),\\
z_7 &= \mathrm{inter}(g,p)/A(p),
\end{aligned}
$$

using person box center $p=(x_p,y_p)$, width $w_p$, height $h_p$, and gear box center $g=(x_g,y_g)$,
width $w_g$, height $h_g$.

A group-wise logistic regression model $h_g(\phi)$ (class-balanced, $C=0.5$) predicts the probability
of the positive state. The output relation is the positive state if $h_g(\phi) \ge 0.5$ and the
negative state otherwise; the output relation confidence is

$$
s = c_{\mathrm{det}} \cdot \max\big(h_g(\phi),\, 1 - h_g(\phi)\big).
$$

### Cross-fitting procedure

To reduce probe optimism, the two probes are cross-fitted over $K=5$ folds constructed from images
and near-duplicate groups (groups are never split across folds):

1. For each fold $k$, train GT-crop and detected-crop probes on the other four folds and predict
   probe probabilities on held-out fold $k$ candidate rows.
2. Fit the group-wise fusion logistic model on out-of-fold probe probabilities (together with
   detector/geometry features) for matched training candidates.
3. Refit the two probes on all training folds for deployment; these full probes are stored in the
   JSON fusion artifact together with the fusion models.

All probes and fusion models are serialized as JSON arrays (standardized means/scales, coefficients,
intercepts), avoiding pickle. The implementation is in `hoi_compliance.fusion`.

## 5. Selective and interval visual verification

Full LSF encodes every candidate crop with CLIP. The empirical selective policy applies visual
verification only when

$$
c_{\mathrm{det}} < \tau, \qquad \tau = 0.6,
$$

and keeps the detector relation and score for $c_{\mathrm{det}} \ge \tau$. The verified-candidate
fraction is the share of candidate rows passing this test; the encoded-crop fraction additionally
counts only candidates yielding a valid crop. During end-to-end GPU inference, all selected valid
crops within an image are batched into a single per-image CLIP forward pass, so the reported crop
counts measure candidate encoding workload rather than individual forward passes. For the Francesco
test cache: 202/474 candidate crops (42.6%) are selected, i.e., 57.4% fewer CLIP-encoded candidate
crops relative to full LSF.

**Threshold caveat.** The upper threshold $\tau=0.6$ is an exploratory operating point, not a
validation-only choice. Validation preserves macro F1 down to $\tau=0.4$ (18.4% encoded crops),
while test accuracy degraded at 0.4/0.5 and was preserved from 0.6. Test results were consulted
during method exploration; independent validation is needed.

### Interval policy

For the fixed fusion scoring rule, the output confidence satisfies

$$
s = c_{\mathrm{det}} \cdot \max(p, 1-p) \le c_{\mathrm{det}},
$$

because $1/2 \le \max(p, 1-p) \le 1$. Therefore a candidate with $c_{\mathrm{det}} < \delta$ can never
pass a relation threshold $\delta$ (default 0.25), regardless of CLIP output. We prune such candidates
before cropping or CLIP encoding, verify only the interval $\delta \le c_{\mathrm{det}} < \tau$, and
keep direct predictions for $c_{\mathrm{det}} \ge \tau$. Pruned candidates receive score 0 and are
never emitted above threshold. On Francesco test this leaves 129/474 CLIP-encoded crops (27.2%; 73
pruned, 36.1% fewer encoded crops than selective-only and 72.8% fewer than full LSF), and on
validation 134/510 crops (58 pruned). Lower-bound pruning ($c_{\mathrm{det}} < \delta$) is provably
safe for the fixed score rule and compatible threshold, whereas high-confidence bypass
($c_{\mathrm{det}} \ge \tau$) is an empirical routing choice without a universal lossless guarantee.

## 6. End-to-end latency definition

`scripts/evaluate/benchmark_inference.py` measures single-image wall-clock latency with CUDA
synchronization before/after each image. The timed scope includes:

- JPEG decode and RGB conversion;
- YOLOv8n preprocessing, forward pass, NMS, and output parsing;
- person–equipment geometry association;
- padded crop extraction (only for candidates requiring visual verification in selective/interval mode);
- CLIP processor preprocessing, host-to-device transfer, per-image batched forward pass, and CPU transfer;
- probe/fusion computations and relation post-processing.

The script reports mean, median, P95, 99th-percentile (P99) tail latency, min/max latency, FPS from
mean latency, peak CUDA memory allocated/reserved, and CLIP-encoded candidate crop statistics. It
does not estimate FLOPs or substitute candidate counts for timing.

## 7. Low-label target-domain selection features

Given unlabeled target images and source-model predictions:

- **State uncertainty** $U$: for each detected person (confidence $\ge 0.25$) and each state slot
  (head, torso), if no equipment detection is associated the slot value is 1; otherwise
  $1-\max c_{\mathrm{state}}$; $U$ is the mean over person×group slots. Images without persons get
  $U=1$.
- **Relation anomaly** $R$: each slot is 1 if no state candidate is associated or both positive and
  negative state candidates occur; otherwise 0; average over slots.
- **YOLO–CLIP disagreement** $D$: mean over detected equipment candidates of the probe disagreement
  probability $P(\text{CLIP state} \ne \text{YOLO state})$.
- **Visual diversity**: cosine distance between image-level CLIP embeddings, used in greedy
  selection $S_i = \alpha U_i + \beta R_i + \gamma (1-\max_{j \in A}\cos(e_i,e_j))$.

These features are used only on unlabeled pool images; selection does not access pool ground-truth
boxes or labels.
