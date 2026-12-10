# Mathematical foundations and heuristic M4

This document explains the mathematical rationale, neural evidence and scoring rules of the current TopoGraph research implementation. It is a technical reference, not an installation prerequisite. The equations below describe the audited M4 engine and its reusable mathematical modules; they are not a claim of recognition accuracy or a proof of the proposed research hypothesis.

For installation see [Installation](INSTALLATION.md), for software organization see [Architecture](ARCHITECTURE.md), for executable protocols see [Experiments](EXPERIMENTS.md), and for controlled comparisons see [Evidence and ablations](EVIDENCE_AND_ABLATIONS.md).

## 1. Research problem and design rationale

Let $I:\Omega\to[0,1]^3$ be an RGB image on a finite pixel grid $\Omega$. We seek a collection of regional masks $M_i\subseteq\Omega$ and candidate food labels $c_i$. Different experts can propose different partitions, use different names, miss foods or split a single food into several components. Therefore region identity, spatial agreement and semantic agreement are distinct problems.

The current architecture separates them into concept discovery, geometric correspondence and selection, regional semantic scoring, and human review. Conventional overlap and cosine similarity provide reference measures. Persistent homology and finite graphon descriptors are investigated as additional information, not replacements for these measures. The central hypothesis is that they may improve selection against independent annotations. The present implementation does not establish that hypothesis.

## 2. What the pretrained experts contribute

| Expert | Evidence used in the current pipeline | Rationale and limitation |
|---|---|---|
| SAM3 | Text-conditioned binary masks, category strings and confidence scores | Spatial localization of proposed concepts; wording and thresholds can change the number and shape of masks. |
| YOLOE | Open-vocabulary masks, class names and confidence scores | A different proposal mechanism and a source of complementary evidence; thresholds and NMS affect selection. |
| Mask2Former | Native-ID map, class/mask logits, aggregated normalized fields and exposed visual tensors | Additional spatial support; native IDs are not mapped to food categories in M4. |
| Qwen4 | Global concept suggestions; isolated-region names, alternatives and textual evidence through Ollama | Contextual semantic discovery, not pixel-accurate masks, calibrated probabilities or exposed hidden states. |
| SigLIP2 | Image and text embeddings, cosine similarities and prompt-family evidence | Continuous semantic representation for comparison, persistence and affinity kernels; scores are not calibrated food probabilities. |

The full M4 run first obtains global concepts from Qwen and SigLIP, interleaves both lists, combines them with user-supplied concepts, normalizes aliases and truncates to the configured vocabulary budget. SAM3 and YOLOE receive this vocabulary. Mask2Former operates independently. After geometry selection, Qwen evaluates isolated regional views and SigLIP evaluates regional image/text relationships.

A fixed alias map currently merges selected names (for example, `white rice` and `cooked rice` into `rice`). This is not a complete food ontology or a learned semantic equivalence relation. Fine-grained prompt studies can be conducted independently of this normalization.

Sources: [`m4_image_fusion.py`](../research_lab/experiments/m4_image_fusion.py), [`sam3_yoloe_image_segmentation.py`](../research_lab/experiments/sam3_yoloe_image_segmentation.py), [`qwen_siglip_image_recognition.py`](../research_lab/experiments/qwen_siglip_image_recognition.py).

### Mask2Former foreground support

If $a_{qc}$ denotes the class logit for query $q$ and class $c$, and $b_q(x)$ the mask logit at pixel $x$, the adapter aggregates query contributions (excluding the no-object class from the output):

$$s_c(x)=\sum_q \operatorname{softmax}(a_q)_c\,\operatorname{sigmoid}(b_q(x)).$$

The aggregate fields are bilinearly resampled to the original image size, then normalized over retained IDs using a small positive denominator floor. Denote the resulting fields by $p_c(x)$. The experimental foreground support is

$$f(x)=\operatorname{clip}(1-p_0(x),0,1).$$

The assumption that native ID 0 represents background is provisional. The field is not a calibrated food probability. Nonzero native-ID components provide region proposals; connected components use an eight-neighbor pixel structure. The geometry engine may clip other candidates to $f\geq0.5$. Mask2Former does not contribute a food-name vote.

Source: [`mask2former_food_segmentation.py`](../research_lab/experiments/mask2former_food_segmentation.py).

## 3. Conventional spatial evidence

For nonempty masks $A,B\subseteq\Omega$, the intersection over union and containment measures are

$$J(A,B)=\frac{|A\cap B|}{|A\cup B|},\qquad C(A,B)=\frac{|A\cap B|}{\min(|A|,|B|)}.$$

IoU measures overlap relative to total support. Containment helps detect a smaller fragment contained in a larger proposal, even when IoU is low. Neither measure establishes that two masks correspond to the same food, nor that either is accurate.

For a candidate $M$ and expert reference masks $B_1,\ldots,B_k$, the agreement score is the mean IoU:

$$A(M)=\frac1k\sum_{j=1}^k J(M,B_j).$$

The engine forms one union reference per represented expert in a group before computing this mean. The references are model proposals, not human ground truth.

## 4. Geometric persistent homology

A filtration is a nested family of complexes $K_s\subseteq K_t$ whenever $s\leq t$. Persistent homology studies the evolution of homology groups along these inclusions. Here the relevant dimensions are $H_0$ (connected components) and $H_1$ (holes), with coefficients in $\mathbb F_2$ in the GUDHI cubical pathway.

For a binary mask $M$, define $d_{\mathrm{in}}$ as the Euclidean distance transform of the mask indicator and $d_{\mathrm{out}}$ as the transform of its complement. The active geometric analysis uses the signed-distance field

$$u_M(x)=\frac{d_{\mathrm{out}}(x)-d_{\mathrm{in}}(x)}{\max(H,W)}.$$

Inside pixels have negative values and outside pixels positive values. The image field is resampled bilinearly when needed to the configured maximum side length (default 40 in M4). The cubical complex is filtered by sublevel sets of this resampled field. Pixels are treated as closed two-dimensional cells. Faces enter no later than their incident higher-dimensional cells.

A persistence diagram $D_k(M)$ records birth/death pairs in dimension $k$. The implementation compares finite bars with a bottleneck assignment, allowing matching to the diagonal:

$$d_B(D,E)=\inf_{\gamma}\sup_{x\in D}\|x-\gamma(x)\|_\infty.$$

Here the formula describes the usual finite-diagram matching with diagonal multiplicity. The implementation explicitly excludes essential bars from this distance, while separately recording essential counts. M4 uses

$$T_g(A,B)=\exp\left(-\frac{d_B(D_0(A),D_0(B))+d_B(D_1(A),D_1(B))}{0.05}\right).$$

Thus small diagram distances yield greater topological similarity. This is a heuristic transformation with a fixed scale, not a probability. The descriptors can distinguish some structural differences that IoU does not summarize, but they can also ignore spatial displacement or fine boundary detail. Resampling can erase small features.

The separate Mask2Former foreground analysis also computes sublevel persistence on a resampled $1-f$ field. This field and the signed-distance surrogate represent different evidence and should not be interpreted as interchangeable probabilities.

Sources: [`mask_similarity_and_persistence.py`](../research_lab/experiments/mask_similarity_and_persistence.py), [`topology.py`](../research_lab/tgfv/topology.py), [`geometric_analysis.py`](../research_lab/experiments/geometric_analysis.py).

## 5. Geometric graphons and finite relational descriptors

A graphon in the bounded dense-graph setting is a symmetric measurable function $W:[0,1]^2\to[0,1]$. A symmetric affinity matrix $K\in[0,1]^{n\times n}$ induces a step graphon by assigning $W_K(x,y)=K_{ij}$ on products of equal-length intervals of the unit interval.

In the active M4 geometry engine, sample pixels from a mask and let $p_i$ be normalized row/column coordinates and $v_i$ normalized RGB values. The affinity is

$$K_{ij}=\exp\left(-\frac{\|p_i-p_j\|_2^2}{2\sigma_g^2}-\frac{\|v_i-v_j\|_2^2}{2\sigma_s^2}\right),$$

with $\sigma_g=0.18$ and $\sigma_s=0.25$. Sampling uses up to 16 and 32 pixels, with seeds 7 and 19 for each size (without replacement). Each matrix produces six summaries: its mean, the 25th, 50th and 75th percentiles of weighted degrees $d_i=n^{-1}\sum_jK_{ij}$, the degree standard deviation, and triangle density

$$t(K_3,W_K)=\frac{\operatorname{tr}(K^3)}{n^3}.$$

The mean and standard deviation of these six summaries across the four samples give the 12-dimensional signature $g(M)$. Its pairwise comparison is

$$\delta_g(A,B)=\frac{\|g(A)-g(B)\|_2}{\sqrt{12}},\qquad G_g(A,B)=e^{-\delta_g(A,B)/0.15}.$$

The summaries are insensitive to simultaneous permutation of sampled matrix rows and columns (with the same sample). They capture aspects of weighted relational structure rather than only area. They are not a complete graphon invariant, a cut-distance estimator or a convergence test. The finite signatures can vary with sampling, scale, color and normalization. The active M4 combined mode combines descriptor scores; it does not require persistent homology of the graphon itself. The reusable `region_graph` utility separately supports Rips persistence on kernel-row distances.

Sources: [`graphons.py`](../research_lab/tgfv/graphons.py), [`m4_image_fusion.py`](../research_lab/experiments/m4_image_fusion.py) (`graph_signature`), [`geometric_analysis.py`](../research_lab/experiments/geometric_analysis.py).

## 6. M4 geometric correspondence and selection

Let $\alpha,\beta\geq0$ denote the configurable TDA and graphon weights, with $\alpha+\beta\leq1$. For candidate pairs from distinct experts, the current engine first excludes pairs with containment below 0.20. It then defines

$$s(A,B)=0.65J(A,B)+0.35C(A,B),$$

$$a(A,B)=s(A,B)\big[(1-\alpha-\beta)+\alpha T_g(A,B)+\beta G_g(A,B)\big].$$

Edges above the configured affinity threshold (inclusive) are eligible. A maximum spanning forest is built by processing edges in decreasing affinity, joining distinct components. This is equivalent to following connected components of the restricted edge filtration with parameter $t=1-a$; accepted merge events are recorded at $1-a$. Transitive groups can contain pairs without a direct accepted edge, so chaining is flagged rather than treated as proof of identity.

SAM3 and YOLOE proposals determine the primary forest. Mask2Former components are attached as auxiliary evidence and cannot bridge primary groups. Unattached components may become uncertain proposals according to the containment rule. Within each group, candidate masks include per-expert unions, their overall union/intersection, eligible auxiliary masks and foreground-clipped candidates. Empty candidates are discarded.

Let $T(M)$ and $G(M)$ be the mean geometric similarities $T_g$ and $G_g$ to the group reference masks, and let $F(M)=|M|^{-1}\sum_{x\in M}f(x)$. The selection score is

$$S_g(M)=(1-\rho)\big[(1-\alpha-\beta)A(M)+\alpha T(M)+\beta G(M)\big]+\rho F(M),$$

where $\rho=0.15$ when the Mask2Former field is present and $\rho=0$ otherwise. The engine maximizes this score among candidates and resolves numerical ties using foreground support and agreement. At $\alpha=\beta=0$, the full-expert baseline becomes $0.85A+0.15F$; without foreground evidence it reduces to $A$.

These parameters are manually specified, not optimized from a training dataset. Region counts and identities may change with the correspondence weights. Independent variants must therefore be compared by spatial matching rather than merely by region ID.

Sources: [`region_correspondence.py`](../research_lab/experiments/region_correspondence.py), [`m4_image_fusion.py`](../research_lab/experiments/m4_image_fusion.py) (`nodes_from`, `geometry`).

## 7. Semantic representation and persistence

SigLIP2 supplies image and text embeddings. For nonzero embeddings the engine uses L2 normalization (with a small norm floor), so cosine similarity equals the inner product of unit vectors. Their Euclidean chord distance satisfies

$$d(z,t)=\|\hat z-\hat t\|_2=\sqrt{2-2\langle\hat z,\hat t\rangle}.$$

The implementation computes Euclidean distances directly in the normalized embedding space, not on a PCA visualization. M4 aggregates evidence from cropped and isolated regional views; the standalone diagnostic may also inspect contextual and global views. Texts are grouped into candidate food prompt families.

The Vietoris–Rips filtration on a finite metric space includes a simplex whenever all its pairwise distances are at most the scale $r$. Rips diagrams in dimensions 0 and 1 capture connectivity and loops in these finite point sets. The complete view-plus-prompt $H_0$ diagram is obtained by Kruskal merges. For an image embedding $z$ and a family $P_c=\{t_1,\ldots,t_n\}$, the engine computes minimax connectivity within the family plus the image:

$$m_j=\min_{\pi:z\leadsto t_j}\max_{(u,v)\in\pi}d(u,v).$$

With sorted minimax distances $m_{(1)}\leq\cdots\leq m_{(n)}$, the descriptors are first connection $m_{(1)}$, majority connection $m_{(\lceil 2n/3\rceil)}$, and full connection $m_{(n)}$. It also compares finite $H_1$ diagrams of the image-plus-family and text-only family, yielding $\Delta_1$. These quantities describe how an image embedding integrates into the family, but proximity does not prove the label is correct.

The raw semantic TDA ranking signal used by M4, after averaging each descriptor across the selected regional views, is

$$T_c^{\rm raw}=-\overline{m_{(\lceil 2n/3\rceil)}}-0.25\overline{m_{(n)}}-0.10\overline{\Delta_1}.$$

Sources: [`persistent_homology_analysis.py`](../research_lab/experiments/persistent_homology_analysis.py), [`semantic_analysis.py`](../research_lab/experiments/semantic_analysis.py), [`siglip_prompts_and_views.py`](../research_lab/experiments/siglip_prompts_and_views.py).

## 8. Semantic graphons

For a particular regional view, construct a shared set of nodes consisting of the normalized image embedding and all candidate text embeddings. From the distance matrix $D$ form the symmetric kernel

$$K_{ij}=\exp(-D_{ij}^2/(2\cdot0.6^2)).$$

The distance between kernel rows is

$$R_{ij}=\frac{\|K_{i,:}-K_{j,:}\|_2}{\sqrt N},$$

where $N$ is the total number of nodes. For the equal-interval step representation, this is the $L^2$ distance between the corresponding kernel sections. It is a pseudometric on node indices in general, because different nodes can have identical rows. Comparing sections captures similarities in relationships to the same candidate domain, not merely direct image–text similarity.

For candidate family $c$, the raw ranking signal is the negative mean of the image-to-family row distances, averaged across regional views:

$$G_c^{\rm raw}=-\operatorname{mean}_{\text{views}}\left(\frac1{|P_c|}\sum_{j\in P_c}R_{0j}\right).$$

Changing the prompt bank changes the shared domain, so these scores should be compared under a controlled vocabulary. This construction is finite; it is not a theorem about a limiting graphon for a food class.

Sources: [`graphons.py`](../research_lab/tgfv/graphons.py) (`neighborhood`), [`semantic_analysis.py`](../research_lab/experiments/semantic_analysis.py), [`m4_image_fusion.py`](../research_lab/experiments/m4_image_fusion.py) (`semantic_rows`).

## 9. M4 semantic selection

The regional cosine signal is the mean normalized image–text inner product over the prompt family and the selected views. The three signals (cosine, raw TDA and raw graphon ranking) are independently min–max normalized over the candidate labels for the same region:

$$N(v_c)=\frac{v_c-\min_j v_j}{\max_j v_j-\min_j v_j}.$$

If the range is at most $10^{-12}$, the implementation returns 0.5 for every candidate. Denote the normalized signals by $C_c,T_c,G_c$. Qwen contributes a vote $Q_c$ of 1 for its primary label, 0.4 for an alternative, and 0 otherwise. The segmenter vote $V_c$ is the fraction of represented labeling expert blocks containing that class (zero if none); Mask2Former supplies no semantic vote.

The full M4 semantic score is

$$S_s(c)=0.75\big[(1-\alpha-\beta)C_c+\alpha T_c+\beta G_c\big]+0.15Q_c+0.10V_c.$$

The baseline is $0.75C_c+0.15Q_c+0.10V_c$. The highest-scoring class is selected, and its margin over the next class is retained. Review is flagged for small margins (below 0.05), chains, geometric ties, single-expert groups, disagreement with Qwen or overlapping output masks. Full M4 can still assign a label when evidence is weak; review flags are therefore important.

The normalization is relative to the candidate list: a score near 1 does not imply high absolute confidence. Scores are not probabilities and need not sum to one over classes. No parameter is updated by backpropagation or by saving annotations.

Source: [`m4_image_fusion.py`](../research_lab/experiments/m4_image_fusion.py) (`relative`, `semantic_rows`, `stage_final`).

## 10. Current heuristic configuration and evaluation

The audited full M4 defaults include $\alpha=0.20$, $\beta=0.15$, correspondence threshold 0.30, geometric resolution 40, minimum region area 20 pixels, SAM3 confidence 0.25, YOLOE confidence 0.05, global SigLIP top-k 8 and a maximum of 16 discovered concepts. Prompt-free YOLOE is disabled by default. These are configurable research settings, not optimal or validated constants.

The ablation engine compares baseline, TDA-only, graphons-only and combined descriptor weights. The geometry comparisons reuse upstream neural proposals but can change grouping. The semantic comparisons hold masks, candidate vocabulary and embeddings fixed and reweight evidence. Expert-subset comparisons condition on these shared inputs; they are not independent end-to-end rediscovery experiments. Some baseline runs still compute descriptors for reuse, so these are not pure runtime savings benchmarks.

Ablation differences indicate sensitivity to the added information, not necessarily improvement. Evaluation against completed, independently reviewed Annotation Studio revisions with identical image pixels can measure union IoU/Dice, boundary F1, Hausdorff distance, semantic mIoU when labels exist, one-to-one region matches and matched-label accuracy. Current evaluation is per image, not a validated independent dataset benchmark. See [Evidence and ablations](EVIDENCE_AND_ABLATIONS.md) and [Validation](VALIDATION.md).

Source: [`fusion_experiments.py`](../research_lab/experiments/fusion_experiments.py), [`evidence_evaluation.py`](../research_lab/experiments/evidence_evaluation.py).

## 11. Research boundaries and next steps

The present system combines existing pretrained experts through explicit, inspectable heuristic scores. It does not train a fusion network; annotations are stored as future supervised evidence. A future study should hold out independent images, control prompt and threshold selection, compare matched baselines, quantify uncertainty and estimate the contribution of each descriptor on the same reference data. Graph-limit convergence, learned semantic ontologies, calibrated fusion and physical mass/volume estimation would require separate definitions, assumptions and experiments. They are not results of the current implementation.

The mathematical purpose is to investigate whether geometric topology and relational semantic structure contribute useful information beyond conventional overlap and similarity. This distinction between implemented computation and proposed scientific contribution is essential for interpreting TopoGraph.
