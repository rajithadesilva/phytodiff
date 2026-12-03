# Model contracts

Shared data and model types live in `tomato_recon.data.schemas`.

## `PlantSample`

- Point tensors: `xyz/rgb/normals [N,3]`, `semantic/instance/point_valid [N]`.
- Fixed skeleton tensors: `node_xyz/parent_flow [K,3]`, `node_valid/parent_index/organ_type/topology_role/visibility [K]`.
- Optional typed `PlantGraph` and `ParametricPlant`, plus inverse transform, hashes, traits, and provenance in metadata.

## `EncoderOutput`

The backbone returns per-input-point features, optional multiscale feature maps, and a global feature. `PointEncoder` adds semantic, skeleton, centreline-offset, and junction heads. Optional backbone packages are imported only after selection.

## `PlantGraph`

JSON schema 1.0 records Z-up/metres, one root, typed/role/visibility/confidence nodes, parent/child typed edges, organs, traits, post-processing corrections, and provenance. `validate()` enforces unique IDs, one parent per non-root, connectivity, and acyclicity. The graph is not restricted to binary branching or an L-system.

## Parametric and geometry contracts

`OrganParameters` contains attachment transform, spline controls, taper radii, leaf width/bend coefficients, optional fruit radii, confidence, visibility, and source nodes. `PlantGeometry` contains one or more validated triangle meshes plus optional skeleton edges and visibility weights. Geometry construction stays in PyTorch; USD authoring consumes detached values.

## Stage 2 EA-SLF

### Structural autoencoder

`Skeleton` contains only node coordinates, validity, parent slot indices, and
optional anatomical targets. Parent indices are in padded tensor slot space,
with `-1` marking the root. The geometry input uses the processed Z-up frame and
metre units. The encoder uses directed parent, child, and sibling attention
biases and root-relative location, depth, and child degree. Learned queries
cross-attend to valid nodes and produce `Z_gt [B,M,D]`. Enabling the optional
global query appends a learned slot conditioned on a masked mean of the encoder
tokens. Slot identities initialise
the observation predictor; anatomical interpretation of slots is a research
question.

The decoder takes a latent tensor and uses learned node queries to predict
`xyz [B,K,3]`, existence and root logits `[B,K]`, and parent scores
`[B,K,K]` indexed by child and then parent. It can also predict junction,
organ, and topology-role labels. Parent scores combine a pair of decoded node
embeddings and the relative geometry. Hungarian alignment minimises node
distance plus optional root and junction costs. Matched proposals and valid
target nodes enter symmetric squared Chamfer and coordinate regression.
Existence and soft cardinality supervise all proposals. Root, parent, and
edge-vector losses use matched slots, with root excluded from parent and edge
supervision. There is no curvature or branch-straightness loss.

### Conditional latent predictor and flow

`Observation` carries only point coordinates, RGB, normals, and a point mask.
Stage 1 provides the registered backbone's per-point and global features.
Cross-attention reads valid point tokens and the optional global token. The
teacher encoder is used for training targets and held-out calibration. The
frozen decoder remains differentiable with respect to the predictor or flow
endpoint. Target-free inference restores the decoder, predictor, and any source
and flow modules it needs.

With optional training-only latent normalisation, all objectives and ODE states
use the normalised space. The decoder receives latents converted back to its
training scale. Phase B minimises weighted MSE to the teacher and weighted
decoded graph loss. The uncertainty head predicts a bounded positive
`sigma [B,M,1]` by default or `[B,M,D]` per channel. Calibration minimises
`mean(0.5 * ((Z_gt - mu) / sigma)^2 + log(sigma))` plus a configurable
squared deviation of log sigma from its initial value.

The source is `Z_0 = mu + sigma * epsilon` with standard normal `epsilon`.
Gaussian flow uses zero mean and unit scale, fixed-variance flow uses the
predicted mean and a constant scale, and adaptive flow predicts both. For
uniform `t` in `[0,1]`, the flow takes
`Z_t = (1 - t) * Z_0 + t * Z_gt` and learns the velocity
`Z_gt - Z_0` under MSE. Its Transformer receives the state, source parameters,
point tokens, and a combined timestep and global-feature conditioning signal.

The auxiliary objectives use the differentiable endpoint estimate
`Z_hat = Z_t + (1 - t) * V_pred`. Graph supervision uses the Phase A losses.
Preservation penalises `mean((1 + sigma)^(-p) * (Z_hat - mu)^2)` for positive
configurable `p`. Confidence weights and the reference mean are detached in
this term. Observation consistency uses Stage 1 skeleton probabilities and
offset-corrected centreline candidates. It measures robust, one-sided distance
from candidates to selected decoded segments. The probability and segment
selection are held fixed for that gradient, which updates segment geometry.
The term imposes no observation coverage requirement on hidden branches.
Improved calibration, preservation of observed structure, and accurate
recovery of hidden branches are hypotheses to test.

### Decoding and metrics

Existence probabilities select nodes. If none passes the threshold, the
highest-scoring slot supplies one node. The highest retained root logit fixes
the root. Independent highest-scoring parents define raw connectivity. The
maximum-spanning arborescence for the chosen root gives the validated
`PlantGraph`. Exports retain raw parents, the number of repairs, and existence
fallbacks. Root and parent comparison use geometry-based matching and therefore
allow a permutation of prediction slots. Inference and exports use processed
coordinates. Processed-view exports include the available inverse transform.
