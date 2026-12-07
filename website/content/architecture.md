The five operators share a coordinate-query decoder pattern. The condition encoder depends on whether the input is a field on a fixed grid or a domain with sample-dependent geometry.

<figure class="architecture-figure">
  <a href="assets/architecture.svg"><img src="assets/architecture.png" width="2125" height="621" alt="Spatial layers update a coordinate state using patch tokens or the mean of boundary and bulk attention outputs. The final state and time determine the field. A time JVP and a nonlocal stencil supply its PDE derivatives."></a>
  <figcaption>Coordinate features initialize <i>h</i><sub>0</sub>. Read the successive layer outputs down the right side of the spatial decoder. The final state enters the time decoder. <a href="assets/architecture.pdf">Paper figure (PDF)</a> · <a href="assets/architecture.svg">Zoomable SVG</a>.</figcaption>
</figure>

## Layer counts by case

| Cases | Condition encoder | Spatial layers \(N_c\) |
| --- | --- | ---: |
| Melting, Electropolish | Patch self-attention, \(N_s=2\) | 1 |
| Spinodal | Boundary and bulk MLPs, \(N_p=1\) each | 4 |
| Channel, Ceramic | Boundary and bulk MLPs, \(N_p=1\) each | 2 |

All five time decoders use one hidden layer in the time MLP (\(N_m=1\)) and three FiLM layers (\(N_t=3\)).

## Encoding fixed domains

Melting conditions on a \(32^3\) initial phase volume. A nonoverlapping \(4^3\) patch yields one token, giving \(8^3=512\) tokens. Electropolish uses \(4\times8\) patches of a \(32\times64\) image, giving \(8\times8=64\) tokens. Project flattened patches into the model width, retain patch positions, and mix tokens with self-attention. Both selected models use two condition blocks and four heads.

## Encoding irregular domains

The spinodal, channel and particle cases each use two streams. The boundary stream contains coordinates, normals and boundary type. The domain stream contains coordinates and a prescribed initial field. Boundary arc lengths and domain areas serve as quadrature measures. Invalid or padded entries carry zero measure and are masked in the fixed-shape payloads.

Each stream has its own MLP lift. It maps each point's position embedding and other features to one token independently. The encoder returns the two token arrays and their measures. Geometry parameters generate the physical point sets and known inputs used by these lifts.

## Queries and time

Both geometry routes normalize the query coordinates componentwise by the configured length scales, \(\xi_i=x_i/L_i\). With the model’s fixed random frequency matrix \(B\), the spatial input contains \(\xi\), \(\sin(\pi\xi B)\) and \(\cos(\pi\xi B)\). A learned linear projection initializes \(h_0(x)\). The patch model uses \(h_0(x)\) to query the patch tokens once and sends the updated state \(h_1(x)\) to the time decoder.

The point model also starts from \(h_0(x)\). In spatial layer \(k\), a single projection of the layer-normalized state \(h_{k-1}(x)\) supplies the query for both boundary and bulk tokens. Each stream has its own context normalization, key and value projections, and quadrature weights. The layer projects the mean of the two messages and applies its residual updates to produce \(h_k(x)\). The next layer reads the same tokens with its own parameters and \(h_k(x)\) as its input. After \(N_c\) layers (configured by `condition_depth`), the time decoder receives \(h_{N_c}(x)\).

### Quadrature-weighted attention

For one head and one stream, let \(\kappa(\mathbf q,\mathbf k_j)\) be the dot product of the projected query and key after softmax over their feature dimensions. The head computes

$$
\mathcal A(\mathbf q)=
\frac{\displaystyle\sum_j m_j\,\kappa(\mathbf q,\mathbf k_j)\,\mathbf v_j}
     {\displaystyle\sum_j m_j\,\kappa(\mathbf q,\mathbf k_j)} .
$$

The fixed measure \(m_j\) represents the arc length or area assigned to the source point. At equal learned similarity, a point representing twice the measure contributes twice as much before normalization. A padded point has zero measure. Boundary and domain messages are normalized separately and then averaged in each block. The implementation contracts the weighted key–value moments before applying the query.

### Temporal decoding

Fixed domains can share a physical query set across conditions. Different geometries have their own coordinates. For a given condition and spatial query set, the same prepared features initialize the decoder at every sampled time. The decoder takes a scalar time \(t\). For a single normalized time coordinate \(s=s(t)\), the feature vector contains \(s\) and the pairs \(\sin(\pi f_j s),\cos(\pi f_j s)\) at each configured frequency \(f_j\). The selected Channel model keeps the linear time scalar and uses both linear and logarithmic time coordinates for its Fourier pairs. The time MLP maps these features to separate scale and shift vectors \((\boldsymbol\gamma_\ell(t),\boldsymbol\beta_\ell(t))\) for each of the \(N_t\) hidden layers. All spatial queries at the same time share these vectors.

$$
\mathbf z_\ell
=\operatorname{GELU}\!\left[
   \bigl(1+\boldsymbol\gamma_\ell(t)\bigr)\odot
   \bigl(W_\ell\mathbf z_{\ell-1}+\mathbf b_\ell\bigr)
   +\boldsymbol\beta_\ell(t)\right],\qquad \ell=1,\ldots,N_t.
$$

The linear output head reads \(\mathbf z_{N_t}\), and each case applies its physical output map. A time JVP through that map differentiates the resulting physical fields. Known fields can also appear in a hard lift, as with melting's initial signed distance. That use is distinct from query-local conditioning features in the learned attention path.

<span id="reading-the-training-panels"></span>

## Physics training

Geometry workers build the mesh, quadrature and spatial operator for each
rolling input. Fixed-domain cases reuse the operator across initial fields.
When a case samples a core of residual points, its halo supplies all the
neighbors those points require.

Nonlocal stencils evaluate spatial derivatives of the predicted fields.
Time derivatives use a JVP through the physical output map. For the channel,
the regional graph evaluates scalar diffusion, moment-corrected stencils evaluate
spatial gradients and an AD curl recovers velocity from the predicted streamfunction. The physics loss is differentiated
with respect to the network parameters.

Each case selects its residual scaling, loss weights and optimizer. The
Ceramic corrosion experiments with rolling geometries use adaptive causal
weights on the phase and concentration PDE losses in the temporal-architecture
comparison. The initial and reservoir conditions retain their own loss
terms. The [Ceramic comparison](particle-corrosion.html#time-film-versus-joint-query)
and [training chapter](training.html#balancing-and-preconditioning) give the
settings for each study.

## Source implementations

Read the [point conditional implementation](https://github.com/NanxiiChen/nonlocal-pino/blob/main/src/nonlocal_pinn/nn/point_conditional.py) for the geometry encoder and see the [melting case](ice-melting.html) and [electropolish case](electropolish.html) for the patch configurations. [Training and validation](training.html) describes how the inputs are assembled and sampled.
