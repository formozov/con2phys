# Q14: In which brain area is modularity lowest?

Primary: the entire acquisition, including all trials and intertrial periods. One positive-weight STTC neuron network per area/mouse/half-window. No diagonal edges; negative STTC is set to zero. Louvain is repeated and its highest Q retained at fixed resolution. The graph describes positive functional associations, not anatomical connections.

## Full-recording area ranking

| STTC half-window (ms) | Area with lowest mean Q | Mean Q in areas 1 / 2 / 3 | Paired mice |
|---|---|---|---|
| 5 | 2 | 0.2095 / 0.1931 / 0.2208 | 18 |
| 10 | 2 | 0.1828 / 0.1663 / 0.1981 | 18 |
| 20 | 2 | 0.1616 / 0.1562 / 0.1892 | 18 |
| 50 | 1 | 0.1371 / 0.1592 / 0.2061 | 18 |
| 100 | 1 | 0.1295 / 0.1629 / 0.2344 | 18 |

Lowest mean is a descriptive ranking. Evidence for an area difference is assessed with paired differences, their mouse-bootstrap confidence intervals, and exact two-sided sign-flip tests. These tests assume independent mice and a symmetric difference distribution under the null. Holm correction covers all three area contrasts across all five half-windows within each condition/variant. Bootstrap intervals are pointwise, not simultaneous.

## Sensitivity analyses

- Matched neurons: use each mouse/condition's smallest active area count; average random-subset Q before inference. Counts vary between mice. Any undefined subset makes that mouse-area score undefined. Small populations can have unstable modularity.
- Fixed density: keep the strongest positive weights up to 20% of possible edges (integer rounding; actual density exported). A timescale is unavailable for all three areas of a mouse if any area lacks enough positive edges. This control uses all active neurons, so it does not simultaneously match neuron counts.
- Intertrial-only: complement of the union of [trial_start, trial_end), including time before the first trial and after the last. No trial duration or behavioral-label selection. Coincidences and tiled coverage never cross excluded trials. Aggregate coincidence counts and covered durations before normalization. This sensitivity uses a different behavioral-state mixture and is not automatically spontaneous activity.
- Every comparison uses complete three-area mouse pairs. Cohort IDs, undefined networks, edge density, active/silent units, retained intervals, and optimizer variability are exported.

## Interpretation limits

Full-recording STTC includes task-locked activity and slow shared modulation. Its chance-coverage correction does not remove common inputs or establish direct coupling. STTC half-windows are not Pearson bin widths. Larger half-windows may approach coverage saturation. Q values depend on graph construction, neuron sampling, resolution and timescale. No randomized-network significance test is performed; optimized Q alone does not establish community structure beyond chance. Algorithm seeds and neuron subsets are technical repetitions, not additional mice.

Observation bounds normally use 0 to LFP samples / fs. If spikes fall outside that extent, keep every spike by extending to the observed spike extent, explicitly flag the bounds as estimated, and repeat full-recording inference excluding those mice (full_recording_verified_bounds). Estimated endpoints cannot recover unknown silent time beyond the observed spike span. Settings.bounds_overrides accepts verified (mouse, start, stop) tuples when acquisition metadata is available. No acquisition artifacts are silently removed. Areas retain anonymous labels 1/2/3.

Sources: [Cutts & Eglen, 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4205553/); [NetworkX Louvain](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.louvain.louvain_communities.html).

## Computed conclusion

**No single area has the lowest mean modularity at every tested timescale.** Area 1 is lowest at dt = 50, 100 ms; Area 2 is lowest at dt = 5, 10, 20 ms. These are descriptive mean rankings. A unique lowest area requires support from paired contrasts against both other areas and stability across graph and sampling choices. Corrected primary contrasts below 0.05: Area 1 < Area 3 at dt = 100 ms (Holm p = 0.01865).
