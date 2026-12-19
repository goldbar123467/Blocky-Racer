# Track design research: how to get real variety

Status: research note, 2026-12-19. Sources are linked inline. Where a sentence is my own judgement, or a number is my estimate, it is marked **(judgement)** or **(estimate)**. Unit: **W** = one road width. Radii are centreline radii.

## 0. Why the current generator looks the same every time

`engine/track_ref.py` builds the loop as a radius function r(θ) = 1 + Σ a_k cos(kθ + φ_k) over 8 harmonics whose amplitudes fall off as k^-0.75, then adds a smooth warp. Two properties of that method cause the sameness in `out/tracks/sheet.png`:

1. **Curvature is band-limited and spread out.** A real circuit's curvature κ(s) is *sparse*: zero on the straights, with short sharp pulses at the corners. A sum of 8 smooth harmonics cannot be exactly zero over an interval, and it cannot concentrate its turning into a short corner. So every track is "always turning a little": no straights, no hairpins, no chicanes.
2. **r(θ) can only make star-shaped curves.** Every ray from the centre crosses the loop once. Paperclips, switchbacks, deep notches and dog-bones are not star-shaped, so this family cannot produce them. The warp barely changes that.

The evolutionary TORCS work had the same problem. Its polar control-point encoding (r, θ, slope per point, joined by Béziers) produces the same blob family; see the population screenshot in [Cardamone, Loiacono & Lanzi, GECCO 2011](https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p395.pdf). The fix is to **generate in the curvature or piece domain, not the radius domain**: decide how much each corner turns, and leave everything else exactly straight.

## 1. What makes a circuit good and distinct

**The overtaking formula.** Hermann Tilke, in interview coverage, describes the simplest recipe as a long straight followed by a tight corner, which creates a long braking zone where a faster car can pass. He calls long straights his firm's only design "stamp", and says they mix very fast corners with corners that suit overtaking ([Auto Express](https://www.autoexpress.co.uk/features/355705/tilke-racetracks-how-design-circuit), [Porsche](https://www.porsche.com/stories/design/hermann-tilke-how-to-design-a-racetrack); I worked from search summaries of these and did not read the full text). The well-known criticism is that applying the recipe mechanically makes tracks "carbon copies" of each other, which is exactly our failure in a different form. So the recipe should be applied once per lap, at one chosen place, not everywhere.

**Arcade rules** (Luke McMillan, [A Rational Approach to Racing Game Track Design](https://gamedeveloper.com/design/a-rational-approach-to-racing-game-track-design)):
- Every corner has an entry, a clipping point and an exit. A corner gets harder as the angle between those three points gets more acute or the distance between them shrinks.
- A wider road makes corners easier. He suggests each lane be about 1.6 car widths.
- Arcade corners should be on-camber. Avoid rapid height changes, but use crests to create "vista" moments.
- Put easier corners before tight ones. Progressively tightening corners help players find the entry.
- Straights act as "punctuation" that makes a circuit memorable.
- Arcade speed should vary within about ±30%, much narrower than a simulation.

**Pacing:** give the driver space to recover between hard sections ([34BigThings](https://34bigthings.com/a-word-on-racetrack-design/)). Sharp or banked turns, path splits and rhythm are what players remember ([Magnopus](https://www.magnopus.com/blog/the-art-of-designing-a-memorable-race-track)).

**Kart circuits (CIK-FIA licence criteria)** ([Appendix 13](https://www.fiakarting.com/sites/default/files/2025-11/Appendix%2013%20-%20Licence%20Criteria.pdf); taken from search snippets, so check the PDF):

| Grade | Minimum lap | Width | Starting straight | Longest straight |
|---|---|---|---|---|
| 1 | 1100 m | 8 m | 120–200 m | ≤ 200 m |
| 3 | 800 m | 6 m | 100–170 m | ≤ 150 m |

In road widths that is **a lap of about 130–140 W and a main straight of 15–25 W**. The starting straight is at least as wide as the track, and wider on lower grades. For F1-grade circuits, the start line should preferably be ≥ 250 m from the first corner ([Autosport on FIA grades](https://www.autosport.com/f1/news/fia-track-grades-requirements-possible-tracks/6508329/)).

**Principles adopted for this project (judgement):**
1. One dominant straight per lap, ending in the heaviest braking corner on the track.
2. Fast and slow sections alternate. Never put three elements of the same class in a row.
3. At least one linked combination (esses, chicane or double apex) where the line through the first corner sets up the second.
4. Exactly one *signature* element per track: carousel, switchback pair, long esses, dog-bone waist, or banked oval turn.
5. Both turning directions appear. Real circuits are not 100% one direction.
6. Elevation follows the layout: climb into a hairpin, crest before a braking zone, descend through esses. It should not be random terrain.

## 2. Element taxonomy with geometric signatures

All values are **(judgement)**, informed by the sources above and real circuit geometry. R is the centreline radius. Δθ is the net heading change.

| Element | Δθ | R (in W) | Arc length (in W) | Signature in κ(s) | Usual context |
|---|---|---|---|---|---|
| Straight | 0 | ∞ | 3–25 | κ≈0 | Main straight 8–25 W; links 3–8 W |
| Kink | 5–30° | 6–20 | 1–4 | Small, low pulse | Inside a straight; taken flat out |
| Sweeper | 30–120° | 4–10 | 3–12 | Wide, low plateau | After a straight or between fast sections; few speed loss |
| Constant-radius corner | 45–150° | 1.5–4 | 2–8 | Flat plateau | Generic medium corner |
| 90° square corner | 80–100° | 1.0–2.0 | 1.5–3 | Short, high plateau | Street layouts, in chains with straights 4–12 W |
| Hairpin | 150–200° | 0.7–1.5 (inner edge ≥ 0.2 W) | 2.5–5 | Tall narrow pulse | After the longest straight, then a straight for the exit |
| Chicane | Net ≈0 (2–3 turns of 30–70° each) | 1–2.5 | 3–6 | +,− (or +,−,+) pulses with no gap | Placed on a straight to cut speed |
| Esses | Net small (3–5 alternating turns of 30–90°) | 2–6 | 6–15 | Alternating pulses, gaps < 1 W | Flowing section, often downhill |
| Double apex | 120–200° | Two arcs of 1.5–3, with a 1–3 W section at 30–50% κ between | 5–10 | Two humps of the same sign | Replaces a hairpin; needs the line to be right |
| Decreasing radius | 90–180° | 4 W ramping to 1.5 W | 4–8 | Rising ramp (clothoid) | Trap after a fast entry |
| Increasing radius | 90–180° | 1.5 W ramping to 4 W | 4–8 | Falling ramp | Opens onto a straight; rewards an early throttle |
| Carousel / long loop | 180–300° | 3–6 | 10–25 | Long, low, flat plateau | Signature element; outer part of the lap |
| Switchback pair | +180°, then −180° | 0.8–1.5 each | 10–16 including the link | Two tall pulses of opposite sign, with a 3–6 W link | Z shape. The legs run parallel, so the clearance rule applies |

**Detection rule** for scoring: smooth κ over about 0.5 W. A run of same-sign |κ| > κ_corner (≈ 1/(8 W)) is a corner. Classify it by its integrated Δθ, its peak radius, and the shape of the κ profile (plateau, ramp or two humps). Classify opposite-sign runs separated by less than 1 W as a chicane (2–3 runs) or esses (≥ 3 runs).

## 3. Layout archetypes

Corner counts and straight fractions are **(estimate)**, sized to a lap of about 100–150 W (see §6).

| Archetype | Macro shape | Corners per lap | Straight fraction | Notes |
|---|---|---|---|---|
| Oval | Two straights, two 180° ends with R 3–6 W | 2 (4 if each end is split) | 55–70% | Too simple alone. Useful as a base for variants |
| Tri-oval | Three turns, one front stretch with a kink | 3–4 | 50–60% | |
| Roval | Oval plus an infield section | 5–9 | 40–50% | One or two chicanes, one on the "banking" |
| Paperclip | Two long parallel straights, a hairpin at each end | 2–4 | 70–80% | Pure braking-zone racing. Add a chicane for variety |
| Stadium kart | Compact back-and-forth legs | 10–16 | 25–40% | Short links of 3–6 W, many hairpins and 90°s, parallel legs separated by walls |
| Dog-bone ("figure eight" without a crossing) | Two lobes joined by a pinched waist | 6–10 | 35–50% | See below |
| Technical infield + fast outer | Half the lap is one long sweeping arc or carousel plus a straight; the other half is dense | 6–10 | 35–45% | Clear "two halves" identity |
| Street (point and squirt) | Rectilinear: 90° corners, headings on multiples of 90° (sometimes 45°) | 8–14 | 45–60% | Looks very natural on a tile grid |
| Flowing road course | Few straights, sweepers and esses with R 2–8 W | 8–14 | 20–35% | Highest mean speed |

**Faking a figure of eight without a crossing.** A simple closed curve always has a total turning of ±360°, so a true figure of eight (total turning 0) needs a crossing, which means a bridge. A single-layer tile grid cannot represent a bridge. Designers fake the look in two ways (judgement):
1. **Dog-bone:** the two lobes nearly touch at a waist, with a shared wall between them. The road passes the waist twice.
2. **Reversed lobe:** one lobe is driven against the main direction, through a switchback at the waist. For example, one lobe turns +450° and the other −90°. Half the lap is then dominated by left turns and the other half by right turns, which is how a figure of eight feels to drive.

Both shapes come out of the skeleton methods below: a rectangle with two opposite notches gives the first, and a reflex switchback at the waist gives the second.

## 4. Generation methods compared

| Method | How it works | Variety | Failure modes | Fit for a fixed-loop GPU kernel |
|---|---|---|---|---|
| **Radial Fourier + warp** (current) | Harmonics of r(θ) | Wobble only | Blobby; star-shaped only; no straights | Excellent, but the output is the problem |
| **Random points + convex hull + midpoint displacement + spline** ([Maciel, Game Developer](https://gamedeveloper.com/programming/generating-procedural-racetracks)) | Hull of random points, displace edge midpoints, push close points apart, fit a Catmull-Rom spline | Mostly convex shapes with dents | Cusps where hull vertices bunch up (the article says so); blobby because the spline smooths every corner; straights only by accident | Hull plus fixed iterations is feasible, but variety is weak |
| **Constrained control-point splines** ([Togelius et al. 2007](https://web-archive.southampton.ac.uk/cogprints.org/5573/); Cardamone et al. 2011, above) | Control points (polar r, θ, tangent) joined by Béziers; special heuristics to close the loop | Medium | Blobs; self-intersection needs rejection | OK |
| **Piece / turtle grammar** (TORCS's own format: straights plus arcs with start and end radius, per Cardamone et al.) | A sequence of pieces walked like a turtle | High: corners are explicit | Closure (position and heading), self-intersection on random walks | Excellent, *if closure is solved in closed form* (§5) |
| **Clothoid transitions** ([Euler spiral](https://en.wikipedia.org/wiki/Euler_spiral); [McCrae & Singh, clothoid splines](https://www.dgp.toronto.edu/~karan/papers/sbim2008mccrae.pdf)) | Curvature changes linearly with arc length between pieces; the standard for roads and railways | A modifier, not a generator. Gives decreasing and increasing radius corners naturally | Fresnel integrals: use a fixed-step quadrature | Excellent |
| **Graph / Voronoi / polyomino cycles** (MAP-Elites with Voronoi and convex-hull genotypes in a [Politecnico di Milano thesis](https://personalblog-9sl.pages.dev/qd_executive_summary.pdf), unverified) | Pick a connected, hole-free set of cells; the boundary of their union is a simple closed polygon | High at the macro level (non-convex, notches, dog-bones) | Cells touching only at a corner pinch the loop: forbid them | Good. Fixed growth steps with bounded retries |
| **Search-based / evolutionary** ([Loiacono, Cardamone & Lanzi, IEEE TCIAIG 2011](https://re.public.polimi.it/handle/11311/609167); [PCG through Quality Diversity](https://arxiv.org/abs/1907.04053)) | A GA over a track encoding. Fitness = entropy of the curvature and speed profiles; diversity across the population | As good as the encoding allows | Slow; the search inherits the encoding's look | Not per seed. Use it *offline* to tune generator constants |
| **Learned generative models** | GANs, VAEs or diffusion trained on real centrelines | Unproven: I found no peer-reviewed circuit generator. A [hobby GAN on F1Tenth tracks](https://www.hackster.io/jesse-brockmann/track-generation-via-generative-ai-30c40b) reported weak output | Data is tiny (~20–80 real circuits: [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database), [82 circuits in arXiv 2102.02315](https://arxiv.org/abs/2102.02315)) | Not needed. Distil the real data into small tables instead |
| **Fourier / elliptic shape descriptors fitted to real circuits** | Sample coefficients from a distribution fitted to real tracks | Better than random harmonics | Crisp corners need about 30 or more harmonics, which brings back self-intersection; still smooth everywhere | Fine, but only fixes the look partly (judgement) |
| **Wave-function collapse / tile pieces** | Local adjacency constraints between road tiles | Rectilinear street looks only | WFC cannot enforce "exactly one loop"; needs backtracking with variable run time | Poor |

**Conclusion (judgement):** the only approach that gives true straights, true hairpins and named corner combinations, and also runs as a fixed loop, is **explicit corners and straights with an analytic closure solve**. To keep it from wandering into self-intersection, drive it from a macro **skeleton** polygon that is simple by construction. Use evolutionary or quality-diversity search and the real-circuit data offline, to tune the tables the kernel uses.

## 5. Recommendation: skeleton → corners → linear closure → validate

### 5.1 The core trick: closure is a linear problem

Once every corner's turn angle is fixed, the loop's shape is **linear** in all straight lengths L_i and in each corner's uniform scale s_c. Scaling a corner (arc plus clothoids) by s_c scales its displacement vector by s_c. So the loop closes exactly when:

```
Σ_i L_i · u(θ_i) + Σ_c s_c · d_c + Σ_k D_k = 0        (2 equations)
```

Here u(θ_i) is the unit heading of straight i, d_c is the displacement of corner c at unit scale, and D_k are fixed decorations (chicanes and esses with zero net turn). Heading closure is exact by construction: rescale the free corner angles so that ΣΔθ = ±360°.

Solve with an **active-set projection**: pick the vector x = [L, s] closest to its targets x⁰ (weighted), subject to the 2 linear constraints and the box limits lo ≤ x ≤ hi.

- Each step solves one 2×2 system: x = x⁰ + W⁻¹Aᵀ(AW⁻¹Aᵀ)⁻¹(−Ax⁰).
- Clamp any value that left its box, freeze it, and repeat. Use a **fixed 6 iterations**.
- Including the corner scales s_c is what makes ovals and paperclips solvable. Their straights are antiparallel, so lengths alone cannot fix a sideways gap.
- If the residual after 6 iterations is above 0.01 W, the attempt fails.

### 5.2 Algorithm (one thread per track, all loops fixed)

Draws: `u(i, attempt)` from Philox as today, with fixed index blocks per stage (0–15 global, 16–143 skeleton, 144–399 corners, 400–527 decorations, 528+ annotation). This keeps stages independent, so changing one stage does not reshuffle the others.

**Stage 0: archetype and globals.** Draw the archetype from a weight table (initial proposal, to be tuned offline):

| Archetype | Weight |
|---|---|
| Street | 0.15 |
| Flowing road | 0.18 |
| Technical infield + fast outer | 0.14 |
| Stadium kart | 0.14 |
| Dog-bone / reversed lobe | 0.10 |
| Dog-leg / L polygon | 0.12 |
| Oval family (oval, tri-oval, roval, paperclip) | 0.17 |

Also draw: direction (clockwise or counter-clockwise), a mirror flag, and a 2-bit "signature" choice from the archetype's allowed list.

**Stage 1: skeleton (N_v ≤ 12 vertices, each with a turn φ_k and an edge length ℓ_k).** Three skeleton generators, chosen by archetype:
- **(a) Polyomino boundary** (street, stadium, dog-bone, L).
  - On a coarse grid of cells of size c (c ≥ W + 2T + 1 tile, so ≈ 7 tiles at W = 4), start from a 2×1 or 2×2 block and grow K = 3–9 cells.
  - Each growth step tries up to 8 random boundary cells. Reject a cell that would create a hole, or a cell that touches the shape only at a diagonal corner.
  - Trace the boundary: it is a simple rectilinear polygon by construction. Merge collinear edges.
  - Two same-sign 90° vertices less than 1.5 c apart become one 180° vertex (a hairpin). This is what produces stadium switchbacks.
  - A dog-bone is a rectangle plus two opposite notches at its middle.
- **(b) Jittered polygon** (flowing, technical + fast, dog-leg, tri-oval).
  - Draw N_v = 4–7 turns φ_k from the archetype's range (e.g. flowing: −60° to +150°). Allow 1–2 reflex (negative) vertices.
  - Shift the positive turns so that Σφ = 360°.
  - Draw edge lengths of 4–14 W. Make one edge 1.6–2.2× longer than the median: that edge becomes the main straight.
  - Check that the polygon is simple: test all edge pairs, at most 12² checks.
- **(c) Templates** (oval family). Fixed vertex lists with jittered radii and lengths. A roval adds a notch on one straight that becomes the infield.

For street and stadium skeletons, then perturb every heading by ±0–20° (zero-mean), so not every corner is exactly 90°. Use a smaller amplitude (±5°) for "street".

**Stage 2: corner realisation.** Each skeleton vertex becomes one corner complex. Its type is drawn from a table conditioned on |φ| and the archetype (an embedded table of about 8 archetypes × 4 angle bins × 12 types; ~1.5 KB as fp16):
- |φ| < 30° → kink.
- 30–120° → sweeper, constant-radius, 90° square, decreasing or increasing radius, or esses (esses only when the archetype allows them; the net angle goes to the middle turn).
- 120–200° → hairpin, double apex, or constant-radius.
- 200° or more → carousel.

Draw R within the type's range from §2 (in W units). Every corner is built as clothoid–arc–clothoid with transition length 0.5–1.5 W (hairpins 0.3 W). Integrate each corner at unit scale with a fixed 16-step midpoint rule, to get d_c and its tangent lengths.

Fixed rules:
- **Main braking corner:** the vertex at the end of the main straight is forced to hairpin, 90° square, or double apex.
- **Signature:** the signature element replaces the corner type at a vertex chosen by the archetype, e.g. the largest-|φ| vertex on the outer half for a carousel.
- **No repeats:** no three consecutive corners of the same class (fast / medium / slow). If the draw would make a third, redraw up to 3 times, then force a change.

**Stage 3: straight decorations.** Each non-main straight longer than 6 W may get one zero-net-turn decoration with archetype-dependent probability: chicane (+a, −a or +a, −2a, +a), kink pair, or esses run. The main straight gets nothing, or at most one kink.

**Stage 4: closure.** Set up x⁰ from the skeleton edge lengths minus the corner tangent lengths, and from s_c⁰ = 1. Set the boxes:
- straight lengths L_i ≥ 2 W;
- main straight ≥ 0.12 × target lap;
- s_c in [0.8, 1.4], with a floor at R_min / R_c.

Weights: the main straight and the non-decorated straights are cheap to change; corner scales are expensive. Run the 6-iteration projection from §5.1.

**Stage 5: sample the centreline.** Walk the pieces at equal arc length. Use M = 256 points (raise to 384 if the grid is 128). Curvature comes analytically from the piece definitions, with no finite differences, so `kappa`, hairpin counts and corner classes are exact.

**Stage 6: fit into the box.**
- Rotate the point set to 16 angles and keep the one with the smallest maximum extent.
- If that extent is larger than the usable box B, scale *straights only*: shrink all L_i by a common factor and re-run Stage 4 with the new targets. This keeps radii in W units honest.
- If L_i would fall below its minimum, the attempt fails.
- Centre the track, then apply a seeded offset within the remaining slack.

**Stage 7: self-clearance.** For all point pairs more than CLEAR_ARC apart along the lap, require a centreline distance of at least W + 2T + 0.5 tile. Allow W + T + 0.5 (one shared wall) where both points lie on hairpin legs or paperclip parallels. That is 256²/2 ≈ 33k distance checks per track; run a 64-point coarse pass first and stop early.
- On failure, go to the next attempt. Later attempts shrink skeleton lengths by 0.9^attempt and drop decorations.
- The last attempt (#7) is the archetype's base skeleton with no decorations. This should be valid by construction; assert it in the test suite over 10⁵ seeds.
- Target ≥ 90% acceptance on the first attempt.

**Stage 8: annotation.**
- **Start/finish line:** on the main straight, 30–40% of the way along it. The first corner (the heavy braking corner) is then 0.6–0.7 of the straight ahead, which mirrors the FIA preference for distance to turn 1.
- **Road width varies along the lap:** 1.15 W on the main straight and in its braking zone, 0.9 W through esses. Real kart rules make the starting straight at least as wide as the track (CIK table above). This costs nothing: `d < half_width(s)`.
- **Boost pads (1–3, scaling with lap length):**
  - first, on the exit of the slowest corner that leads onto a straight of 5 W or more, starting 1 W after the corner ends;
  - optionally, a half-width "risk" pad on the inside line of a sweeper apex;
  - never within 3 W before a braking point, and spaced at least 15% of the lap apart.
- **Checkpoint gates:** evenly spaced by arc length, as today.
- **Elevation:** use a 1-D height profile h(s) along the lap instead of random waves.
  - Climb into the main braking corner (the climb helps braking), descend through esses, and put a crest before the signature element.
  - Keep the slope at or below 1 tile per 6 W, following McMillan's "avoid rapid height changes".
  - Spread the profile to tiles through `seg`, then smooth the terrain away from the road.

**Rasterisation cost.** Do not compute the distance from every tile to every segment: at 96² × 256 that is about 2.4 M operations per track. Instead, have each segment stamp only the tiles within W/2 + T + run-off of it, using an atomic-min on a packed (distance, seg) word. That is about 256 × 120 ≈ 30k operations per track.

### 5.3 Difficulty, 1–5 stars

1. **Speed profile.** Compute an arcade speed profile with the real physics constants:
   - v_max(s) = min(v_top, √(a_lat · R(s)));
   - a forward pass with a_acc, then a backward pass with a_brake: two fixed loops over M points.
2. **Features:**
   - mean v / v_top;
   - braking load Σ max(0, v_i² − v_{i+1}²) per lap;
   - number of braking events with Δv > 25%;
   - min R / W;
   - number of direction reversals within 3 W;
   - fraction of the lap at the lateral limit;
   - minimum road width;
   - elevation range.
3. **Score.** D = w · features. The stars are the quantiles of D over the training pool (20/40/60/80%), stored as 4 constants, so each star level holds about 20% of seeds.
4. **Calibration.** Start with hand-set weights. Once agents run, refit w by regression on agent crash rate and on the gap between agent lap time and the speed-profile lap time. Those are a handful of floats.

### 5.4 Alternative B (simpler, ship first if time is short)

Drop the skeleton. Generate 8–14 elements from an embedded Markov chain over the element types, keep the same §5.1 closure, and control the cumulative heading: it must stay within ±110° of the "ideal" heading 360°·s/L at every element boundary. Redraw an element up to 3 times if it would break that rule.

This is easier and gives good corner-level variety, but the macro shapes are less distinct and self-intersection rejections are higher **(estimate: 20–40% vs. under 10%)**.

**Learning from real circuits.** Segment the TUMFTM centrelines (and the 82-circuit set if its data can be obtained) offline with the §2 detector. Fit from them:
- the element transition matrix (12×12);
- per-type parameter ranges in W units;
- the straight-fraction distribution.

These become embedded constants. Check the dataset licence first (reported as LGPL-3.0, unverified). Downloading the data is fine, but per the PC rules, do not run any code that ships with it.

## 6. The scale problem

Back-of-envelope **(estimate)**:
- clearance pitch P = W + 2T + 1;
- usable box B = G − 2(W/2 + T + 3);
- lap ≈ φ·B²/P, with packing φ ≈ 0.4–0.6 (calibrated to today's 140–180 tile laps);
- about 9–11 W per corner-plus-approach, which matches a kart circuit: ~135 W with 12–16 corners.

| Grid | W | T | Lap (tiles) | Lap (in W) | Corners per lap |
|---|---|---|---|---|---|
| 64 | 5.2 | 1.5 | 120–180 | 23–35 | 2–4 (today) |
| 64 | 3.6 | 1.0 | 170–250 | 45–70 | 4–7 |
| 96 | 5.2 | 1.5 | 270–410 | 52–78 | 5–8 |
| **96** | **4.0** | **1.0–1.25** | **400–600** | **100–150** | **10–15** |
| 128 | 5.2 | 1.5 | 530–800 | 100–150 | 10–15 |
| 128 | 4.0 | 1.0 | 770–1150 | 190–290 | 18–28 (too long for an arcade lap) |

**Recommendation (judgement): G = 96, W = 4 tiles, T = 1.25 tiles, minimum centreline radius 0.7 W = 2.8 tiles** (inner edge 0.8 tile). Hairpin legs then sit 5.6 tiles apart, so one shared wall of 1.25 tiles fits.

Why this setting:
- It reaches kart-circuit proportions: 100–150 W and 10–15 corners. That is enough for every archetype in §3 and a signature element.
- The egocentric 64×64 observation patch does not depend on G, so the policy input is unchanged.
- Per-track storage is 2 × 9.2 KB.

Choose 128 / W = 5.2 instead only if the kart's physical width is more than about 1.3 tiles: McMillan's 1.6 car widths per lane means W ≈ 3.2 car widths for two-abreast racing, and I could not verify the kart size from SPEC.md.

Wall thickness: 1.0 tile is the minimum. I recommend 1.25, or 1.0 plus a pass that fills diagonal gaps, so a band rasterised at 45° cannot leak (judgement). Staying at 64 with W = 3.6 is a workable fallback (4–7 corners), but stadium and street archetypes will feel cramped.

## 7. Measuring variety and quality

**Per-track feature vector** (all in W units, so it is independent of scale):
- lap length;
- straight fraction;
- longest straight;
- number of corners;
- histogram over the 12 element types;
- entropy of the curvature and speed profiles (the Loiacono et al. fitness, cited above);
- left/right turning balance;
- number of direction reversals;
- number of braking zones;
- speed range (v_min / v_max);
- **concavity**: polygon area / convex-hull area, low for dog-bones and notches;
- isoperimetric quotient 4πA/L² (high means a blob);
- the star rating.

**Quality gates** (each per track, as a pass rate):
- valid on the first attempt;
- main straight ≥ 8 W and ending in a braking corner with Δv ≥ 35%;
- at least one linked combination;
- no three same-class elements in a row;
- minimum clearance met.

**Population diversity** (judgement):
- (a) mean pairwise distance and nearest-neighbour distance distribution in the standardised feature space, over 10k seeds;
- (b) the *turning-function distance* between centrelines. This is a classic shape metric that does not depend on rotation or start point; it catches "same shape, different wobble". I am citing it from memory (Arkin et al. 1991) and did not verify it here;
- (c) **MAP-Elites-style coverage**: the fraction of filled cells in a grid of, e.g., straight fraction × corner count × archetype × stars ([PCG through QD](https://arxiv.org/abs/1907.04053));
- (d) duplicate rate: pairs of tracks below a turning-distance threshold.

Score a generator as: quality pass rate × coverage, with mean nearest-neighbour distance as a tie-break.

This is also where the "RL / learning on track design" belongs: run quality-diversity search offline (Python, on the CPU reference) over the generator's *tables* (archetype weights, type tables, ranges), use this score as the fitness, and embed the winning tables in the kernel. The kernel itself stays a deterministic, fixed-loop function of the seed.
