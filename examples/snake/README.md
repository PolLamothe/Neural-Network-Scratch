# Snake AI — Custom Heuristic-Supervised Approach

![illustration](../../web/static/images/snake.png)

This folder contains a custom Snake AI built from scratch on top of the repository's neural network engine ([`src/neural_network_scratch`](../../src/neural_network_scratch)).

> [!NOTE]
> **Status: Archived / Closed** — This sub-project is frozen and will not be developed further.
>
> This approach is **highly suboptimal** compared to standard Reinforcement Learning algorithms (DQN, PPO, Policy Gradient). It was designed **entirely self-taught from scratch**, before modern LLMs were as capable as they are today and without formal RL training, purely through trial, error, and intuition. It is kept and documented here as an honest record of that exploration — reaching a final verified benchmark of **23.33 / 25** average length over 500 games (~1 min training on $5 \times 5$) — with its structural limitations detailed in [Section 6](#6-known-limitations-of-this-approach).

Rather than using a standard Reinforcement Learning algorithm (DQN, PPO, REINFORCE) or classical neuroevolution, this agent implements a **custom heuristic-supervised online learning loop** combining:
1. Domain-specific topological state features (flood-fill space & tail reachability),
2. Immediate 1-step heuristic error shaping (fruit, Manhattan distance, body compactness, disconnected zones),
3. Post-mortem backtracking to identify the fatal decision before death,
4. 4-way rotational symmetry augmentation, and
5. Two targeted replay buffers (past fatal mistakes + full winning games).

---

## 1. State Representation (`generateInput`)

For a square grid of size $N \times N$ (default $N = 5$), the input vector has dimension $4N^2 + 9$ ($= 109$ for $N = 5$):

| Slice | Size ($N=5$) | Description |
| :--- | :---: | :--- |
| Channel 0 — Head | $N^2$ (`25`) | One-hot grid `(y, x)` of the snake head (`snake[-1]`) |
| Channel 1 — Fruit | $N^2$ (`25`) | One-hot grid `(y, x)` of the fruit |
| Channel 2 — Body | $N^2$ (`25`) | Binary grid `(y, x)` of all occupied snake cells |
| Channel 3 — Tail | $N^2$ (`25`) | One-hot grid `(y, x)` of the snake tail (`snake[0]`) |
| Reachable space (×4) | `4` | For each direction $d \in \{\text{Up}, \text{Down}, \text{Left}, \text{Right}\}$, flood-fill count of reachable empty cells normalized by $N^2 - 4$ |
| Tail reachability (×4) | `4` | For each direction $d$, `1` if the tail `snake[0]` is reachable from the adjacent cell in direction $d$, else `0` |
| Snake length | `1` | Normalized length $L / N^2$ |

All four spatial channels share the same `(row = y, col = x)` layout so that 90° board rotations transform every channel consistently.

---

## 2. Network Architecture & Action Selection

Defined in [`trainSnakeEvo.py`](trainSnakeEvo.py):

```text
Input (4*N^2 + 9 = 109) -> FullyConnected (80, Tanh) -> FullyConnected (4, Sigmoid)
```

* **Optimizer / updates**: Online SGD (`batch_size = 1`, `learningRate = 0.01`, `grad_clip = 1.0`).
* **Outputs**: $y \in (0, 1)^4$ representing action scores for `[Up, Down, Left, Right]`.

### Action Supervision (`superviseAnswer`)

Before executing a move, the raw output $y$ is filtered into $\tilde{y}$:

1. **Immediate collision masking**: Any direction going out of bounds or into `snake[1:]` is set to `-1` (moving directly onto the tail `snake[0]` remains legal since the tail vacates on non-eating steps).
2. **Uncertainty-based loop breaking**: If the exact snake body configuration was already visited earlier in the same game, the supervisor checks every step in the detected cycle and computes the margin between the top-2 predicted scores (difference between the 1st and 2nd largest outputs). At the step with the smallest margin (highest hesitation), the previously taken action is masked to `-0.5` (below any valid sigmoid output, above `-1` collisions).

### Exploitation vs. Periodic Exploration

* **Standard games** (`explorationCount < WINNED_GAME_REVIEW_SIZE`): greedy selection of the highest-scoring action in $\tilde{y}$ (random tie-breaking), with online backpropagation after each step.
* **Exploration games** (every 5th game): no online weight updates; actions are sampled from legal moves with sharpened weights:

```math
w_a = (5\,\tilde{y}_a)^3
```

This periodically injects new trajectories to discover winning games and uncover new fatal traps.

---

## 3. Step-Level Heuristic Error Signal (`getError`)

Because the engine updates weights via gradient ascent on $-L$ (`error = target - pred`), each step constructs a 4-element error vector $e \in \mathbb{R}^4$:

1. **Illegal moves**: Every collision direction ($\tilde{y}_i = -1$) is pushed toward $0$:

```math
e_i = -y_i
```

2. **Fruit & length-decayed distance shaping** (active on live moves):
   Let $d_t$ and $d_{t-1}$ be the Manhattan distances from the head to the fruit after and before move $a$, and let the length-decay weight be:

```math
w(L) = -\frac{1}{2}\ln\left(\frac{L}{N^2}\right)
```

   The action error $e_a$ is then:

```math
e_a = \begin{cases}
1 - y_a & \text{if fruit eaten} \\
(1 - y_a)\,w(L) & \text{if } d_t < d_{t-1} \\
-y_a\,w(L) & \text{if } d_t > d_{t-1}
\end{cases}
```

   As the snake grows ($L \to N^2$), $w(L) \to 0$, gradually shifting focus away from chasing the fruit greedily.

3. **Compact body modulation (`getPackedBody`, $\alpha = 0.1$)**:
   Counts pairs of non-consecutive snake segments that are 4-adjacent (a proxy for keeping the body coiled tightly instead of sprawling across the board).
   * If compactness increases: positive $e_a$ is multiplied by $1 + \alpha$, negative $e_a$ by $1 - \alpha$.
   * If compactness decreases: positive $e_a$ is multiplied by $1 - \alpha$, negative $e_a$ by $1 + \alpha$.

4. **Disconnected-zone override (`getSeparatedZones`)**:
   Counts the number of 4-connected empty regions before ($Z_{t-1}$) and after ($Z_t$) the move:

```math
e_a = \begin{cases}
-y_a & \text{if } Z_t > Z_{t-1} \text{ (new isolated zone created)} \\
1 - y_a & \text{if } Z_t < Z_{t-1} \text{ (zones merged)}
\end{cases}
```

---

## 4. Backtracking, Symmetry Augmentation & Replay Buffers

Because a square Snake board is equivariant under $90^\circ$ rotations, every stored mistake and every replayed winning trajectory is transformed into all 4 orientations (`rotateGame` + `get_aligned_answer`).

### A. Death Backtracking (`exploreEveryPossibility` → `correctedSituations`)

When a game ends in collision (excluding starvation timeout after $2N^2$ steps without eating):
1. The trainer rewinds the game history `previousData` step by step until it finds the most recent state where an alternative legal branch survives at least 1 step longer than the original death time.
2. The action that led into the dead end (`bannedIndex`) is penalized by setting `error[bannedIndex] = -result[bannedIndex]` across all 4 rotations and stored in `correctedSituations[L]` (capped at 200 entries per snake length).
3. After every game, `ERROR_REVIEW_SIZE` (`6`) past mistakes whose snake lengths fall in the current performance range $[\min(\text{perf}), \max(\text{perf})]$ are replayed to limit catastrophic forgetting.

### B. Winning-Game Replay (`winnedGames`)

When the snake fills the entire board ($L = N^2$):
1. The trajectory is stored in `winnedGames` (capped at `WINNED_GAME_SIZE = 100`).
2. Every `WINNED_GAME_REVIEW_SIZE` (`5`) games, one winning game is sampled with weights favoring least-replayed games (`max_seen - seen + 1`), sliced from the length where the agent currently struggles (`> min(lastPerformance)`), rotated 4 ways, and replayed.
3. On each transition, `getError(..., winningAction, distanceReward=False)` computes the structural error for the actual winning action; if its error is still `0`, an imitation boost scaled by trajectory efficiency is applied:

```math
e_{a^*} = (1 - y_{a^*}) \cdot \frac{T_{\min}}{T_{\text{game}}}
```

where $T_{\min}$ is the shortest winning game length seen so far.

---

## 5. Training Loop & Benchmark

```mermaid
flowchart TD
    A["Play episode (online SGD or exploration)"] --> B{"Episode outcome"}
    B -->|Collision| C["Backtrack fatal branch (exploreEveryPossibility)"]
    C --> D["4x rotated penalty + store in correctedSituations"]
    B -->|Board full| E["Store trajectory in winnedGames"]
    B -->|Starvation timeout| F["Skip backtracking"]
    D --> G["Replay 6 past mistakes from correctedSituations"]
    E --> G
    F --> G
    G --> H["Every 5 games: replay 1 winning game (4x rotated)"]
    H --> I{"Weighted avg over 600 games >= aim?"}
    I -->|No| A
    I -->|Yes| J["Run 500-game benchmark"]
    J --> K{"Benchmark > aim - 0.25?"}
    K -->|Yes| L["Done / Save model"]
    K -->|No| A
```

* **Moving average**: Linearly weighted average over the last `MEAN_SIZE = 600` non-exploration games (weights ramp from `0.75` for the oldest game to `1.0` for the newest).
* **Benchmark**: 500 evaluation games with greedy supervised selection and a $3N^2$ starvation cap.

---

## 6. Known Limitations of This Approach

This design intentionally reflects a hand-crafted heuristic approach rather than standard RL, which comes with clear structural trade-offs:

* **Horizon-1 myopia**: `getError` evaluates immediate 1-step changes (Manhattan distance, zone split, body compactness) rather than long-term discounted returns. On Snake, a move that traps the agent at length 20 is often decided 5–15 steps earlier.
* **Shallow backtracking**: `exploreEveryPossibility` stops as soon as an alternative branch survives 1 step past the original death time, which can still label short-lived dead ends as acceptable.
* **Online `batch_size = 1` non-stationarity**: Training step-by-step on correlated game transitions causes forgetting across snake lengths, which is why the two manual replay buffers (`correctedSituations` and `winnedGames`) are necessary.
* **Grid-size scaling**: Because the network is a fixed-size MLP (`4*N^2 + 9` inputs) and backtracking branches exponentially in the rewind depth, this setup works well on $5 \times 5$ (final benchmark: **23.33 / 25** average length over 500 games in ~1 minute of training) but does not scale cleanly to larger grids ($10 \times 10+$) without switching to a spatial CNN/relative representation and a true RL algorithm (e.g., DQN or Policy Gradient).

### Takeaways

* **Silent ML bugs are expensive**: neural networks can still learn partially on broken gradients or transposed/dead features, masking bugs for months. Unit-testing input tensors and numerically checking gradients before tuning heuristics is non-negotiable.
* **Rediscovering RL ideas the hard way**: 4-way board symmetry, illegal-action masking, and prioritized/winning replay buffers independently echoed standard RL techniques, while the ceiling of 1-step heuristic shaping illustrated why temporal credit assignment (Bellman updates / discounted returns) exists.

---

## 7. Files & Usage

| File | Role |
| :--- | :--- |
| [`snakeGame.py`](snakeGame.py) | Snake environment (`Game`) and Tkinter renderer (`UI`) |
| [`trainSnakeEvo.py`](trainSnakeEvo.py) | CLI entry point for training, saving, and benchmarking models |
| [`trainSnakeEvoTools.py`](trainSnakeEvoTools.py) | Feature extraction, heuristics, backtracking, replay buffers, and benchmark |
| [`liveDemo.py`](liveDemo.py) | Tkinter live demo to watch a saved `.pkl` agent play |
| [`testGame.py`](testGame.py) | Play Snake manually in the Tkinter UI |
| `model/` | Saved `.pkl` models and [`trainedData.json`](model/trainedData.json) metadata |

### Commands (run from `examples/snake/`)

```bash
# Train until target average length (e.g. 21) and save model to ./model/
python3 trainSnakeEvo.py -a 21 -s

# Benchmark a saved model by its ID in model/trainedData.json
python3 trainSnakeEvo.py -b <MODEL_ID>

# Watch a saved agent play live
python3 liveDemo.py
```
