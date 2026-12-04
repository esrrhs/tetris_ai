# tetris_ai

[![CI](https://github.com/esrrhs/tetris_ai/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/tetris_ai/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/esrrhs/tetris_ai)

[**English**](README.md) | [**中文说明**](README_zh.md)

Tetris **reinforcement learning** in C++ (LibTorch): the actor sees the board and
the active piece and picks one final placement per decision. Rules/inference stay
in C++; the web demo re-serves the exported network with a dependency-free MLP.

## Demo model — `ckpt_bc_ppo` (update 2701)

One 100,000-piece training horizon, greedy evaluation, **no guard/teacher**:

| seeds | cap | survived | mean score | score/piece | deaths |
|---:|---:|---:|---:|---:|---:|
| 10 (6001–6010) | 100,000 pcs | **10/10** | **7,135,010** | **71.35** | **0** |

Per-seed scores 7,037,500–7,174,560 with 39,993 lines on average, i.e. every game
sits at the cap with the same 71.3–71.7 points/piece density. Weights:
`hidden=256`, `state-features=zero`.

## Step semantics

1. Game time advances **only** through `Step(ops...)`.
2. Piece generation is a seeded **7-bag**; the same seed replays the same sequence.
3. The next **5 pieces** are public (preview panel + state features); previewing
   does not consume the bag RNG.
4. With no active piece, `Step` spawns one; if it overlaps locked cells the game
   is over (`Done=true`). Otherwise ops are applied, then gravity drops 1 row.
5. A piece that cannot fall locks and clears lines; the **next** `Step` spawns
   the following piece. Ops: `Left/Right/RotateCW/RotateCCW/HardDrop` (illegal
   moves are ignored, not errors).

## Board, scoring, features

- 10×20 visible board, seven pieces, 4-state shapes with basic wall kicks.
- Score matches the classic rule: 1/2/3/4 lines → 40/100/300/1200, combo adds
  `40 × combo_index`; 64-bit accumulator (no overflow at 100M+ pieces).
- `kStateSize=270`: board 200 + piece/rot/x/y 13 + heights 10 + holes/bump/agg 3
  + lines/score 2 + bag counts 7 + next-5 preview 35. The actor sees all bag
  dims as 0 (no peeking); the critic additionally sees remaining-bag counts.
- `kActionFeatSize=18`: post-lock heights 10 + holes/bump/agg 3 + lines cleared +
  landing y + Δholes/Δbump/Δagg 3.

## C++ API

```cpp
#include "tetris/game.h"

tetris::Game g(seed);                       // 7-bag RNG seeded
tetris::Result r = g.Step({tetris::Op::Left, tetris::Op::RotateCW});
// r.obs board+piece, r.reward lines cleared, r.done game over, r.info counters
std::cout << g.Render(true);                // ASCII
```

## Build

Core + tests (no LibTorch needed):

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/tetris_ai_demo                      # seed=42, 40 steps
```

With LibTorch (`CMAKE_PREFIX_PATH` pointing at a LibTorch 2.x tree) the same
build tree also produces `tetris_ai_train`, `tetris_ai_eval`,
`tetris_ai_pretrain` and `tetris_ai_server`. `--backend cuda|mps|cpu` is
explicit; rollout inference always runs on CPU copies of actor/critic.

## RL setup

- **Action**: each decision picks a full placement `(rot, x)` for the active
  piece; `LegalOptions()` enumerates reachable hard-drop landings, the actor
  scores each option's logit and the pick is argmax (eval) or masked-softmax
  sample (training).
- **Reward**: `lineCoef·(score_gain/40) + denseCoef·(φ_before−φ_after)
  + (done ? deathPenalty : survivalBonus)`, where `φ = wH·height + wHole·holes
  + wBump·bumpiness`. Every learning reward is multiplied by
  `TETRIS_REWARD_SCALE` (env var) so the value head stays well-conditioned.
- **PPO**: GAE, clip, entropy bonus, value loss, optional KL early stop,
  truncation bootstrap at the episode cap, historical-league eval games
  (never written to the learning buffer).

## Training the demo model (100K recipe)

The final run resumed from the old `ckpt_bc_ppo` (u802) and trained with a
100,000-piece episode cap — no deep-state curriculum, one game per update:

```bash
export TETRIS_REWARD_SCALE=0.01
./build/tetris_ai_train --resume ckpt_bc_ppo --out ckpt_ppo_long \
  --hidden 256 --state-features zero --backend cpu --threads 2 --games 1 \
  --max-steps 100000 --epochs 3 --mb 1024 --lr 2e-4 --ent 0.005 \
  --gamma 0.99999 --death-penalty -50000 --survival-bonus 1.0 \
  --updates 2701 --snapshot-every 1
```

- `gamma=0.99999` gives a ~100K-step effective horizon, matching the cap.
- `survival-bonus=1.0` per step and `death-penalty=-50000` (≈ −500 and +0.01
  after the 0.01 reward scale) make "don't die" an explicit objective.
- `scripts/train_local.sh` wraps the same recipe in 5-update chunks with
  checkpoint rollback and periodic evals (mixtures are env overrides; the
  defaults are this recipe).
- Memory: one 100K-step episode carries ~0.5 GB of transitions, which is why
  `--games 1` is used; 1M-step episodes are not feasible on an 8 GB machine.

Density on 100K-piece evals rose from 5.20M (start of this campaign) to
6.71–6.75M at u2660+; snapshot **u2701** was chosen after a no-guard 10×100K
certification (`logs/eval_noguard_u2701_10x100k.log`).

## Bundled checkpoints

| Directory | Origin | Result |
|---|---|---|
| `ckpt_bc_ppo/` | final 100K-piece PPO run (update **2701**) | **10/10 games survived 100K pieces**, mean **7,135,010** (71.35 pts/piece), 0 deaths, no guard; served by the web demo |
| `ckpt_dagger1_iter4/` | DAgger distillation of the u802 champion toward the heuristic teacher (91% agreement); kept as the survival-oriented historical model | 79,500,000 pieces / **1,758,917,000** points (22.1 pts/piece, seed 7002, guard 12/8, zero deaths) — 4.1× the old 426M champion |

Both are `hidden=256`, `state-features=zero`; `ckpt_bc_ppo` also carries
`actor.bin` for the torch-free server. Optimizer state and scratch checkpoints
are git-ignored.

## Evaluation

Measures score/lines after at most N pieces and stops on death:

```bash
./build/tetris_ai_eval --ckpt ckpt_bc_ppo --hidden 256 --state-features zero \
  --backend cpu --max-pieces 100000 --games 10 --seed 6001
```

One line per game (`score=` first) then a `summary` line. Add `--heuristic` to
play the classical teacher instead of the network (it survives 50M pieces at
~21.2 pts/piece, the 1.06B-point longevity benchmark).

Optional safety switches (off by default; the demo model does not need them):
`--guard --guard-height 12 --guard-holes 8` hands play to the teacher while
the board is dangerous, and `--filter-risk [--filter-mask]` screens individual
placements. For u2701 both reduce score density — the guard caused its only
43,680-piece death, the no-guard run is clean 10/10.

Crash-safe long runs: `--state-ckpt FILE --save-every N` writes the exact game
state (board, 7-bag position, counters, guard latch) and resumes from it;
`scripts/eval_resume.sh` adds a watchdog loop that restarts from the last
checkpoint until a final `score=` line is produced.

## Web demo

Live at <https://tetris.esrrhs.xyz>. The browser drives one placement per
`POST /api/game/step`; the server returns the full frame sequence (rotate →
shift → drop → lock → line flash) which the Canvas frontend replays. No rules
or inference live in JS.

- `server/host/` registers the `tetris.*` native functions (fakelua host);
  `server/lua/` does HTTP routing/sessions; `server/static/` is the frontend.
- The deploy host has no LibTorch, so `server/tools/export_actor.py` converts
  `ckpt_bc_ppo/actor.pt` into `actor.bin`, served by the dependency-free MLP in
  `src/server/lite_actor.cpp` (hidden 256, state-features zero).

```bash
cd server
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release -DFAKELUA_PREFIX=/usr/local
cmake --build host/build -j2
TETRIS_PORT=8080 LD_LIBRARY_PATH=/usr/local/lib ./host/build/tetris_server lua
# open http://127.0.0.1:8080
python3 server/tests/api_test.py --base-url http://127.0.0.1:8080
```

Re-export after changing weights:
`python3 server/tools/export_actor.py --ckpt ckpt_bc_ppo --force`.
Contracts: [`server/API.md`](server/API.md); deployment:
[`server/README.md`](server/README.md).

## Layout

```
tetris_ai/
  CMakeLists.txt
  src/tetris/     # core game, features, env, heuristic teacher
  src/algo/       # rollout + PPO (Torch)
  src/torch_nn/   # Actor, Critic, PPOLearner, tensor bridge
  src/train.cpp   # PPO training entry
  src/pretrain.cpp# DAgger imitation entry
  src/eval.cpp    # evaluation entry
  src/server/     # session/DTO, lite actor, legacy zero-dep HTTP server
  src/demo/       # ASCII demo
  server/host/    # fakelua C++ host (production)
  server/lua/     # lifecycle, HTTP routing, sessions
  server/         # static frontend, tools/export_actor.py, API.md, README.md, tests/
  scripts/        # train_local.sh (chunked PPO driver), eval_resume.sh (watchdog)
  tests/          # gtest
```

## Notes

- Rotation is intentionally simple for RL; full SRS / hidden buffer rows can be
  added later.
- Greedy evaluation is deterministic per (checkpoint, seed, flags), so any
  certified number above can be reproduced exactly.
