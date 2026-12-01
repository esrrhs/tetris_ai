# tetris_ai

[![CI](https://github.com/esrrhs/tetris_ai/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/tetris_ai/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/esrrhs/tetris_ai)

[**English**](README.md) | [**中文说明**](README_zh.md)

Tetris **reinforcement-learning** play client and PPO scaffold. The clock advances only via `Step`. **C++ is the sole core**, styled like [PerfectDouCPP](https://github.com/esrrhs/PerfectDouCPP).


## Step semantics

1. Game time advances **only** when `Step(ops...)` is called.
2. Piece generation uses a **7-bag** (each bag holds one of each of the 7 pieces, shuffled, then drawn in order). A deterministic seeded PRNG is used, so the **same seed yields the same piece sequence**.
3. **Next-5 preview rule**: the upcoming **5 pieces** (spanning bag boundaries) are public — shown in the `Render()` ASCII side panel (`NEXT`) and in the state features. Previewing never consumes the RNG / piece sequence.
4. When there is **no** active piece: this `Step` first **spawns** the next piece at the top; if the spawn overlaps locked cells → `Done=true` (game over). Otherwise: apply `ops` to the new piece, then try to **drop 1 row**.
5. When there **is** an active piece: apply any number of `ops` in order, then gravity drops **exactly 1 row** (if the ops include `HardDrop`, the piece locks at the bottom and normal gravity is skipped).
6. Ops only take effect inside `Step`; illegal moves (wall / overlap) are **ignored**, not errors.
7. When a piece can no longer fall it **locks** and lines clear; the **next** `Step` (not the same one) spawns the following piece.

Allowed ops: `Left` / `Right` / `RotateCW` / `RotateCCW` / (optional) `HardDrop`.

## Board & rotation

- Standard **10×20** visible board, **no** hidden rows (Y=0 is the top, increasing downward).
- Seven pieces I,L,J,T,O,S,Z; fixed 4-state shape tables + **basic wall kicks** (try offsets `(0,0), (±1,0), (0,-1), (±2,0)`), not full SRS.
- Low-level `Game::Step` `Reward` = lines cleared this step (raw API). Accumulated **`Score`** (64-bit, so multi-billion long runs cannot overflow) matches classic scoring:
  - Base line score `LineScore`: 1/2/3/4 lines → **40 / 100 / 300 / 1200**
  - **Combo bonus** `ComboBonus`: consecutive locks that clear lines keep a streak. First clear has combo index=0 (no bonus); later consecutive clears use index=1,2,… with bonus **40 × index** (+40, +80, …). A lock with no clears resets the combo.
  - Score gain on this lock = `LineScore(cleared) + ComboBonus(prev_combo)`.
- RL `Env` clear reward aligns with that score gain (encourages combo / multi-line clears): `lineCoef * (score_gain / 40)`, so a single clear ≈ `lineCoef * 1.0`; dense shaping and `deathPenalty` still stack on top.

## C++ API

```cpp
#include "tetris/game.h"

tetris::Game g(seed);  // 7-bag RNG seeded
tetris::Result r = g.Step({tetris::Op::Left, tetris::Op::RotateCW});
// r.obs     Observation (board + active piece)
// r.reward  double      lines cleared this step (raw Game API)
// r.done    bool        game over
// r.info    locked / spawned / lines_cleared / score / score_gain / combo / ...

auto obs = g.Observe();
std::cout << g.Render(true);  // ASCII
```

### Build core & tests (no LibTorch required)

```bash
export PATH="/home/box/.local/cmake/bin:$PATH"
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/tetris_ai_demo          # seed=42, 40 steps
./build/tetris_ai_demo 123 60   # seed=123, 60 steps
```

CMake targets (always): static lib `tetris_ai_core`, demo `tetris_ai_demo`, gtests `test_game` + `test_rl_env`.

## RL scaffold (PerfectDou-style)

Single-agent self-play vs environment (v1: **no** 3-seat / multi-agent league).

### Action space — placement options

Each agent step picks a **final placement** `(rot, x)` for the active piece: rotate/translate then `HardDrop`, executed inside **one** `Game::Step(ops)`. `LegalOptions()` enumerates all reachable options that can hard-drop and lock (O placements are deduplicated).

`Env` (`src/tetris/env.*`):

- `Reset(seed)`: `Step({})` until an active piece exists, then return the observation.
- `Step(placement_id | LegalOption)`: apply ops+HardDrop; if not done after lock, automatically `Step({})` to **respawn the next piece**, so the agent always sees a state with an active piece (or Done). Reward = `lineCoef * (score_gain/40)` + optional potential dense shaping (below).
- `LegalOptions()`: legal placements in the current state.

### Feature dims

| Constant | Value | Contents |
|----------|------:|----------|
| `kStateSize` | **270** | board 20×10 binary (200) + piece one-hot(7) + rot one-hot(4) + x/y (2) + heights(10) + holes/bump/agg (3) + lines/score (2) + bag remaining counts(7) + next-5 preview one-hots (5×7=35) |
| `kActionFeatSize` | **18** | post-lock heights(10) + holes/bump/agg (3) + lines cleared + landing y + Δholes/Δbump/Δagg (3) |

- **Actor** uses imperfect state: bag dims are all 0 (no peeking into the 7-bag); the **next-5 preview dims are visible to the actor** (public rule info).
- **Critic** additionally includes `Bag7::PeekRemaining()` counts (remaining in the current bag; empty at bag end until the next `Next` refill) on top of the same next-5 preview.
- Checkpoints trained before the next-5 rule (state dim 235) are **incompatible** with the 270-dim models — retrain or re-eval from scratch.

### Models / Algo

- `Actor`: `joint = concat(state, actionFeat)` → MLP → scalar logit; masked softmax over legal options (see `algo/ppo.cpp`).
- `Critic`: state → MLP → value.
- `PPOLearner::update`: clip, entropy, value loss, grad clip, optional KL early stop.
- `collectRollout`: sync thread pool collects Env episodes + GAE (`assignEpisodeReturns`); optional historical league eval games.

### Dense (potential) reward

Tetris analogue of PerfectDou’s oracle shaping — **potential-based shaping on board metrics**, not DouZero card-oracle:

```
φ = wH * aggregate_height + wHole * holes + wBump * bumpiness
score_gain = LineScore(lines) + ComboBonus(combo_index)   # same as Game score
reward = lineCoef * (score_gain / 40.0) + denseCoef * (φ_before - φ_after)
       + (done ? deathPenalty : survivalBonus)
```

`survivalBonus` (`--survival-bonus`, default 0) rewards every surviving decision.
Combined with a longer discount horizon and a larger `--death-penalty`, it makes
survival an explicit objective instead of an absence of reward between clears.

Examples (`lineCoef=1`, no dense): single=1.0, double=2.5, triple=7.5, tetris=30.0; combo follow-up single=2.0 (40+40)/40.

Defaults: `wH=1`, `wHole=1`, `wBump=0.5`, `lineCoef=1`, `denseCoef=0.01`, `deathPenalty=-1`, `denseReward=true`.

CLI: `--dense-reward` / `--no-dense-reward`, `--dense-coef`, `--line-coef`, `--death-penalty`, `--w-height`, `--w-hole`, `--w-bump`.

### Historical league pool (single-agent)

PerfectDou-style `HistoricalPool` with `recent` (ring) + `archive` (geometric / centennial promotion).

- Each update collects exactly `--games` **learning** games with the **current** CPU actor → PPO buffer.
- When the pool is non-empty, also plays `round(games * historicalProb)` **extra league-eval** games with a randomly sampled historical actor (50/50 archive vs recent). Those transitions are **not** written to the learning buffer; only `leagueGames` / `leagueMeanLines` / `leagueMeanScore` are logged.
- After each update (every `--pool-every`), push the current CPU actor into `recent`; periodically also copy into `archive`.
- Saved under `--out/pool/` as `recent_*.pt`, `archive_*.pt`, and `pool_meta.txt`. `--resume DIR` reloads actor/critic/optim + pool.

CLI: `--historical-prob`, `--pool-size`, `--archive-size`, `--pool-every`, `--resume`.

### Backend: CUDA / MPS / CPU

`--backend cuda|mps|cpu` is **explicit** (no silent auto-detect):

- `cuda`: requires `torch::cuda::is_available()`, else fatal.
- `mps`: requires Apple + MPS-enabled LibTorch (`torch::mps::is_available()`), else fatal.
- `cpu`: always available.

PPO learner + batch tensors live on the selected device. **Rollout inference always uses CPU actor/critic copies** (thread safety / no GPU contention). After each `learner.update`, trained weights are synced back to the CPU rollout modules.

This environment’s packaged LibTorch is **CPU-only**; `--backend cuda` needs a CUDA LibTorch build + GPU. The code path still compiles and selects correctly.

### Build training (LibTorch)

Requires LibTorch (e.g. 2.5.1 cxx11 ABI) and `CMAKE_PREFIX_PATH`:

```bash
export PATH="/home/box/.local/cmake/bin:$PATH"
cmake -S . -B build -DCMAKE_PREFIX_PATH=/workspace/deps/libtorch
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/tetris_ai_train --updates 3 --games 8 --threads 2 \
  --pool-every 1 --pool-size 4 --archive-size 2 --historical-prob 0.5 \
  --dense-reward --out /tmp/tetris_ckpt2 --backend cpu
```

CLI (main): `--updates` `--games` `--threads` `--hidden` `--lr` `--epochs` `--mb` `--gamma` `--lambda` `--seed` `--out` `--backend` `--resume` plus dense-reward, league-pool, `--max-steps`, `--survival-bonus` and `--state-features` flags.

### Long-horizon training & imitation teacher

The default rollout cap is `maxStepsPerGame = 500`. A policy optimised only to
500 steps dies frequently in 10000-piece games. Fixes:

- `--max-steps N` raises the per-episode cap. Lower `--games` accordingly to
  keep a similar transition budget (`500×64` → `2000×16` → `8000×4`).
- Episodes cut off by the cap (not real deaths) now bootstrap GAE with
  `V(s_T)`; the old code assumed 0 there and biased the value head toward
  ending near the cap.
- `--state-features raw|clamp|zero` controls the two unbounded cumulative
  state dims (`lines/100`, `score/10000`). `zero` makes the state stationary
  and is recommended for long games. `train`, `eval` and `pretrain` all take
  this flag — **eval must use the same mode as training**; `raw` is the default
  so legacy checkpoints are unaffected.
- `src/tetris/heuristic.*` implements a Dellacherie / El-Tetris style teacher
  with one-step spawn-death lookahead. It survives 50000+ pieces with zero
  deaths here. `tetris_ai_pretrain` distills it into the same `Actor` with
  DAgger (states sampled on the student's own trajectories, labels from the
  teacher), writing a normal `actor.pt` / `critic.pt` / `meta.txt` checkpoint.
  The 7 weights are overridable at runtime for teacher search:
  `TETRIS_H_WEIGHTS="landing,eroded,rowTrans,colTrans,holes,wells,maxHeight"`
  (e.g. `scripts/teacher_sweep.sh` screens configs with `--heuristic` and
  reports score/piece and survival, so a denser-but-alive teacher can be
  distilled later).

```bash
./build/tetris_ai_pretrain --iters 20 --games 32 --steps 2000 --threads 8 \
  --hidden 256 --lr 5e-4 --backend cuda --state-features zero --out ckpt_bc
./build/tetris_ai_eval --ckpt ckpt_bc --hidden 256 --state-features zero \
  --max-pieces 10000 --games 20 --seed 4001 --backend cpu
./build/tetris_ai_train --resume ckpt_bc --hidden 256 --max-steps 4000 \
  --games 8 --state-features zero --survival-bonus 0.01 \
  --death-penalty -20 --gamma 0.997 --ent 0.02 --backend cuda --out ckpt_bc_ppo
```

`pretrain` flags: `--iters` `--games` `--steps` `--threads` `--hidden`
`--epochs` `--mb` `--lr` `--seed` `--backend` `--state-features`
`--student-prob-start` / `--student-prob-end` `--eval-pieces` `--eval-games`
`--out` `--resume`.

Distilling the PPO champion (`--resume ckpt_best_auto`, 12 iters × 6 games ×
2000 steps, lr 1e-4) raised teacher agreement from 59% to 91%. The distilled
student `ckpt_dagger1_iter4` only earns ~22 score/piece (vs the champion's ~71)
but survives far longer: on seed 7002 with the 12/8 guard it passed 49.8M
pieces (>1.1B score) with zero deaths while the champion dies at 415,098
pieces — 2.5x+ past the old 426M record and already above the heuristic
teacher's own 1.06B benchmark. Distillation buys longevity at ~3x lower score
density; judge distilled models by final score, not density.

### Bundled weights

The final ready-to-load checkpoint is committed to the repo, trained with
`hidden=256` and `state-features=zero`:

| Directory | Origin | Result |
|---|---|---|
| `ckpt_bc_ppo/` | DAgger imitation + long-horizon PPO fine-tune (update **802**, best short-run density) | **426,204,840** in one game (5,974,009 pieces / 2,389,588 lines, seed 5005, guard 12/8, natural death at piece 5,974,010); 424,632,420 (5,951,360 pieces / 2,380,529 lines, seed 5002); 109,244,700 at 1,529,602 pieces (seed 4001); 2,306,660 mean over 30k x 5; earlier u673: 90,288,000 at 1,312,845 pieces, 22,973,480 at 305,038 (guard 14/10) |
| `ckpt_dagger1_iter4/` | distillation of the champion toward the heuristic teacher (12 iters, 91% agreement) | **current best**: 1.1B+ and still running (49.8M+ pieces, 22.1 score/piece, seed 7002, guard 12/8, cap 100M pieces); the same seed kills the champion at 415,098 pieces |

Contains `actor.pt` / `critic.pt` / `meta.txt` / `actor.bin`. Optimizer state, smoke
runs and scratch checkpoints stay ignored by `.gitignore`. The web server auto-detects `ckpt_bc_ppo` on startup.

CMake: `TETRIS_AI_WITH_TORCH` (ON when Torch is found) builds `tetris_ai_rl`, `tetris_ai_train`, `tetris_ai_eval`, and optional `test_rl`. Without Torch, the core plus `test_game` / `test_rl_env` still build.

### External eval (built-in Env client)

**Purpose:** measure **score** (and lines) after at most **N** pieces; **stop early on death**. Loads `actor.pt` and plays greedy (default) games on the built-in `Env`/`Game` — no external game service. Typical N: `1000` / `10000`.

- Reach `pieces_placed >= N` without dying → report that game’s `score` / `lines`, `survived=true`.
- Die earlier → stop and report score / lines / `pieces_placed` at death, `survived=false`, `death_piece=K+1` (spawn of piece K+1 failed after locking K pieces).

```bash
export PATH="/home/box/.local/cmake/bin:$PATH"
cmake -S . -B build -DCMAKE_PREFIX_PATH=/workspace/deps/libtorch
cmake --build build -j --target tetris_ai_eval
./build/tetris_ai_eval --ckpt /tmp/tetris_ckpt2 --max-pieces 1000 --games 5 --seed 1 --backend cpu
./build/tetris_ai_eval --ckpt /tmp/tetris_ckpt2 --max-pieces 10000 --games 3 --seed 1 --backend cpu
# optional: --stochastic  --hidden 128
# optional safety guard (recommended for long games): hand moves to the classical
# teacher while tallest column >=12 or holes >=8, release at <=8 / <=4.
# Triggering earlier (12/8) survives far longer than the 14/10 default: on seed
# 7002 it turned a ~48k death into 1,000,000+ pieces (68,807,820, cap hit).
# The teacher hands control back only when tallest <=8 and holes <=4; tighten
# that with --guard-release-height / --guard-release-holes (e.g. 6/2 keeps the
# teacher in charge longer).
# Takeover at 10/6 beats 12/8 on the weakest seed: seed 7002 capped alive at
# 500,000 pieces (30,515,080, ~61 points/piece) where 12/8 died at 415,098.
# --filter-risk / --filter-mask are a non-latching alternative: the actor keeps
# playing, but any pick that leaves tallest >= 12 or holes > 6 without a clear
# (or adds a hole at the cap) is either masked out (--filter-mask: choose the
# best safe option) or replaced by the teacher's placement. Density stays near
# the actor's (seed 5005: 73.8/pc at 20k), but per-decision filtering cannot
# stop slow hole accumulation: seed 5005 died at 131,560 pieces (9.6M) where
# the sticky 12/8 guard survived ~6M pieces. Use the latch guard for long runs.
./build/tetris_ai_eval --ckpt ckpt_best_u673 --hidden 256 --state-features zero \
  --guard --guard-height 12 --guard-holes 8 --max-pieces 100000 --games 1 --seed 7002
# teacher-only mode (--heuristic, no --ckpt): no network, classical placement only.
# seed 5002 survived 50,000,000 pieces with zero deaths (1,060,887,140 points,
# ~21.2 points/piece, ~1,040 pieces/s); longevity is bounded only by
# --max-pieces, which makes it the fastest score accumulator (the 50M run's
# 1.06B points still stands as the teacher benchmark).
./build/tetris_ai_eval --heuristic --max-pieces 1000000 --games 1 --seed 5002
```

One line per game (score first): `score=... lines=... pieces_placed=... seed=... survived=... death_piece=...`  
Ends with `summary mean_score=... mean_lines=... mean_pieces=...`.

#### Resumable multi-day runs (crash-safe)

`--state-ckpt FILE` checkpoints the exact game state (board, 7-bag RNG
position, active piece, counters, guard latch) every `--save-every` pieces
(default 1,000,000) and **resumes from FILE if it exists** — verified
bit-identical (a 30k checkpoint resumed to 60k matches a straight 60k run
exactly). One game per state file (`--games` is forced to 1).

`scripts/eval_resume.sh` wraps this in a watchdog loop: if the process dies
without a final `score=` line it restarts from the last checkpoint; a finished
game (death or cap) ends the loop. Bump `MAXP` and relaunch to continue a
capped game from where it stopped — the state file is kept. Only a `score=`
line printed after this invocation's `[wrapper] invocation start` marker counts
as the result, so appending to an old log is safe; finals are also timestamped
into `logs/best_history.log` (override with `LABEL` / `HISTORY`).
`bash scripts/campaign_status.sh` prints one screen for the running campaigns
(last progress, state mtimes, launchd agents, record comparison).

#### Record hunt (seed hunter, currently paused)

The old model record 426,204,840 was set by `ckpt_best_auto`, which is behaviorally
identical to `ckpt_bc_ppo` (update 802): both produce the exact same trajectory on
a fixed seed (verified 2026-12-01, seed 5016 / 2,000 pieces -> score 133,740,
797 lines) + the 12/8 latch guard on seed 5005: 5,974,009 pieces until
natural death, a steady 70-72 points/piece. With that config survival is decided
almost entirely by the seed (5001-5016 swept: 32K to 5.97M pieces at unchanged
density), which is why seed search was used before the model-first pivot. It is
now **paused** in favour of distillation (see above): the distilled student
already beats the hunted record by 2.5x from a single seed. The machinery is
kept for future use:

* `scripts/seed_hunt.sh` walks untried seeds from a list file, one checkpoint per
  seed (`logs/state_hunt_g12_N.state`), appending outcomes to
  `logs/seed_hunt_ledger.log` — the ledger is a crash-safe cursor, so a restart
  skips completed seeds, and greedy runs are bit-reproducible so re-running a
  known seed is pure waste. Several instances run in parallel on disjoint lists
  (`logs/seed_hunt_seeds.txt` + `logs/seed_hunt_{b,c,d,e}_seeds.txt`, seeds
  5004/5017-5260), all sharing the one ledger. When a list is exhausted the
  hunter idles and re-reads it every 10 minutes, so new seeds need no restart.
* Guard tuning is closed: releasing earlier (release 10/6) died at 189,402
  pieces on seed 5005 where the 12/8 record twin survived 5,974,009; earlier
  engagement (10/6) and tighter release (6/2) are also worse. 12/8 latch is
  the canonical record config.
* `scripts/promote_record.sh` scans the ledger and hunter logs and promotes any
  run above the stored record: writes `logs/CHAMPION.md`, bumps `RECORD` in
  `scripts/campaign_status.sh` and appends the evidence to
  `logs/best_history.log`. The hourly launchd job `com.mingming.tetris-promote`
  runs it unattended, so a record found overnight is captured with evidence.
* `bash scripts/campaign_health.sh` flags a campaign log with no output for
  20 minutes (QoS starvation strikes silently) or a missing launchd agent; run
  it every session and after a reboot.
* `ckpt_bc_ppo_local` is the live self-play PPO output (update 1205 died at
  68,135 pieces on seed 5011); it has not beaten u802 yet and stays an
  exploration lane.
* The teacher (`--heuristic`, default weights) is the absolute score engine:
  ~21.4 points/piece deathless on seed 5002. The 500M-piece cap run (~10.6B
  points) is currently parked at 4.31M pieces in favor of one more hunter lane
  (`logs/state_teacher_5002.state`; restore by moving its plist back from
  `~/Library/LaunchAgents/tetris-disabled/`).

```bash
BIN=./build/tetris_ai_eval OUT=logs/eval_x.log STATE=logs/x.state MAXP=100000000 \
ARGS="--ckpt ckpt_dagger1_iter4 --hidden 256 --state-features zero --backend cpu \
      --seed 7002 --guard --guard-height 12 --guard-holes 8 --games 1" \
bash scripts/eval_resume.sh
```

Scores are 64-bit, so multi-billion (100M+ piece) runs cannot overflow.

CMake (needs LibTorch): extra target `tetris_ai_eval`.

## Step-driven web demo

Live at <https://tetris.esrrhs.xyz>. Opening the page starts the policy
automatically — no button click needed. Append `?auto=0` to disable autoplay
for stepping / manual play; the pause button turns it off too. A fresh game,
leaving manual mode or reloading resumes it.

The browser drives the game one request at a time: `POST /api/game/step` performs
one placement decision and returns the full frame sequence of that piece, which
the Canvas frontend replays (rotate → shift → row-by-row drop → lock → line flash).
The layering mirrors `doudizhu_ai/server`: **rules and neural inference stay in C++,
Lua (fakelua) only does HTTP routing, sessions and argument shaping**.
`server/host/` is a thin C++ host registering `tetris.*` native functions;
`server/lua/` holds lifecycle / routing / sessions; `server/static/` is a plain
HTML/CSS/JS frontend with no build step. A zero-dependency C++ server (`src/server/`)
is kept for Windows / MinGW, sharing the same state DTO and HTTP contract.

The deploy box has no LibTorch, so `server/tools/export_actor.py` exports
`ckpt_bc_ppo/actor.pt` to `actor.bin`, evaluated by the dependency-free MLP in
`src/server/lite_actor.cpp`. Production therefore runs the real trained Actor
(10/10 survival over 100000 pieces), not the heuristic teacher.

```bash
cd server
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release -DFAKELUA_PREFIX=/usr/local
cmake --build host/build -j2
TETRIS_PORT=8080 LD_LIBRARY_PATH=/usr/local/lib ./host/build/tetris_server lua
# open http://127.0.0.1:8080
python3 server/tests/api_test.py --base-url http://127.0.0.1:8080   # 36 contract cases
```

See [`server/API.md`](server/API.md) for the contract and [`server/README.md`](server/README.md)
for build, smoke check and production deployment (Nginx + systemd + rsync).

## Layout

```
tetris_ai/
  CMakeLists.txt
  README.md
  README_zh.md
  src/tetris/     # core + features + env + heuristic teacher
  src/algo/       # PPO GAE / rollout (Torch)
  src/torch_nn/   # Actor Critic PPOLearner tensor_bridge
  src/train.cpp   # training entry
  src/pretrain.cpp# DAgger imitation entry
  src/eval.cpp    # external eval entry
  src/server/     # session/DTO, policy + lite_actor; legacy zero-dep HTTP (main/http)
  src/demo/       # ASCII demo
  server/host/    # fakelua C++ host (production)
  server/lua/     # lifecycle, HTTP routing, session metadata
  server/         # static/ frontend, tools/export_actor.py, API.md, README.md, tests/
  tests/          # gtest
```

## Notes

- C++ core layout mirrors PerfectDouCPP: `src/<domain>/` + `algo/` + `torch_nn/` + CMake + gtest.
- Rotation is intentionally simple for RL; full SRS / 20+2 buffer rows can be added later if needed.
