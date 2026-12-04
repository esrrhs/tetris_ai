// External evaluation on the built-in Env (no separate game server).
//
// Primary metric: score (and lines) after playing up to maxPieces locks
// (e.g. 1000 / 10000). If the agent dies earlier, stop and report score at death.
//
// Secondary fields:
//   death_piece = K + 1 when spawn fails after K locks; -1 if survived to cap.
//   survived / hit_cap = true iff pieces_placed reached maxPieces without Done.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tetris/env.h"
#include "torch_nn/models.h"

namespace algo {

struct EvalConfig {
  int maxPieces = 1000;     // hard cap on successful locks (horizon)
  bool greedy = true;       // true: argmax over legal logits; false: sample
  uint64_t seed = 1;        // Env Reset seed (also seeds stochastic RNG)
  bool useHeuristic = false;  // ignore the actor, play with the classical teacher
  // Guard: when the board is dangerous, override the policy with the heuristic
  // teacher to avoid a catastrophic placement (greedy policy has rare traps).
  bool guard = false;
  int guardMaxHeight = 14;  // trigger when tallest column >= this
  float guardHoles = 10.f;  // trigger when total holes >= this
  // Once triggered, stay on the teacher until the board is back to safe levels
  // (avoids policy/teacher oscillation that can itself top out).
  int guardReleaseHeight = 8;
  float guardReleaseHoles = 4.f;
  // Risk filter: after the actor picks a placement, substitute the teacher's
  // choice when that placement does not clear lines and leaves a risky board
  // (post-lock holes/tallest over the thresholds, or adds a hole while already
  // near the hole cap). Acts per decision instead of latching like the guard,
  // so the actor keeps playing while the stack stays capped.
  bool filterRisk = false;
  int filterTallest = 12;
  float filterHoles = 6.f;
  // Mask mode: instead of substituting the teacher's pick after the fact,
  // drop risky options from the actor's choice set (teacher only when every
  // option is risky). Lets the actor maximise score among safe placements.
  bool filterMask = false;
  // Long-run checkpointing: when non-empty, the full game/guard/RNG state is
  // written here every `saveEvery` pieces and loaded on start (resume).
  std::string stateFile;
  int saveEvery = 1000000;  // pieces between writes (0 disables saving)
  // When non-empty, also dump a numbered game-state snapshot here every
  // `saveEvery` pieces (training-curriculum harvest; no resume semantics).
  std::string snapDir;
  tetris::EnvRewardConfig reward{};  // shaping unused for metrics; lines/score from Game
};

struct EvalResult {
  int64_t seed = 0;
  int64_t score = 0;        // headline: Game::Score at end (death or cap)
  int lines = 0;            // headline: Game::Lines at end
  int pieces_placed = 0;    // successful locks (Game::PiecesPlaced)
  int death_piece = -1;     // K+1 on death; -1 if survived to maxPieces
  bool survived = false;    // true iff hit maxPieces without Done
  bool hit_cap = false;     // alias of survived
  bool done = false;        // Env/Game Done at end
  int decisions = 0;        // agent placement steps taken
  int filter_overrides = 0; // actor choices replaced by the risk filter
};

// Play one game with actor on built-in Env. Cap enforced inside the loop:
// stop when Done OR pieces_placed >= maxPieces (after a Step).
EvalResult evaluateGame(torch_nn::Actor& actor, const EvalConfig& cfg);

// Machine-readable one-liner; leads with score= / lines=.
std::string formatEvalLine(const EvalResult& r);

}  // namespace algo
