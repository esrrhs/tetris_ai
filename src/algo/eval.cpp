#include "algo/eval.h"
#include <array>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

#include "algo/ppo.h"
#include "tetris/features.h"
#include "tetris/heuristic.h"

namespace algo {

EvalResult evaluateGame(torch_nn::Actor& actor, const EvalConfig& cfg) {
  torch::InferenceMode no_grad;
  actor->eval();

  EvalConfig local = cfg;
  if (local.maxPieces < 1) local.maxPieces = 1;

  tetris::Env env(local.reward);
  std::mt19937_64 rng(local.seed ^ 0xA5A5A5A5ULL);

  EvalResult out;
  out.seed = static_cast<int64_t>(local.seed);

  bool guarding = false;  // sticky safety-guard state

  if (!local.stateFile.empty()) {
    std::ifstream in(local.stateFile);
    std::string evalTag;
    int evalVer = 0;
    if (in && env.mutable_game().LoadState(in) &&
        (in >> evalTag >> evalVer) && evalTag == "eval_state" && evalVer == 1) {
      int g = 0;
      if ((in >> g >> out.decisions >> rng)) {
        guarding = g != 0;
        out.seed = env.game().Seed();
        std::fprintf(stderr,
                     "[resume] state=%s seed=%lld pieces=%lld score=%lld "
                     "guarding=%d decisions=%d\n",
                     local.stateFile.c_str(),
                     static_cast<long long>(out.seed),
                     static_cast<long long>(env.game().PiecesPlaced()),
                     static_cast<long long>(env.game().Score()),
                     guarding ? 1 : 0, out.decisions);
      }
    } else {
      in.close();
      env.Reset(static_cast<int64_t>(local.seed));
    }
  } else {
    env.Reset(static_cast<int64_t>(local.seed));
  }

  const auto t0 = std::chrono::steady_clock::now();
  int64_t lastTick = env.game().PiecesPlaced();
  int64_t nextSave = lastTick + (local.saveEvery > 0 ? local.saveEvery : 0);

  auto saveState = [&]() {
    if (local.stateFile.empty() || local.saveEvery <= 0) return;
    std::string tmp = local.stateFile + ".tmp";
    {
      std::ofstream os(tmp, std::ios::trunc);
      if (!os) return;
      env.game().SaveState(os);
      os << "eval_state 1\n"
         << (guarding ? 1 : 0) << ' ' << out.decisions << '\n'
         << rng << '\n';
    }
    std::rename(tmp.c_str(), local.stateFile.c_str());
  };

  while (!env.Done() && env.game().PiecesPlaced() < local.maxPieces) {
    auto options = env.LegalOptions();
    if (options.empty()) {
      // No legal placement: hard-drop fallback via Env::Step(-1) path.
      auto step = env.Step(0);
      out.decisions += 1;
      if (step.done) break;
      if (env.game().PiecesPlaced() >= local.maxPieces) break;
      continue;
    }

    const int n = static_cast<int>(options.size());

    bool useHeuristic = local.useHeuristic;
    if (!useHeuristic && local.guard) {
      tetris::BoardMetrics m = tetris::ComputeBoardMetrics(env.game().board());
      float tallest = 0.f;
      for (float h : m.heights) tallest = std::max(tallest, h);
      if (tallest >= static_cast<float>(local.guardMaxHeight) ||
          m.holes >= local.guardHoles) {
        guarding = true;
      } else if (guarding &&
                 tallest <= static_cast<float>(local.guardReleaseHeight) &&
                 m.holes <= local.guardReleaseHoles) {
        guarding = false;
      }
      useHeuristic = guarding;
    }

    int chosen = 0;
    if (useHeuristic) {
      chosen = tetris::HeuristicBestOption(env.game(), options);
      if (chosen < 0) chosen = 0;
    } else {
      std::array<float, tetris::kStateSize> state{};
      env.EncodeActorState(state);

      auto stateT = torch::from_blob(state.data(), {1, tetris::kStateSize},
                                     torch::kFloat32);
      auto actFeat = torch::empty({n, tetris::kActionFeatSize}, torch::kFloat32);
      float* af = actFeat.data_ptr<float>();
      for (int a = 0; a < n; ++a) {
        std::memcpy(af + a * tetris::kActionFeatSize, options[a].feature.data(),
                    tetris::kActionFeatSize * sizeof(float));
      }

      torch::Tensor row = actor->actionLogits(stateT, actFeat);

      // Risk analysis of every option (post-lock metrics live in the feature).
      // safe[a]=0 means: no line clear and the resulting stack is at/over the
      // cap (or a hole is added at the cap). Used to mask the choice set or to
      // fall back to the teacher when nothing safe is left.
      std::vector<char> safe;
      bool anySafe = false;
      if (local.filterRisk) {
        safe.assign(static_cast<size_t>(n), 1);
        for (int a = 0; a < n; ++a) {
          const auto& opt = options[static_cast<size_t>(a)];
          const auto& f = opt.feature;
          float tallestPost = 0.f;
          for (int k = 0; k < tetris::kBoardWidth; ++k)
            tallestPost = std::max(tallestPost, f[static_cast<size_t>(k)] * 20.f);
          const float holesPost = f[10] * 100.f;  // after.holes / 100
          const float dHoles = f[15] * 40.f;      // (after-before).holes / 40
          const bool risky =
              opt.lines_cleared == 0 &&
              (holesPost > local.filterHoles ||
               tallestPost >= static_cast<float>(local.filterTallest) ||
               (dHoles > 0.5f && holesPost >= local.filterHoles - 1.f));
          safe[static_cast<size_t>(a)] = risky ? 0 : 1;
          anySafe = anySafe || !risky;
        }
      }
      const bool maskActive = local.filterRisk && local.filterMask && anySafe;

      std::vector<float> logitBuf(static_cast<size_t>(n));
      {
        const float* rp = row.contiguous().data_ptr<float>();
        std::memcpy(logitBuf.data(), rp, sizeof(float) * static_cast<size_t>(n));
        if (maskActive)
          for (int a = 0; a < n; ++a)
            if (!safe[static_cast<size_t>(a)]) logitBuf[static_cast<size_t>(a)] = -1e30f;
      }

      if (local.greedy) {
        // First-max wins, same tie-break as the element loop.
        chosen = 0;
        for (int a = 1; a < n; ++a)
          if (logitBuf[static_cast<size_t>(a)] >
              logitBuf[static_cast<size_t>(chosen)])
            chosen = a;
      } else {
        std::vector<float> probBuf(static_cast<size_t>(n));
        maskedSoftmax(logitBuf.data(), n, probBuf.data());
        float u = std::uniform_real_distribution<float>(0.f, 1.f)(rng);
        float cum = 0.f;
        chosen = n - 1;
        for (int a = 0; a < n; ++a) {
          cum += probBuf[static_cast<size_t>(a)];
          if (u <= cum) {
            chosen = a;
            break;
          }
        }
      }

      if (local.filterRisk && !maskActive &&
          !safe[static_cast<size_t>(chosen)]) {
        const int th = tetris::HeuristicBestOption(env.game(), options);
        if (th >= 0 && th != chosen) {
          chosen = th;
          out.filter_overrides += 1;
        }
      }
    }

    auto step = env.Step(options[static_cast<size_t>(chosen)]);
    out.decisions += 1;
    (void)step;

    {
      int64_t placed = env.game().PiecesPlaced();
      if (placed - lastTick >= 10000) {
        lastTick = placed;
        double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
        std::fprintf(stderr,
                     "[progress] seed=%lld pieces=%lld score=%lld lines=%d "
                     "%.0f pcs/s\n",
                     static_cast<long long>(out.seed),
                     static_cast<long long>(placed),
                     static_cast<long long>(env.game().Score()),
                     env.game().Lines(),
                     secs > 0 ? placed / secs : 0.0);
      }
    }

    if (nextSave > 0 && env.game().PiecesPlaced() >= nextSave) {
      saveState();
      if (!local.snapDir.empty()) {
        char name[256];
        std::snprintf(name, sizeof(name), "state_%lld_%lld.state",
                      static_cast<long long>(out.seed),
                      static_cast<long long>(env.game().PiecesPlaced()));
        std::string path = local.snapDir + "/" + name;
        std::ofstream os(path, std::ios::trunc);
        if (os) env.game().SaveState(os);
      }
      nextSave = env.game().PiecesPlaced() + local.saveEvery;
    }

    // Cap check after each lock/spawn step (PiecesPlaced is locks so far).
    if (env.Done()) break;
    if (env.game().PiecesPlaced() >= local.maxPieces) break;
  }

  out.pieces_placed = env.game().PiecesPlaced();
  out.lines = env.game().Lines();
  out.score = env.game().Score();
  out.done = env.Done();

  if (out.done) {
    // Died attempting spawn of piece (pieces_placed + 1).
    out.death_piece = out.pieces_placed + 1;
    out.survived = false;
    out.hit_cap = false;
  } else {
    // Stopped by maxPieces cap (or empty options without done — treat as cap).
    out.death_piece = -1;
    out.survived = (out.pieces_placed >= local.maxPieces);
    out.hit_cap = out.survived;
  }
  return out;
}

std::string formatEvalLine(const EvalResult& r) {
  // Headline metrics first: score / lines after up to N pieces (or death).
  std::ostringstream oss;
  oss << "score=" << r.score << " lines=" << r.lines
      << " pieces_placed=" << r.pieces_placed << " seed=" << r.seed
      << " survived=" << (r.survived ? "true" : "false")
      << " hit_cap=" << (r.hit_cap ? "true" : "false")
      << " done=" << (r.done ? "true" : "false")
      << " death_piece=" << r.death_piece
      << " decisions=" << r.decisions
      << " filter_overrides=" << r.filter_overrides;
  return oss.str();
}

}  // namespace algo
