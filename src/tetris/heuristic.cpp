#include "tetris/heuristic.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace tetris {
namespace {

// Dellacherie-style weights. Overridable for teacher search experiments:
//   TETRIS_H_WEIGHTS="landing,eroded,rowTrans,colTrans,holes,wells,maxHeight"
// (parsed once; empty/invalid → defaults). Density-vs-survival trade-offs can
// then be swept with `--heuristic` without rebuilding.
struct Weights {
  double landing = -4.500158825;
  double eroded = 3.418126810;
  double rowTrans = -3.217888286;
  double colTrans = -9.348695305;
  double holes = -7.899265427;
  double wells = -3.385597225;
  double maxHeight = -0.30;
};

const Weights& GetWeights() {
  static const Weights w = [] {
    Weights d;
    const char* e = std::getenv("TETRIS_H_WEIGHTS");
    if (e && *e) {
      double v[7];
      if (std::sscanf(e, "%lf,%lf,%lf,%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2],
                      &v[3], &v[4], &v[5], &v[6]) == 7) {
        d.landing = v[0];
        d.eroded = v[1];
        d.rowTrans = v[2];
        d.colTrans = v[3];
        d.holes = v[4];
        d.wells = v[5];
        d.maxHeight = v[6];
      }
    }
    return d;
  }();
  return w;
}

// Optional score-seeking / lookahead terms (off by default so the classic
// teacher stays bit-identical):
//   TETRIS_H_SCORE=W  add W * (real LineScore+ComboBonus gained this lock)
//   TETRIS_H_CONT=W   enable 2-ply continuation with weight W (0 = disabled)
struct ScoreTerms {
  double wScore = 0;
  double wCont = 0;
  double wTetris = 0;  // weight on squared clean-well depth (tetris readiness)
};

const ScoreTerms& GetScoreTerms() {
  static const ScoreTerms s = [] {
    ScoreTerms d;
    if (const char* e = std::getenv("TETRIS_H_SCORE")) d.wScore = std::atof(e);
    if (const char* e = std::getenv("TETRIS_H_CONT")) d.wCont = std::atof(e);
    if (const char* e = std::getenv("TETRIS_H_TETRIS")) d.wTetris = std::atof(e);
    return d;
  }();
  return s;
}

struct Feats {
  double rowTrans = 0;
  double colTrans = 0;
  double holes = 0;
  double wells = 0;
  double maxHeight = 0;
};

Feats EvalBoard(const Board& b) {
  Feats f;
  const auto& c = b.cells;
  for (int y = 0; y < kBoardHeight; ++y) {
    int prev = 1;  // left border counts as filled
    for (int x = 0; x < kBoardWidth; ++x) {
      int cur = c[static_cast<size_t>(y)][static_cast<size_t>(x)] != 0 ? 1 : 0;
      if (cur != prev) ++f.rowTrans;
      prev = cur;
    }
    if (prev == 0) ++f.rowTrans;  // right border
  }
  for (int x = 0; x < kBoardWidth; ++x) {
    int prev = 1;  // top border counts as filled
    bool seen = false;
    for (int y = 0; y < kBoardHeight; ++y) {
      int cur = c[static_cast<size_t>(y)][static_cast<size_t>(x)] != 0 ? 1 : 0;
      if (cur != prev) ++f.colTrans;
      prev = cur;
      if (cur) {
        seen = true;
      } else if (seen) {
        ++f.holes;
      }
    }
    if (prev == 0) ++f.colTrans;  // bottom border

    // Well sums: consecutive empty cells with both neighbours filled.
    int depth = 0;
    for (int y = 0; y < kBoardHeight; ++y) {
      bool leftFilled =
          (x == 0) || (c[static_cast<size_t>(y)][static_cast<size_t>(x - 1)] != 0);
      bool rightFilled = (x == kBoardWidth - 1) ||
                         (c[static_cast<size_t>(y)][static_cast<size_t>(x + 1)] != 0);
      if (c[static_cast<size_t>(y)][static_cast<size_t>(x)] == 0 && leftFilled &&
          rightFilled) {
        ++depth;
        f.wells += depth;
      } else {
        depth = 0;
      }
    }
  }
  for (int y = 0; y < kBoardHeight; ++y) {
    for (int x = 0; x < kBoardWidth; ++x) {
      if (c[static_cast<size_t>(y)][static_cast<size_t>(x)] != 0) {
        f.maxHeight = std::max(f.maxHeight, double(kBoardHeight - y));
        break;
      }
    }
  }
  return f;
}

}  // namespace

namespace {

double CleanWellDepth(const Board& b);

// Weighted value of one locked placement (board quality + optional score gain).
double LockValue(const Game& sim, const Result& r, int landing_y) {
  Feats f = EvalBoard(sim.board());
  const double landingHeight = double(kBoardHeight - landing_y);
  const double eroded = double(r.info.lines_cleared) * 4.0;
  const Weights& w = GetWeights();
  double s = w.landing * landingHeight + w.eroded * eroded +
             w.rowTrans * f.rowTrans + w.colTrans * f.colTrans +
             w.holes * f.holes + w.wells * f.wells + w.maxHeight * f.maxHeight;
  const double wScore = GetScoreTerms().wScore;
  if (wScore != 0.0) s += wScore * double(r.info.score_gain);
  const double wTetris = GetScoreTerms().wTetris;
  if (wTetris != 0.0) {
    const double d = CleanWellDepth(sim.board());
    s += wTetris * d * d;
  }
  return s;
}

}  // namespace

double HeuristicOptionScore(const Game& g, const LegalOption& opt) {
  Game sim = g;
  Result r = sim.Step(opt.ops);
  if (r.done) return -1e9;

  double s = LockValue(sim, r, opt.landing_y);

  // One-step lookahead: if the next piece cannot spawn, this placement kills.
  Game next = sim;
  next.Step();
  if (next.Done()) s -= 1e8;

  // Optional 2-ply continuation: value of the best follow-up placement with
  // the actual next piece, so the teacher can trade a small immediate gain
  // for a richer next lock (e.g. keeping a well open for a tetris).
  const double wCont = GetScoreTerms().wCont;
  if (wCont != 0.0 && !next.Done()) {
    std::vector<LegalOption> opts2 = LegalOptions(next);
    double best2 = -std::numeric_limits<double>::infinity();
    for (const auto& o2 : opts2) {
      Game s2 = next;
      Result r2 = s2.Step(o2.ops);
      if (r2.done) continue;
      double v2 = LockValue(s2, r2, o2.landing_y);
      Game spawn3 = s2;
      spawn3.Step();
      if (spawn3.Done()) v2 -= 1e8;
      best2 = std::max(best2, v2);
    }
    if (best2 == -std::numeric_limits<double>::infinity())
      s -= 1e8;  // no survivable follow-up
    else
      s += wCont * best2;
  }
  return s;
}

namespace {

// Depth of the deepest clean well touching the floor: a column of empty cells
// whose two neighbours are filled on every one of those rows.
double CleanWellDepth(const Board& b) {
  const auto& c = b.cells;
  int best = 0;
  for (int x = 0; x < kBoardWidth; ++x) {
    int d = 0;
    for (int y = kBoardHeight - 1; y >= 0; --y) {
      if (c[static_cast<size_t>(y)][static_cast<size_t>(x)] != 0) break;
      const bool l = (x == 0) ||
                     (c[static_cast<size_t>(y)][static_cast<size_t>(x - 1)] != 0);
      const bool r = (x == kBoardWidth - 1) ||
                     (c[static_cast<size_t>(y)][static_cast<size_t>(x + 1)] != 0);
      if (!(l && r)) break;
      ++d;
    }
    if (d > best) best = d;
  }
  return double(best);
}

double BoardOnlyValue(const Board& b) {
  Feats f = EvalBoard(b);
  const Weights& w = GetWeights();
  double s = w.rowTrans * f.rowTrans + w.colTrans * f.colTrans +
             w.holes * f.holes + w.wells * f.wells + w.maxHeight * f.maxHeight;
  const double wTetris = GetScoreTerms().wTetris;
  if (wTetris != 0.0) {
    const double d = CleanWellDepth(b);
    s += wTetris * d * d;
  }
  return s;
}

struct BeamNode {
  int root;    // index into the caller's option list
  double acc;  // cumulative score gained along the path
  Game game;   // state after the next piece has spawned
  double value;
  BeamNode(int r, double a, const Game& g, double v)
      : root(r), acc(a), game(g), value(v) {}
};

void ExpandNode(const BeamNode& n, std::vector<BeamNode>& out) {
  std::vector<LegalOption> opts = LegalOptions(n.game);
  for (const auto& o : opts) {
    Game sim = n.game;
    Result r = sim.Step(o.ops);
    if (r.done) continue;
    Game sp = sim;
    sp.Step();  // spawn after the lock
    if (sp.Done()) continue;
    out.emplace_back(n.root, n.acc + double(r.info.score_gain), sp,
                     n.acc + double(r.info.score_gain) + BoardOnlyValue(sp.board()));
  }
}

}  // namespace

int BeamBestOption(const Game& g, const std::vector<LegalOption>& options,
                   int width, int depth) {
  if (options.empty() || width < 1 || depth < 1) return -1;
  std::vector<BeamNode> cur;
  cur.reserve(options.size());
  for (size_t i = 0; i < options.size(); ++i) {
    Game sim = g;
    Result r = sim.Step(options[i].ops);
    if (r.done) continue;
    Game sp = sim;
    sp.Step();
    if (sp.Done()) continue;
    cur.emplace_back(static_cast<int>(i), double(r.info.score_gain), sp,
                     double(r.info.score_gain) + BoardOnlyValue(sp.board()));
  }
  if (cur.empty()) return -1;
  auto byValue = [](const BeamNode& a, const BeamNode& b) {
    return a.value > b.value;
  };
  if (static_cast<int>(cur.size()) > width) {
    std::partial_sort(cur.begin(), cur.begin() + width, cur.end(), byValue);
    cur.erase(cur.begin() + width, cur.end());
  }
  BeamNode best = cur.front();
  for (int level = 1; level < depth; ++level) {
    std::vector<BeamNode> next;
    next.reserve(cur.size() * 32);
    for (const auto& n : cur) ExpandNode(n, next);
    if (next.empty()) break;
    if (static_cast<int>(next.size()) > width) {
      std::partial_sort(next.begin(), next.begin() + width, next.end(), byValue);
      next.erase(next.begin() + width, next.end());
    }
    cur.swap(next);
    if (cur.front().value > best.value) best = cur.front();
  }
  return best.root;
}

int HeuristicBestOption(const Game& g,
                        const std::vector<LegalOption>& options) {
  if (options.empty()) return -1;
  if (const char* bw = std::getenv("TETRIS_H_BEAM")) {
    const int width = std::atoi(bw);
    if (width > 0) {
      int depth = 4;
      if (const char* bd = std::getenv("TETRIS_H_BEAM_DEPTH"))
        depth = std::atoi(bd);
      const int b = BeamBestOption(g, options, width, depth);
      return b >= 0 ? b : 0;
    }
  }
  int best = 0;
  double bestScore = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < options.size(); ++i) {
    const double s = HeuristicOptionScore(g, options[i]);
    if (s > bestScore) {
      bestScore = s;
      best = static_cast<int>(i);
    }
  }
  return best;
}

}  // namespace tetris
