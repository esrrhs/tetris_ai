#include "tetris/game.h"

#include "tetris/shapes.h"

namespace tetris {

Game::Game(int64_t seed) : bag_(seed), seed_(seed) {}

Observation Game::Observe() const {
  Observation obs;
  obs.board = board_.cells;
  if (piece_) {
    obs.has_piece = true;
    obs.piece_type = piece_->type;
    obs.rot = piece_->rot;
    obs.x = piece_->x;
    obs.y = piece_->y;
  }
  return obs;
}

Result Game::Step(std::span<const Op> ops) {
  Result res;
  if (done_) {
    res.done = true;
    res.obs = Observe();
    res.info.score = score_;
    res.info.lines_cleared = 0;
    return res;
  }

  bool spawned = false;
  bool locked = false;
  bool hard_dropped = false;
  int lines_cleared = 0;
  int score_gain = 0;
  std::optional<PieceType> stepPiece;  // piece this step spawned or moved

  // --- spawn if needed ---
  if (!piece_) {
    PieceType t = bag_.Next();
    Point origin = SpawnOrigin(t);
    if (!board_.Fits(t, 0, origin.x, origin.y)) {
      done_ = true;
      res.done = true;
      res.obs = Observe();
      res.info = Info{.score = score_, .locked = false, .spawned = false};
      res.info.piece_id = t;  // the colliding piece was consumed
      return res;
    }
    piece_ = ActivePiece{t, 0, origin.x, origin.y};
    stepPiece = t;
    spawned = true;
    res.info.spawned = true;
    res.info.piece_id = t;
    res.info.has_piece = true;
  } else {
    stepPiece = piece_->type;
  }

  // --- apply ops ---
  for (Op op : ops) {
    if (!piece_) break;
    switch (op) {
      case Op::Left:
        TryMove(-1, 0);
        break;
      case Op::Right:
        TryMove(1, 0);
        break;
      case Op::RotateCW:
        TryRotate(1);
        break;
      case Op::RotateCCW:
        TryRotate(-1);
        break;
      case Op::HardDrop:
        while (TryMove(0, 1)) {
        }
        hard_dropped = true;
        break;
    }
  }

  // --- gravity or lock after hard drop ---
  if (piece_) {
    if (hard_dropped) {
      int score_before = score_;
      lines_cleared = LockPiece();
      score_gain = score_ - score_before;
      locked = true;
    } else {
      if (!TryMove(0, 1)) {
        int score_before = score_;
        lines_cleared = LockPiece();
        score_gain = score_ - score_before;
        locked = true;
      }
    }
  }

  // Raw Game API reward stays lines-cleared; Env RL reward uses score_gain.
  res.reward = static_cast<double>(lines_cleared);
  res.done = done_;
  res.obs = Observe();
  res.info = Info{
      .lines_cleared = lines_cleared,
      .score = score_,
      .score_gain = score_gain,
      .combo = combo_,
      .has_piece = piece_.has_value(),
      .locked = locked,
      .spawned = spawned,
      .hard_dropped = hard_dropped,
  };
  // The trailing aggregate Info assignment resets piece_id; restore it for
  // steps where the piece locked (piece_ is already reset) — otherwise
  // spawn-and-instant-lock steps would report the default I.
  if (piece_) {
    res.info.piece_id = piece_->type;
  } else if (stepPiece) {
    res.info.piece_id = *stepPiece;
  }
  return res;
}

bool Game::TryMove(int dx, int dy) {
  if (!piece_) return false;
  int nx = piece_->x + dx;
  int ny = piece_->y + dy;
  if (!board_.Fits(piece_->type, piece_->rot, nx, ny)) return false;
  piece_->x = nx;
  piece_->y = ny;
  return true;
}

bool Game::TryRotate(int dir) {
  if (!piece_) return false;
  if (piece_->type == PieceType::O) return true;  // O is invariant
  int nrot = (piece_->rot + dir + 4) % 4;
  for (const Point& k : kKickOffsets) {
    int nx = piece_->x + k.x;
    int ny = piece_->y + k.y;
    if (board_.Fits(piece_->type, nrot, nx, ny)) {
      piece_->rot = nrot;
      piece_->x = nx;
      piece_->y = ny;
      return true;
    }
  }
  return false;
}

int Game::LockPiece() {
  ActivePiece p = *piece_;
  board_.Lock(p.type, p.rot, p.x, p.y);
  ++pieces_;
  int cleared = board_.ClearLines();
  lines_ += cleared;
  if (cleared > 0) {
    // combo_ is previous streak length (0 = first clear → no combo bonus).
    score_ += LineScore(cleared) + ComboBonus(combo_);
    combo_ += 1;
  } else {
    combo_ = 0;
  }
  piece_.reset();
  return cleared;
}

void Game::SaveState(std::ostream& os) const {
  os << "tetris_game_state 1\n";
  os << score_ << ' ' << lines_ << ' ' << pieces_ << ' ' << combo_ << ' '
     << (done_ ? 1 : 0) << ' ' << seed_ << '\n';
  os << (piece_ ? 1 : 0);
  if (piece_) {
    os << ' ' << static_cast<int>(piece_->type) << ' ' << piece_->rot << ' '
       << piece_->x << ' ' << piece_->y;
  }
  os << '\n';
  for (int y = 0; y < kBoardHeight; ++y) {
    for (int x = 0; x < kBoardWidth; ++x) {
      os << static_cast<int>(board_.cells[static_cast<size_t>(y)]
                                         [static_cast<size_t>(x)])
         << ' ';
    }
  }
  os << '\n';
  bag_.SaveState(os);
}

bool Game::LoadState(std::istream& is) {
  std::string tag;
  int ver = 0;
  if (!(is >> tag >> ver) || tag != "tetris_game_state" || ver != 1) {
    return false;
  }
  int done = 0;
  if (!(is >> score_ >> lines_ >> pieces_ >> combo_ >> done >> seed_)) {
    return false;
  }
  done_ = done != 0;
  int hasPiece = 0;
  if (!(is >> hasPiece)) return false;
  if (hasPiece) {
    int type = 0, rot = 0, x = 0, y = 0;
    if (!(is >> type >> rot >> x >> y)) return false;
    if (type < 0 || type >= static_cast<int>(PieceType::Count)) return false;
    piece_ = ActivePiece{static_cast<PieceType>(type), rot, x, y};
  } else {
    piece_.reset();
  }
  for (int y = 0; y < kBoardHeight; ++y) {
    for (int x = 0; x < kBoardWidth; ++x) {
      int v = 0;
      if (!(is >> v)) return false;
      board_.cells[static_cast<size_t>(y)][static_cast<size_t>(x)] =
          static_cast<Cell>(v);
    }
  }
  return bag_.LoadState(is);
}

}  // namespace tetris
