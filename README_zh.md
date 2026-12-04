# tetris_ai

[![CI](https://github.com/esrrhs/tetris_ai/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/tetris_ai/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](https://github.com/esrrhs/tetris_ai)

[**English**](README.md) | [**中文说明**](README_zh.md)

C++ 实现的俄罗斯方块 **强化学习**（LibTorch）：actor 看到盘面与当前方块，每次决策给出
一个最终落点。规则与推理都在 C++；网页演示用零依赖 MLP 重新加载导出的网络。

## 演示模型 — `ckpt_bc_ppo`（update 2701）

10 万块训练视界，贪心评测，**不带守卫/教师**：

| 种子数 | 上限 | 存活 | 平均分 | 分/块 | 死亡 |
|---:|---:|---:|---:|---:|---:|
| 10（6001–6010） | 10 万块 | **10/10** | **7,135,010** | **71.35** | **0** |

单局 703.8 万–717.5 万分，平均 39,993 行 —— 每局都打满 10 万块，密度稳定在
71.3–71.7 分/块。权重：`hidden=256`、`state-features=zero`。

## Step 语义

1. 游戏时间 **只** 在调用 `Step(ops...)` 时前进。
2. 方块生成使用确定性种子的 **7-bag**，同一 seed 回放同一序列。
3. 下 **5 块** 是公开信息（预览栏 + 状态特征），预览不消耗 RNG。
4. 无活动方块时 `Step` 先生成一块；与已锁定格子重叠则 `Done=true`。否则应用
   ops，再重力下落 1 行。
5. 落不动的方块锁定并消行，**下一次** `Step` 才生成新方块。操作：
   `Left/Right/RotateCW/RotateCCW/HardDrop`（非法移动忽略，不报错）。

## 盘面、计分与特征

- 10×20 可见盘面，七种方块，4 态形状表 + 基础墙踢。
- 计分与经典规则一致：1/2/3/4 行 → 40/100/300/1200，连消加成 `40 × combo`；
  64 位累计，1 亿块以上不溢出。
- `kStateSize=270`：盘面 200 + 方块/旋转/坐标 13 + 高度 10 + 洞/起伏/聚合 3 +
  行/分 2 + 袋计数 7 + 下 5 块预览 35。Actor 的袋计数恒为 0（不偷看），
  Critic 额外可见当前袋剩余。
- `kActionFeatSize=18`：落点后高度 10 + 洞/起伏/聚合 3 + 消除行数 + 落点 y +
  Δ洞/Δ起伏/Δ聚合 3。

## C++ API

```cpp
#include "tetris/game.h"

tetris::Game g(seed);                       // 7-bag RNG seeded
tetris::Result r = g.Step({tetris::Op::Left, tetris::Op::RotateCW});
// r.obs 盘面+方块，r.reward 本次消行，r.done 结束，r.info 各类计数
std::cout << g.Render(true);                // ASCII
```

## 构建

核心 + 测试（无需 LibTorch）：

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/tetris_ai_demo                      # seed=42，40 步
```

把 `CMAKE_PREFIX_PATH` 指向 LibTorch 2.x 后，同一构建还会产出
`tetris_ai_train` / `tetris_ai_eval` / `tetris_ai_pretrain` / `tetris_ai_server`。
`--backend cuda|mps|cpu` 为显式选择；rollout 推理始终跑在 CPU 副本上。

## RL 设计

- **动作**：每次决策为当前方块选一个完整落点 `(rot, x)`；`LegalOptions()`
  枚举所有可硬降落点，actor 给每个 option 打分，评测取 argmax、训练按 masked
  softmax 采样。
- **奖励**：`lineCoef·(score_gain/40) + denseCoef·(φ_before−φ_after)
  + (done ? deathPenalty : survivalBonus)`，其中
  `φ = wH·高度 + wHole·洞数 + wBump·起伏`。所有学习奖励再乘以
  `TETRIS_REWARD_SCALE`（环境变量），保证 value head 条件数良好。
- **PPO**：GAE、clip、熵奖励、value loss、可选 KL 早停、截断处 `V(s_T)`
  bootstrap、历史联赛评估局（不写入学习 buffer）。

## 演示模型的训练配方（10 万块）

最终一轮从旧 `ckpt_bc_ppo`（u802）续训，每局上限 10 万块，不做深度状态课程，
每次 update 只打 1 局：

```bash
export TETRIS_REWARD_SCALE=0.01
./build/tetris_ai_train --resume ckpt_bc_ppo --out ckpt_ppo_long \
  --hidden 256 --state-features zero --backend cpu --threads 2 --games 1 \
  --max-steps 100000 --epochs 3 --mb 1024 --lr 2e-4 --ent 0.005 \
  --gamma 0.99999 --death-penalty -50000 --survival-bonus 1.0 \
  --updates 2701 --snapshot-every 1
```

- `gamma=0.99999` 的有效视野约 10 万步，与上限对齐。
- 每步 `survival-bonus=1.0`、死亡 `death-penalty=-50000`（乘 0.01 奖励尺度后
  约 +0.01 / −500），把"不死"变成显式目标。
- `scripts/train_local.sh` 把同一配方包成每段 5 个 update 的守护循环（崩溃回滚
  + 周期评估），默认参数即此配方。
- 内存：一局 10 万步的 rollout 约 0.5 GB，因此 `--games 1`；100 万步一局在
  8GB 机器上不可行。

这轮训练中，10 万块评估的密度从 520 万涨到 671–675 万（u2660 之后）；
快照 **u2701** 经无守卫 10×10 万块认证后定为演示模型
（`logs/eval_noguard_u2701_10x100k.log`）。

## 随仓库附带的权重

| 目录 | 来源 | 表现 |
|---|---|---|
| `ckpt_bc_ppo/` | 最终 10 万块 PPO（update **2701**） | **10/10 局打满 10 万块**，平均 **7,135,010** 分（71.35 分/块），0 死亡，无守卫；网页演示所用 |
| `ckpt_dagger1_iter4/` | 向启发式教师蒸馏 u802 冠军（一致率 91%），保留为"长寿命"历史模型 | 7,950 万块 / **17.589 亿分**（22.1 分/块，seed 7002，守卫 12/8，零死亡）——旧纪录 4.26 亿分的 4.1 倍 |

两者均为 `hidden=256`、`state-features=zero`；`ckpt_bc_ppo` 另含供无 Torch
服务器使用的 `actor.bin`。优化器状态与临时 checkpoint 不进 git。

## 评测

看最多 N 块内的分数/行数，死亡提前结束：

```bash
./build/tetris_ai_eval --ckpt ckpt_bc_ppo --hidden 256 --state-features zero \
  --backend cpu --max-pieces 100000 --games 10 --seed 6001
```

每局一行（`score=` 开头），末尾一行 `summary`。加 `--heuristic` 用经典教师
代替网络（5,000 万块零死亡、约 21.2 分/块，10.6 亿分的长寿命基准）。

可选安全开关（默认关闭，演示模型不需要）：`--guard --guard-height 12
--guard-holes 8` 在盘面危险时交给教师，`--filter-risk [--filter-mask]` 逐手
筛除危险落点。对 u2701 两者都会降低密度 —— 守卫反而造成唯一的 43,680 块死亡，
无守卫才是干净的 10/10。

长跑防崩溃：`--state-ckpt FILE --save-every N` 定期写入完整对局状态（盘面、
7-bag 位置、计数、守卫锁存），存在则精确续跑；`scripts/eval_resume.sh` 是
看门狗循环，异常退出自动从最近存档重启，直到产出最终 `score=` 行。

## 网页演示

线上：<https://tetris.esrrhs.xyz>。浏览器按 `POST /api/game/step` 一次请求
驱动一次落点决策；服务端返回整套运动帧（旋转 → 平移 → 下落 → 锁定 → 消行闪白），
Canvas 前端逐帧回放。JS 里没有规则，也没有推理。

- `server/host/` 注册 `tetris.*` 原生函数（fakelua 宿主）；`server/lua/` 负责
  HTTP 路由/会话；`server/static/` 是前端。
- 部署机没有 LibTorch，`server/tools/export_actor.py` 把
  `ckpt_bc_ppo/actor.pt` 导出为 `actor.bin`，由 `src/server/lite_actor.cpp`
  的零依赖 MLP 推理（hidden 256，state-features zero）。

```bash
cd server
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release -DFAKELUA_PREFIX=/usr/local
cmake --build host/build -j2
TETRIS_PORT=8080 LD_LIBRARY_PATH=/usr/local/lib ./host/build/tetris_server lua
# 浏览器打开 http://127.0.0.1:8080
python3 server/tests/api_test.py --base-url http://127.0.0.1:8080
```

换权重后重新导出：
`python3 server/tools/export_actor.py --ckpt ckpt_bc_ppo --force`。
接口契约见 [`server/API.md`](server/API.md)，部署见
[`server/README.md`](server/README.md)。

## 布局

```
tetris_ai/
  CMakeLists.txt
  src/tetris/     # 核心游戏、特征、env、启发式教师
  src/algo/       # rollout + PPO（Torch）
  src/torch_nn/   # Actor、Critic、PPOLearner、张量桥
  src/train.cpp   # PPO 训练入口
  src/pretrain.cpp# DAgger 模仿入口
  src/eval.cpp    # 评测入口
  src/server/     # 会话/DTO、lite actor、旧版零依赖 HTTP server
  src/demo/       # ASCII demo
  server/host/    # fakelua C++ 宿主（生产）
  server/lua/     # 生命周期、HTTP 路由、会话
  server/         # 前端静态文件、tools/export_actor.py、API.md、README.md、tests/
  scripts/        # train_local.sh（分段 PPO 驱动）、eval_resume.sh（看门狗）
  tests/          # gtest
```

## 说明

- 旋转系统刻意保持简单；需要完整 SRS / 隐藏缓冲行时可后续扩展。
- 贪心评测对 (checkpoint, seed, 参数) 完全确定，上面所有认证数字都可精确复现。
