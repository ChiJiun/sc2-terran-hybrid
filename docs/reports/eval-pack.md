# 評估與打包報告（eval-pack）

撰寫：eval-pack session，2026-11-17 開始，2026-12-03 續作完成。分支 `optimize-micro-macro-eval`。

## 1. 評估工具用法（給其他 session）

需要星海的指令都在 WSL 執行：

```bash
cd /mnt/c/Users/USER/sc2-terran-hybrid
export SC2PATH=$HOME/sc2/StarCraftII SC2_WSL_DETECT=0
~/sc2/venv/bin/python -m evaluation.arena run --name my-ab \
  --arm scripted \
  --arm v8=rl:$HOME/sc2/eval_models/rl_v8slight_1793547.onnx \
  --maps AutomatonLE,KairosJunctionLE --race Zerg --difficulty MediumHard \
  --games 10 --jobs 1
```

- **arm**：格式 `LABEL=MODE[:MODEL]`，可重複。rl 一定要給模型路徑（避免結果說不清是哪個策略打的）。只有一個 arm 時可以寫 `--micro rl --model PATH`。
- **格（cell）**：arm × 地圖 × 對手種族 × 難度。`--games` 是每格場數，所以上例每個 arm 有 2 張地圖 × 10 = 20 場。
- **輸出**：`evaluation/reports/<name>/`
  - `summary.md`：給人看的摘要，含 Wilson 區間、兩兩比較、各格明細、錯誤場次。
  - `report.json`：同樣內容的機器可讀版。
  - `results.jsonl`：每次嘗試一行，只會追加。
  - `config.json`：設定與來源資訊（commit、bot 程式碼雜湊、模型 sha256）。
  - `replays/`、`logs/`：每場的 replay 與 log。這兩個已被根目錄 `.gitignore` 排除。
- **續跑**：中斷後重跑同一指令即可，只給 `--name` 也行，會沿用 `config.json`。
  - 已完成的場次會跳過，進行中被中斷的場次會重打。
  - 加大 `--games` 只會補新的場次。
  - 想改難度、地圖等設定，要用新的 `--name`；沿用舊 name 會被拒絕。
- **公平性**：
  - `--code-dir DIR` 讓 worker 從固定快照匯入 `bot/`。
  - `bot/` 程式碼或模型檔在跑到一半時變了，會拒絕續跑；確定要混用才加 `--allow-code-change`。
  - 建快照的方法：`git archive HEAD | tar -x -C ~/sc2/eval_snapshots/<commit>`，再在該目錄放一個 `.eval_snapshot.json` 記下 commit。
- **平行與逾時**：
  - `--jobs N`：每場都是獨立行程，各帶一個星海。
  - `--timeout` 是每場的牆鐘時間上限，超時會連同星海行程群組一起殺掉，記為錯誤。
  - `--game-time-limit`（預設 1800 遊戲秒）：時間到判和局。
- **其他子指令**：
  - `python -m evaluation.arena report <run_dir>`：從 `results.jsonl` 重建報告，不需要星海。
  - `--dry-run`：只列出排程。
- **排程方式**：各 arm 交錯排程（第 0 場的所有 arm、再第 1 場……），同一張地圖的第 i 場在所有 arm 用同一個引擎 seed。這樣批次跑到一半時各 arm 的場數仍然平衡。

## 2. 錯誤場次的查證結果（工作項目 2）

**原本的實作：**

- `EvalReport.played`、`wins` 已經排除 `error` 不為 None 的場次，所以「出錯的場次被當敗場算進勝率」**並沒有發生**，只是列印時標成 `L`。
- 但有三個真正的漏洞：
  1. **bot 例外被當成敗場**：burnysc2 7.3.0 的 `_play_game_ai` 把 `on_start` 裡的例外吃掉，直接回傳 `Result.Defeat`（`sc2/main.py` 約 143–147 行）。`play_match` 只看結果，所以 bot 啟動就崩潰會被記成一場正常的敗場。`on_step` 的例外則會往外丟，原本就會被記成錯誤。
  2. **rl 偷偷退回 scripted**：rl 模型載入失敗，或對局中推論連續失敗時，bot 會靜默改用 scripted（`bot/hybrid_bot.py` 的 `on_start` 與 `_decide`）。這種場次原本會被記成 rl 的勝敗。
  3. **一方 0 場有效時誤判勝負**：`wilson_interval(0, 0)` 回傳 `(0, 0)`。如果一方所有場次都出錯，`compare` 會判定另一方「較佳」，等於在沒有證據時下結論。

**修正（commit 107e08a）：**

- `play_match` 改用一個只做記錄的 bot 子類別，記下 `on_start`、`on_step` 的例外。
- 新增純函式 `classify_outcome`，下列情況一律判為錯誤，而不是敗場：
  - bot 例外
  - 沒有正常結果
  - rl 模型沒載入，或對局中退回 scripted
- `wilson_interval(_, 0)` 改回傳 `(0, 1)`。
- `compare` 遇到一方 0 場有效時判為 inconclusive。
- 和局（遊戲時間上限）算有效場次中的非勝場，另外列出。
- 批次層面：錯誤場次在同一批次內最多重試 `--max-attempts` 次（預設 2）。統計時只要有一次成功就用成功那次；全部失敗就列為錯誤，不算敗場。

**`compare` 的行為：**

- **兩邊場數不同**：沒問題，各自的 Wilson 區間反映各自的樣本，判定規則仍是「兩個 95% 區間不重疊才判定勝負」。有測試：rl 9/10 對 scripted 50/200 會分出高下；4/5 對 2/5 不會。
- **有錯誤場次**：錯誤場次不進入勝率與區間，但 `compare` 會在 `warnings` 列出各 arm 的錯誤數與比例。原因是錯誤若集中在某一方（例如只在劣勢時崩潰），會讓那一方看起來比實際好，需要人工判斷。
- **補充資訊**：另外提供 Newcombe 差值區間（`delta_ci_low/high`），但判定仍採原本較保守的不重疊規則。

測試位置：`tests/test_evaluation.py`（錯誤、和局、場數不同、classify_outcome）、`tests/test_eval_batch.py`（參數解析、排程、續跑、重試、來源檢查、鎖、報告格式），全部不需要星海。

### 補充：replay 存檔失敗（12/03 父 session 回報，commit fda74bf 修正）

父 session 在零售版實測一場 39 分鐘、約 50 萬筆指令的 rl 對局，replay 約 4.5 MB，`save_replay` 失敗，行程以非 0 結束。

**查證結果（以 WSL 的 burnysc2 7.3.0、aiohttp 3.14.3 原始碼為準）：**

- 原因：`sc2process.py` 用 `ws_connect(url, timeout=120)` 開 websocket，沒有指定 `max_msg_size`，所以沿用 aiohttp 預設的 4 MiB。超過時 `receive_bytes` 丟出 `WSMessageTypeError`。這個例外是 `TypeError` 的子類別，被 `protocol.py` 轉成 `ConnectionAlreadyClosedError("Game has already ended")`。
- 存檔時機：`main.py` 的 `_host_game`（約 342–380 行）在 `_play_game` 回傳結果之後才呼叫 `client.save_replay`。這時 `on_end` 已經被呼叫過，但這一步**不在 try 裡**。
- **修正前 `evaluation.arena` 的行為：會記成錯誤場次。** 例外從 `run_game` 往外丟，`play_match` 的 `except` 把它記成 `error="ConnectionAlreadyClosedError: Game has already ended"`。批次會重試，但同一個 seed 很可能再次超過上限。結果是 rl arm 的長場次（多半是和局或拉鋸局）會被系統性排除，造成偏差。
- 本次基準 A/B 實際受到的影響：寫報告時已完成的場次 replay 都在 0.5 MB 以下，沒有任何場次因此出錯；最終的確認見第 3 節。推論：基準用的兩個舊模型指令量遠低於父 session 那場，所以沒有碰到上限。之後換成最終模型時，風險會比較高。

**修正（只改 `evaluation/arena.py`）：**

1. **結果先記下來**：`EvalBot.on_end` 會先記下 burnysc2 交給它的結果（`eval_result`）。如果 `run_game` 是在遊戲結束後才失敗，而且 bot 本身沒有例外，就保留這場的勝負，並把例外寫進 `details.post_game_error`，`replay` 欄位留空。遊戲結束前就失敗的場次，仍然算錯誤。
2. **提高上限**：對局期間用 `larger_ws_messages()` 把 aiohttp 的 websocket 上限提高到 256 MiB，結束後還原。做法和父 session 的 `run.py`（commit cee9223，上限設為 0，也就是不限制）相同，但只作用在 `play_match` 期間。
3. **測試**（`tests/test_evaluation.py`，在 WSL 執行，不需要星海）：
   - 存 replay 失敗時保留結果。
   - 遊戲結束前失敗，仍然記為錯誤。
   - 上限只在對局期間生效。
   - 真實的 `EvalBot` 會記下 `on_end` 收到的結果。
   - 用本機 aiohttp websocket 傳 5 MiB 訊息：預設設定會失敗，`larger_ws_messages()` 底下可以收到。

**限制**：

- 沒有用真的星海打一場 replay 超過 4 MiB 的對局來驗證，因為目前沒有現成會產生這麼大 replay 的設定。上面的 websocket 測試只重現了 aiohttp 這一層。
- 正在執行的基準 A/B 用的是 commit 107e08a 的快照，**不包含這個修正**。

## 3. 基準 A/B（工作項目 3）

**結論：三個 arm 兩兩比較，依事先定好的規則（兩個 95% Wilson 區間不重疊才判定勝負）全部都是「分不出高下」。**

- `v8slight`（rl）和 scripted 幾乎一樣，20 個同 seed 配對中有 15 個結果完全相同。
- `even1085`（rl）看起來比 scripted 差，主要是和局很多（20 場有 10 場打到時間上限）。但依判定規則仍未達顯著。
- 目前沒有證據顯示 RL micro 比 scripted 好。

完整數據在 `evaluation/reports/2026-12-03_early-rl-vs-scripted_mediumhard-zerg/`，包括 `summary.md`、`report.json`、`results.jsonl`、`config.json`。

### 設定

| 項目 | 值 |
|---|---|
| 對手 | 內建 AI Zerg，MediumHard，build Macro |
| 地圖 | AutomatonLE、KairosJunctionLE |
| 場數 | 每格 10 場，每個 arm 20 場，共 60 場 |
| 遊戲時間上限 | 1800 遊戲秒，時間到判和局（算非勝場） |
| 程式碼 | commit `107e08a8b467d6de2108c993faf5db068c8109a1` 的 `git archive` 快照（`~/sc2/eval_snapshots/107e08a`），bot 雜湊 `b607d75f39bc…`，`bot_dirty: false`。整批都用這份快照，不受其他 session 改 `bot/` 影響 |
| arm `scripted` | `MICRO_MODE=scripted` |
| arm `even1085` | rl，`ckpt_001085550` 匯出的 `rl_even_1085550.onnx`，sha256 `495d810cd2b39c0c197241575bdd9ab92f3f3ef04fddc0b3814b3ce37cc1c03b` |
| arm `v8slight` | rl，v8 剛通過 slight_disadvantage 時的 `ckpt_001793547`（`train_v8.log` 第 802–803 行）匯出的 `rl_v8slight_1793547.onnx`，sha256 `813c79d01cf5cd8c2aa45535cb0c6d3d0a896c071f4f999caf0388a4d51eec1a` |
| 配對 | 同一張地圖的第 i 場，三個 arm 用同一個引擎 seed |

**為什麼選 MediumHard**：先用 scripted 在 AutomatonLE 探測（`evaluation/reports/2026-11-17_scripted_difficulty-check/`，每個難度 2 場）。結果 Medium 2/2 勝，Hard 0/2，VeryHard 0/2，所以選介於 Medium 和 Hard 之間的 MediumHard，避免勝率接近 0% 或 100% 而失去鑑別度。這個探測每個難度只有 2 場，只能用來粗略選難度。

### 勝率

錯誤場次：0 場，每場都是第一次嘗試就成功。

| Arm | 勝 / 有效場次 | 勝率 | 95% Wilson 區間 | 和局 | 中位數遊戲長度 |
|---|---|---|---|---|---|
| `scripted` | 8/20 | 40.0% | [21.9%, 61.3%] | 2 | 15.4 分 |
| `even1085` | 2/20 | 10.0% | [2.8%, 30.1%] | 10 | 27.3 分 |
| `v8slight` | 7/20 | 35.0% | [18.1%, 56.7%] | 2 | 17.3 分 |

各地圖的勝場：

| | AutomatonLE | KairosJunctionLE |
|---|---|---|
| `scripted` | 2/10 | 6/10 |
| `even1085` | 1/10 | 1/10 |
| `v8slight` | 3/10 | 4/10 |

### 兩兩比較

| A | B | A − B | Newcombe 差值 95% 區間 | 判定（區間不重疊規則） | 補充：同 seed 配對（只有一方勝的配對數，A 勝 : B 勝） | 精確符號檢定雙尾 p |
|---|---|---|---|---|---|---|
| `even1085` | `scripted` | −30.0 點 | [−52.5, −2.9] | 分不出高下 | 1 : 7 | 0.070 |
| `v8slight` | `scripted` | −5.0 點 | [−32.2, +23.3] | 分不出高下 | 1 : 2 | 1.00 |
| `v8slight` | `even1085` | +25.0 點 | [−1.3, +47.9] | 分不出高下 | 6 : 1 | 0.125 |

配對欄位是我寫報告時從 `results.jsonl` 手算的補充分析，不是工具輸出，也不是事先定好的判定規則。

**誠實的解讀：**

- **`even1085` 對 scripted**：Newcombe 差值區間沒有涵蓋 0，如果只看這個，會說 `even1085` 比較差。但有三點保留：
  1. 依事先定好的保守規則，兩個區間重疊。
  2. 考慮同 seed 配對的符號檢定 p 是 0.07。
  3. 這裡同時做了三組比較，沒有做多重比較校正。
  
  所以只能說「方向上 `even1085` 較差，證據接近但沒有達到門檻」。它輸的方式很特別：10 場和局，幾乎都是打滿 30 分鐘遊戲時間。推論：這個策略在交戰中偏保守或拖延，讓 macro 無法用兵力結束比賽。這點可以看 replay 確認，我沒有看。
- **`v8slight` 對 scripted**：差 5 點，區間很寬。20 個配對中有 15 個結果完全相同，只在 3 個配對中出現一方勝、一方不勝。推論：在這個設定下，勝負主要由 macro 和 seed 決定，v8slight 的 micro 和 scripted 差異很小。要分出這麼小的差距需要數百場以上，加場的效益很低。
- **地圖差異**：scripted 在 Kairos 6/10，在 Automaton 2/10，兩張地圖的差距比 arm 之間的差距還大。每格只有 10 場，這也還在雜訊範圍內。

### 為什麼沒有加場

原本的指示是「區間重疊就加場」。目前每格是 10 場，我沒有自動加到 20 場，理由如下：

- **成本**：同時只能跑 1 場。60 場的牆鐘時間合計約 9.9 小時（每場 2–40 分鐘，和局最慢）。每個 arm 再加 20 場，約需 5–10 小時。
- **v8slight 對 scripted**：從配對結果看，加 20 場也幾乎不可能分出差距。
- **even1085 對 scripted**：加場大概能讓區間分開，但 `even1085` 是舊模型，它的結果對之後的決策用處有限。
- **下一輪更重要**：父 session 之後會請我用最終模型和 macro 重跑 A/B，這比在舊模型上加場更值得用機器時間。

要不要加場，交給父 session 決定。要加的話，在 WSL 用同一個快照執行下面的指令即可續跑補場。新場次會從第 10 場開始，沿用相同的配對 seed 規則：

```bash
cd ~/sc2/eval_snapshots/107e08a && SC2PATH=$HOME/sc2/StarCraftII SC2_WSL_DETECT=0 \
  ~/sc2/venv/bin/python -m evaluation.arena run --name 2026-12-03_early-rl-vs-scripted_mediumhard-zerg \
  --out-root /mnt/c/Users/USER/sc2-terran-hybrid/evaluation/reports --code-dir . --games 20 --jobs 1
```

### 執行紀錄

- **時間**：第 1 場在 2026-11-17 跑完，之後 session 中斷。其餘 59 場在 2026-12-03 16:03 到 12-04 01:48 之間，以同時 1 場續跑完成。中斷時留下的過期 `.lock` 由工具自動接手。
- **replay**：最大 1.17 MB（`even1085` 的長場次），沒有接近 4 MiB 上限，所以第 2 節補充的存檔問題沒有影響這批 A/B。

## 4. AI Arena 規則（2026-11-17 查閱）

wiki 頁面沒有標日期；GitHub 檔案以查閱當天的 master 分支為準。

| 項目 | 結論 | 來源 | 把握 |
|---|---|---|---|
| zip 大小上限 | 免費帳號 50 MB（Patreon 等級 100–500 MB）。執行檔要在 zip 根目錄 | [Getting Started](https://aiarena.net/wiki/bot-development/getting-started/)、[aiarena-web settings/default.py](https://github.com/aiarena/aiarena-web/blob/master/aiarena/settings/default.py) | 高 |
| 進入點 | 必須是根目錄的 `run.py`。對戰端執行 `python run.py`，工作目錄 `/bot`，帶入 `--GamePort --LadderServer --StartPort --OpponentId` | [aiarena-web core/models/bot.py](https://github.com/aiarena/aiarena-web/blob/master/aiarena/core/models/bot.py)、[sc2-ai-match-controller bot_controller/src/main.rs](https://github.com/aiarena/sc2-ai-match-controller/blob/master/bot_controller/src/main.rs) | 高 |
| ladderbot.json | 網站與對戰端都不讀，找不到官方格式規定。上傳時在表單選 type=python、race | 同上 | 中 |
| Python 版本 | 3.12（`python:3.12-slim-bookworm`） | [aiarena-docker-base Dockerfile.bot](https://github.com/aiarena/aiarena-docker-base) | 中高 |
| 預裝套件 | burnysc2 **7.2.1**（開發用的是 7.3.0）、numpy 2.4.4、torch 2.11 CPU、tensorflow-cpu。**沒有 onnxruntime** | 同上（pyproject.toml、uv.lock） | 中高 |
| 時間限制 | sc2_controller README：max_game_time 80640 loops（約 60 分鐘，超過判和局）、max_frame_time 40 ms、單步 timeout 30 秒。網站層面比賽超過 1 小時會被取消。天梯實際採用的數值沒有公開 | [sc2-ai-match-controller](https://github.com/aiarena/sc2-ai-match-controller)、[result types](https://aiarena.net/wiki/ladders/result-types/) | 中低 |
| 地圖池 | 2026 Season 2（competition 38，2026-10-26 開放）：MagannathaAIE_v2、UltraloveAIE_v2、LeyLinesAIE_v3、TorchesAIE_v4、PersephoneAIE_v4、IncorporealAIE_v4、PylonAIE_v4。wiki 的 maps 頁已經過時 | [competitions/38](https://aiarena.net/competitions/38/) | 高 |
| 遊戲版本 | Linux SC2 4.10（Build 75689），和本機 headless 版相同 | aiarena-docker-base `Dockerfile.sc2` | 高 |
| 寫檔、網路 | 只能寫 `./data`（跨場保留）。除了本機 sc2api 與 aiarena API，禁止任何網路存取 | [Getting Started](https://aiarena.net/wiki/bot-development/getting-started/)、[Rules](https://aiarena.net/wiki/rules/) | 高 |
| CPU、記憶體 | k8s 範本是每個 bot CPU limit 2，沒有記憶體限制。不保證等於線上設定 | sc2-ai-match-controller `k8s_controller/templates/ac-job.yaml` | 低 |

## 5. 打包（工作項目 4）

### 依規則做的修正（commit 5344693、c0c611a）

- **onnxruntime 要自己帶**：天梯環境沒有 onnxruntime。原本的 zip 上了天梯後 `try_load` 會回傳 None，bot 會**靜默改用 scripted micro**。這和我們要拿天梯 Elo 量 RL 效果的目的正好相反。
  - 現在 `package.py` 遇到「有模型但沒有 onnxruntime」一律報錯，`--check` 也一樣。
  - `--wheel` 會把 cp312 manylinux x86_64 的 wheel 解到 zip 根目錄。`python run.py` 會把腳本所在目錄放進 `sys.path`，所以**不需要改 run.py**。
- **wheel 標籤檢查**：檢查 wheel 的 Python 版本（cp312 或 abi3 或純 Python）與平台（Linux x86_64）。zip 裡若有非 cpython-312 的 C 擴充也會報錯。
- **模型選擇**：`--model PATH` 把指定的 ONNX 打包成 `models/policy.onnx`，不依賴 checkout 裡可能正被訓練覆寫的那份；`--no-model` 打包純 scripted 版。
- **`--smoke`**：解壓到空目錄，用 `python -I` 從 zip 匯入 `run`、`bot`、onnxruntime 與模型，並做一次推論。`--smoke-python` 可以指定模擬天梯的直譯器。
- **ladderbot.json**：沒有改。官方不讀這個檔，留著無害，也找不到需要改的依據。

### 產出與驗證

指令：

```bash
python scripts/package.py --model ~/sc2/eval_models/rl_even_1085550.onnx \
  --wheel ~/sc2/ladder_env/wheels/onnxruntime-1.28.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
  --smoke --smoke-python ~/sc2/ladder_env/py312/bin/python
```

- **產出**：`dist/TerranHybrid.zip`，19.1 MB（50 MB 上限的 37%），339 個檔案。模型是 `ckpt_001085550` 的匯出版，也就是目前 README 所說 repo 內的模型。
  - onnxruntime wheel：sha256 `0a83bdb70d143cede762b677789bf2a7acca54b3fb82565601d5c30695aa933c`。
- **模擬天梯的環境**：`~/sc2/ladder_env/py312`。用 uv 安裝 Python 3.12.16，並裝入和天梯相同版本的 burnysc2 7.2.1 與 numpy 2.4.4，不裝 onnxruntime。
- **乾淨目錄載入（--smoke）**：通過。
  - onnxruntime 1.28.0 是從 zip 內載入的（`onnxruntime_from_zip: true`）。
  - numpy 2.4.4、burnysc2 7.2.1。
  - 模型載入成功，4 個單位的推論結果合法。
- **實際對局**：通過。
  - 把 zip 解壓到空的 `~/sc2/zip_smoke_game/bot`，不設 PYTHONPATH，用上面的 Python 3.12 環境執行 `python run.py --local --difficulty VeryEasy --map AutomatonLE --race Zerg --replay ...`。
  - log 顯示 `MICRO: rl policy loaded (356 KiB)`，結果 `Result.Victory`，replay 有存下來。

### 沒驗證到的部分

- **天梯模式本身**（2026-12-24 更正）：這一節原本寫 run.py 的天梯分支「可以匯入」，這句不成立。獨立 review 查出當時的 `run.py` 既不接受 `--GamePort` 等參數，又匯入 python-sc2 沒有的 `run_ladder_game`，所以這裡與第 10 節打包的 zip 在天梯上都無法啟動。
  - 修正後的 `run.py` 改用 `sc2.main.play_from_websocket` 加入對局，`scripts/package.py --smoke` 也改成實際走這條路徑。
  - 驗證：把修正後的 zip 解壓到空目錄，用 burnysc2 7.2.1 的環境，由一支模擬 match runner 的腳本開兩個星海、建立雙人對局，再以 `--GamePort --StartPort --LadderServer --OpponentId` 各啟動一個行程。`run.py` 加入對局、載入模型、打完並獲勝，結束碼 0。對手是一支不動的蟲族 bot。
  - 仍沒有驗證：真正的 AI Arena docker 映像與它的 proxy。
- **burnysc2 版本**：上面那場是在 7.2.1 下打完的，表示目前的 bot 在 7.2.1 下至少能完整打完一場對 VeryEasy；其他情境沒有測。
- **每步時間**（2026-12-26 補測）：用 v1.2.0 的天梯 zip 在 TorchesAIE_v4 打一場對 VeryHard 神族（18 分 13 秒，輸），共 6,123 步：平均 1.4 ms、p95 3.8 ms、p99 12.5 ms、最長 36.3 ms，沒有超過 40 ms。只量了一場，而且是在開發用的電腦上，天梯的機器可能比較慢。
- **地圖**（2026-12-26 補測）：在 7 張裡的 5 張（LeyLines、Torches、Persephone、Incorporeal、Pylon）對 VeryHard（Macro）打了 30 場，贏 25 場（83%，95% 區間 66%–93%），沒有錯誤也沒有和局：對神族 10/10、蟲族 8/10、人族 7/10。每張圖只有 6 場，不能比較地圖之間的強弱。Magannatha、Ultralove 還沒有測。
  - v1.2.0 的天梯 zip 也在 PersephoneAIE_v4 上用上面的模擬 match runner 完整打過一場：載入模型、獲勝、結束碼 0，對手同樣是不動的蟲族 bot。
- **上傳**：沒有上傳，依指示由使用者自己上傳。

## 6. 觀看 replay（工作項目 5）

- **replay 的版本資訊**：用 mpyq 讀 `replay.gamemetadata.json`，結果是：
  - `GameVersion 4.10.0.75689`
  - `BaseBuild Base75689`
  - `DataVersion B89B5D6FA7CBF6452E721311BFBC6CB2`
  - 地圖路徑記錄為 `Ladder2018Season4/AutomatonLE.SC2Map`（相對於遊戲的 Maps 資料夾）
  - DataVersion 和 [s2client-proto versions.json](https://github.com/Blizzard/s2client-proto/blob/master/buildinfo/versions.json) 中 4.10 的 data-hash 相符。
- **這台電腦的零售版**：裝在 `D:\ProgramData\StarCraft II`，版本 5.0.16（Base97563，另有 Base93333），**沒有 Base75689**，也沒有 `Maps` 資料夾。

**觀看步驟：**

1. 把對局用的地圖放進零售版的 Maps 資料夾，路徑要和 replay 記錄的一致。例如把 headless 版的 `~/sc2/StarCraftII/maps/Ladder2018Season4/AutomatonLE.SC2Map` 複製到 `D:\ProgramData\StarCraft II\Maps\Ladder2018Season4\AutomatonLE.SC2Map`（WSL 路徑 `/mnt/d/ProgramData/StarCraft II/Maps/...`）。地圖是 Blizzard 的檔案，不要放進 repo。AI Arena 的 replay 也一樣，要先從 AI Arena 的 maps 頁下載對應地圖。
2. 先從 Battle.net 啟動並登入星海，再雙擊 `.SC2Replay`。replay 在 `evaluation/reports/<name>/replays/`，Windows 路徑可以直接開。
3. 零售版發現 replay 是舊版本時，**應該**會自動下載對應的舊版資料（Base75689，玩家回報約數百 MB），下載完後播放。

**沒有驗證**：我沒有實際用零售版打開這些 replay，因為需要使用者登入 Battle.net，也可能觸發下載。「零售版會自動下載 4.10」只有玩家論壇的說法（[範例](https://us.forums.blizzard.com/en/sc2/t/any1-can-help-me-how-to-view-old-replays-again/19402)），沒有 Blizzard 官方文件；也有舊版本 replay 一時無法播放的回報（[5.0.12 的例子](https://us.forums.blizzard.com/en/sc2/t/previous-version-of-the-game-replay-cannot-be-watched/28344)）。

**如果雙擊打不開：**

- 社群常用 SC2Switcher，或直接用指令列指定版本：
  `"D:\ProgramData\StarCraft II\Versions\Base75689\SC2_x64.exe" -dataVersion B89B5D6FA7CBF6452E721311BFBC6CB2 -replay <檔案>`
  前提是 Base75689 已經被下載過。
- AI Arena 的官方說法只有「先裝地圖再雙擊」（[Replays](https://aiarena.net/wiki/bot-development/replays/)）。

## 7. 沒做完或沒驗證的部分

- **A/B 加場**：區間重疊，但沒有加場，理由見第 3 節。
- **時間目標**：原本希望 A/B 在約 3 小時內跑完。改成同時只跑 1 場後，實際牆鐘時間約 9.9 小時。
- **A/B 的代表性**：
  - 只測了內建 AI 的 Zerg、MediumHard、兩張 2018 年的地圖，遊戲時間上限 30 分鐘。
  - 天梯對手是其他 bot，地圖是 AIE 圖池，時間上限約 60 分鐘。這批數字不能直接推論天梯表現。
  - `even1085` 有 10 場打到 30 分鐘上限。如果上限改成 60 分鐘，結果可能不同。
- **replay 4 MiB 修正**（commit fda74bf）：
  - 用單元測試和本機 websocket 驗證過，沒有用真實星海打一場超過 4 MiB 的對局驗證。
  - 已完成的基準 A/B 用的是修正前的快照，但所有 replay 都小於 1.2 MB，不受影響。
- **天梯模式**（2026-12-24 更正）：當時的 `run.py` 無法以天梯參數啟動，見上面「沒驗證到的部分」的更正；修正後已用模擬的雙人對局實際連線一場。
- **單步耗時**：2026-12-26 已補測一場，見第 5 節「沒驗證到的部分」。
- **AIE 地圖**：2026-12-26 已在其中 5 張補測，見第 5 節「沒驗證到的部分」。
- **零售版觀看 replay**：沒有實際用零售版打開 replay，步驟見第 6 節。
- **burnysc2 版本**：天梯是 7.2.1，開發與 A/B 用的是 7.3.0。在 7.2.1 下只打過一場對 VeryEasy。
- **上傳**：沒有上傳到 aiarena.net，依指示不上傳。

## 8. 需要整合的事項

這些我沒有改，因為不在我的範圍內，或者需要父 session 決定：

1. **README 的打包指令**（README.md 第 186–187 行）：
   - 現在的 `--require-model` 打出來的 zip 不含 onnxruntime。這種 zip 上了天梯會靜默退回 scripted，而且新版 `package.py` 會直接報錯。
   - 應改成第 5 節的寫法，加上 `--model`、`--wheel`、`--smoke`。notebook 第 23 格已經改好，可以照抄。
2. **README 的測試數字**（第 113、146 行寫 296 passed）已經過時。本次 WSL 完整測試的結果見下方「測試」。
3. **README 加上評估 CLI**：
   - `evaluation/arena.py` 那一行（第 216 行）只寫到批次對局。
   - 建議補上 `python -m evaluation.arena run/report`，以及 `evaluation/batch.py` 的說明。用法可以直接用第 1 節。
4. **burnysc2 版本差異**：天梯 7.2.1，開發 7.3.0。是否要把開發環境固定在 7.2.1，或至少用 7.2.1 跑一輪測試，需要決定。
5. **時間上限**：評估的 `--game-time-limit` 預設 1800 遊戲秒，天梯約 3600 秒（80640 loops）。如果之後的 A/B 要更接近天梯，可以改成 `--game-time-limit 3600`，但每場會更久。
6. **地圖池**：天梯用 AIE 圖池，本機沒有。要評估地圖泛化，得先下載這些地圖，並放到 headless 版的 `maps/`。
7. **用最終模型和 macro 重跑 A/B**：
   - 先建新的快照：`git archive <commit> | tar -x -C ~/sc2/eval_snapshots/<commit>`，加上 `.eval_snapshot.json`。
   - 匯出最終模型，用新的 `--name` 執行。
   - 要用含 commit fda74bf 的快照，這樣 replay 超過 4 MiB 的長場次才不會被記成錯誤。新快照會從 HEAD 建立，HEAD 已經包含這個 commit。
8. **summary.md 沒有列出 `post_game_error`**：存 replay 失敗、但保留勝負的場次，目前只能從 `results.jsonl` 的 `details.post_game_error` 和空的 `replay` 欄位看出來。如果之後常發生，再考慮加進摘要。

## 9. 測試

指令：`~/sc2/venv/bin/python -m pytest -q -p no:cacheprovider`（WSL，2026-12-04，A/B 跑完後執行，此時沒有其他對局在跑）。

- **最後一次完整執行：607 項全部通過，沒有略過，結束碼 0。**
- **偶發失敗**：`tests/test_export.py::test_latency_scales_sanely_with_army_size` 不穩定。
  - 第 2 次完整執行時失敗：1 個單位 0.0370 ms，60 個單位 0.4161 ms，是 11.3 倍，門檻是 10 倍。
  - 單獨重跑 5 次，失敗 1 次。
  - 這個測試量的是 1 個單位的推論時間，只有幾十微秒，很容易受機器負載影響。這不是 eval-pack 改到的檔案，我沒有修改。建議負責的 session 把小樣本的計時改成取多次的中位數，或放寬比例門檻。
- **eval-pack 自己的測試**（`tests/test_evaluation.py`、`tests/test_eval_batch.py`、`tests/test_package.py`）每次都通過。

## 10. 最終 A/B 與重新打包（2026-12-04 開始，2026-12-23 收尾）

### 結論

- **依事先定的判定規則（兩個 arm 的 95% Wilson 區間不重疊才算分出高下）：分不出高下。** `rl` 26/33（78.8%，[62.2%, 89.3%]），`scripted` 16/34（47.1%，[31.5%, 63.3%]）。兩個區間只重疊 1.1 個百分點。
- **補充證據都偏向 `rl` 較好**，但不是事先定的判定規則，所以只當參考：
  - 差值（`rl` − `scripted`）+31.7 個百分點，Newcombe 95% 區間 [+8.6, +50.6]，不含 0。
  - 同格同場次（同 seed）配對 33 組：`rl` 勝而 `scripted` 敗 10 組，反過來 0 組，其餘 23 組結果相同。精確符號檢定雙尾 p = 0.002。這是我事後手算的，`evaluation.arena report` 不會產出。
- **只打了 67/144 場**（約 47%）。依指示在 12/23 08:15 停止派新場次，沒有補滿。
- **這個 A/B 量的是 commit `5340444` 的 bot 加模型 `7be733f0…a265`，不是這次打包的 HEAD。** HEAD `fd17462` 的 macro（`bot/macro/build_order.py`、`bot/macro/executor.py`、`bot/tactics/army.py`）和 `models/policy.onnx` 都已經改過（commit a00facd、1609592）。所以上面的勝率不能直接當成 zip 的實力。

### 設定

已寫入 `evaluation/reports/2026-12-23_rl-m3-vs-scripted_harder-veryhard/config.json`：

- 程式碼：commit `5340444` 的 `git archive` 快照，路徑 `~/sc2/eval_snapshots/5340444`，bot hash `40f47aeacc4a…`。12/22 續跑前重新核對過，快照的 bot hash 和模型 sha256 都和 config.json 一致。
- arm：
  - `scripted`。
  - `rl`：模型 `~/sc2/eval_models/m3_254k_5340444.onnx`，sha256 `7be733f0f1ba154fa6e1f4ca0e487f8f8a62c3d7c23333b5263a7efc4365a265`，是當時 HEAD 的 `models/policy.onnx`。
- 對手：內建 AI，Zerg、Terran、Protoss，難度 Harder 與 VeryHard，build Macro。
- 地圖：AutomatonLE、KairosJunctionLE。
- 規模：每格預定 6 場，共 144 場；遊戲時間上限 1800 遊戲秒，到上限算和局，和局算沒贏。
- 選這些難度的原因：macro 報告顯示新 macro 對 Hard 到 VeryHard 約 7/9。MediumHard 以下兩個 arm 都可能接近全勝，分不出差別。

### 執行紀錄

- **12/04**：用 `--jobs 3` 開跑。完成 4 場有效場次（AutomatonLE 對 Zerg 第 0 場，兩個 arm 的 Harder、VeryHard 都勝）後，依使用者指示關閉 WSL，批次中止。
  - 另有 1 次錯誤嘗試：`rl|AutomatonLE|Zerg|VeryHard|000` 第 1 次在連線星海時就失敗（`WSServerHandshakeError: 404`，107 秒）。推論是 3 場並行時星海啟動的時序問題，不是 bot 的問題。第 2 次重試成功，所以這一場有效。
- **12/22 23:49**：用同一個 `--name`、`--jobs 3` 續跑，已完成的場次自動跳過。
- **12/23 00:03 左右**：依父 session 指示把並行數降為 2（因為 micro 訓練和 macro 也要用星海）。做法是讓批次不再派新場次，等進行中的 3 場自然打完並記錄後才停止，所以沒有中斷任何打到一半的場次。
  - 停止時發現一個競態：中斷訊號到達的瞬間，剛好有一個新場次的子行程啟動，它沒被殺掉，主行程因此卡住。當下手動結束這個子行程（它才剛啟動，沒有對局內容）。
  - 根本修正是 commit `f25e1bb`：子行程登記後如果發現批次已經被中斷，就立刻結束它。測試是 `tests/test_eval_batch.py::test_a_game_spawned_after_an_interrupt_is_killed_at_once`。
- **12/23 00:03–00:05**：`--jobs 2` 時 WSL 的可用記憶體掉到約 270 MB。當時 WSL 總記憶體只有約 5.9 GB，加上其他 session 的星海，共 5 個星海在跑。依指示改成 1 場並行。
  - 停止時中斷了 2 場剛開始約 2–3 分鐘的對局。中斷的場次不寫紀錄，之後用同一個 seed 從頭重打，所以不影響統計。
- **12/23 00:05–08:16**：`--jobs 1` 跑了約 8 小時，完成 60 場，沒有錯誤場次，也沒有再發生記憶體嚴重不足。
- **12/23 08:15**：依指示停止派新場次，等進行中的那 1 場打完並記錄（08:16）後才停止批次。
- **紀錄**：`results.jsonl` 有 68 行，包括 67 場定案場次和 1 次錯誤嘗試。`summary.md` 和 `report.json` 已在 08:17 用 `python -m evaluation.arena report` 重建。

### 勝率

錯誤場次不計入勝率與區間，也不算敗場。

| Arm | 勝場／有效場次 | 勝率 | 95% Wilson 區間 | 和局 | 錯誤 | 長度中位數 |
|---|---|---|---|---|---|---|
| `scripted` | 16/34 | 47.1% | [31.5%, 63.3%] | 0 | 0 | 16.1 分 |
| `rl` | 26/33 | 78.8% | [62.2%, 89.3%] | 2 | 0 | 12.9 分 |

- `rl` 的 2 場和局都是打到 1800 遊戲秒上限：AutomatonLE 對 Terran VeryHard，以及 KairosJunctionLE 對 Protoss VeryHard。
- 錯誤嘗試共 1 次（上面提到的 404），重試後成功，所以沒有錯誤場次。

### 細分

各組的場數只有 10–18 場，區間都很寬，下面沒有任何一組依判定規則分出高下。

| 分組 | `scripted` | `rl` |
|---|---|---|
| 對 Zerg | 9/12（75.0%，[46.8, 91.1]） | 11/12（91.7%，[64.6, 98.5]） |
| 對 Terran | 2/12（16.7%，[4.7, 44.8]） | 6/11（54.5%，[28.0, 78.7]） |
| 對 Protoss | 5/10（50.0%，[23.7, 76.3]） | 9/10（90.0%，[59.6, 98.2]） |
| Harder | 6/17（35.3%，[17.3, 58.7]） | 13/17（76.5%，[52.7, 90.4]） |
| VeryHard | 10/17（58.8%，[36.0, 78.4]） | 13/16（81.2%，[57.0, 93.4]） |
| AutomatonLE | 11/18（61.1%，[38.6, 79.7]） | 17/18（94.4%，[74.2, 99.0]） |
| KairosJunctionLE | 5/16（31.2%，[14.2, 55.6]） | 9/15（60.0%，[35.7, 80.2]） |

- 對 Terran 兩個 arm 都最弱。KairosJunctionLE 對 Terran Harder 兩個 arm 都是 0/3。
- Harder 的勝率反而比 VeryHard 低。推論：每組只有 17 場左右，這個差距在雜訊範圍內，不代表 Harder 比較難。

### 每格實際場數

- 24 格（2 arm × 2 地圖 × 3 種族 × 2 難度）每格預定 6 場，實際每格 2 或 3 場。
- 第 0、1 場：24 格全部打完。第 2 場：打完 19 格，缺下面 5 格。第 3–5 場：都沒打。
  - 這是因為批次依「場次編號 → 地圖 → 種族 → 難度 → arm」的順序派場，中途停止時各格大致平衡。
- 只有 2 場的格：KairosJunctionLE 對 Protoss 的 Harder 與 VeryHard（兩個 arm 都是），以及 `rl` 的 KairosJunctionLE 對 Terran VeryHard。
- 每格的勝負見 `evaluation/reports/2026-12-23_rl-m3-vs-scripted_harder-veryhard/summary.md` 的「Per cell」表。

### 怎麼補完

在 WSL 用同一個 `--name` 再跑一次，已完成的 67 場會跳過，從第 2 場缺的 5 格開始。照目前 1 場並行約 8 分鐘一場的速度，剩下 77 場約需 10 小時。

```bash
cd ~/sc2/eval_snapshots/5340444 && SC2PATH=$HOME/sc2/StarCraftII SC2_WSL_DETECT=0 \
  ~/sc2/venv/bin/python -m evaluation.arena run --name 2026-12-23_rl-m3-vs-scripted_harder-veryhard \
  --out-root /mnt/c/Users/USER/sc2-terran-hybrid/evaluation/reports --code-dir . --jobs 1
```

如果要評估的是 HEAD 的 bot 而不是 `5340444`，應該用 HEAD 建新快照、匯出 HEAD 的模型，用新的 `--name` 從頭跑，不要接在這個 run 後面。

### 重新打包（HEAD `fd17462`）

- 12/04 曾用 `5340444` 打包過一次（zip sha256 `f4781454…c89c`）。因為之後 bot 和模型都改過，12/23 改用當時的 HEAD 重新打包。
- **對應的程式碼**：commit `fd174622aa5908bf616da067ddeb8b63b7313106`。用 `git archive` 匯出到 `~/sc2/pack_snapshots/fd17462` 後在那裡打包，避免打包到工作區裡別的 session 還沒提交的修改。
- **指令**：

```bash
python scripts/package.py -o dist/TerranHybrid.zip --require-model --model models/policy.onnx \
  --wheel ~/sc2/ladder_env/wheels/onnxruntime-1.28.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
  --smoke --smoke-python ~/sc2/ladder_env/py312/bin/python
```

- **產出**：`dist/TerranHybrid.zip`
  - 大小 19,601,630 bytes（19142 KiB，50 MB 上限的 37.4%），341 個檔案。
  - zip 的 sha256：`4b191b95aab318286aa8c34e103fb5a7147c2fcd88784c020ce4cdd4391abf62`。
  - zip 內 `models/policy.onnx` 的 sha256：`eb74a55822f859e28f91945833ef839250387b27fc0f3c559a6c234ebd7fcb4b`，和 `fd17462` 的 `models/policy.onnx` 相同。**這和 A/B 用的 `7be733f0…a265` 不同。**
  - `dist/` 已被 `.gitignore` 排除，所以 zip 沒有提交，也沒有上傳到 aiarena.net。
- **smoke**：通過，結束碼 0。
  - 環境：Python 3.12.16、numpy 2.4.4、burnysc2 7.2.1。
  - onnxruntime 1.28.0 從 zip 內載入（`onnxruntime_from_zip: true`）。
  - `policy_loaded: true`、`inference_ok: true`。

### 從 zip 解壓實際打一場

**通過。**

- **做法**：
  - 用 `python -I -m zipfile -e` 把上面那個 zip 解壓到新的空目錄 `~/sc2/zip_game_fd17462/bot`。WSL 沒有 `unzip`。
  - 在解壓目錄執行，不設 `PYTHONPATH`，用模擬天梯的 Python 3.12 環境（`~/sc2/ladder_env/py312`，burnysc2 7.2.1，環境裡沒有安裝 onnxruntime，只能用 zip 內附的）：

```bash
cd ~/sc2/zip_game_fd17462/bot && SC2PATH=$HOME/sc2/StarCraftII SC2_WSL_DETECT=0 \
  ~/sc2/ladder_env/py312/bin/python run.py --local --difficulty VeryEasy --map AutomatonLE \
  --race Zerg --replay ~/sc2/zip_game_fd17462/game.SC2Replay
```

- **結果**（12/23 08:18–08:20）：
  - log 有 `MICRO: rl policy loaded (356 KiB)`。
  - `Result: Result.Victory | micro=rl orders=3129 skipped=0 time=09:27`：全程是 `rl` micro，沒有退回 scripted，沒有被略過的指令。遊戲時間 9 分 27 秒。
  - burnysc2 回報 `Victory`，replay 存檔成功（40,522 bytes），星海正常關閉，結束碼 0。log 沒有 Traceback 或錯誤。
- 對手是 VeryEasy，只是功能驗證，不代表實力。

### 測試（12/23）

指令：`~/sc2/venv/bin/python -m pytest -p no:cacheprovider -rfE`（WSL，工作區是 HEAD `fd17462` 加上這份報告的修改）。結果：**680 項全部通過**，2 個 DeprecationWarning（來自 `train/export.py` 的 ONNX 匯出），結束碼 0。這次 `tests/test_export.py::test_latency_scales_sanely_with_army_size` 沒有失敗。

### 沒做完或沒驗證的部分

- A/B 只打了 67/144 場，依判定規則分不出高下。
- A/B 量的是 `5340444`，不是 zip 對應的 `fd17462`。HEAD 的 bot 對 Harder／VeryHard 的勝率沒有量過（12/23 晚間已補量，見第 11 節）。

## 11. 最終組合評估：n1 模型加 a00facd 的 macro（2026-12-23）

### 結論

- **依判定規則（兩個 arm 的 95% Wilson 區間不重疊才算分出高下）：`rl` 比 `scripted` 好。**
  - `rl` 31/36（86.1%，[71.3%, 93.9%]）。
  - `scripted` 14/36（38.9%，[24.8%, 55.1%]）。
  - 兩個區間沒有重疊。這是這份報告所有 A/B 裡第一次依規則分出高下。
- 補充分析（不是判定規則）：
  - 差值 +47.2 個百分點，Newcombe 95% 區間 [+25.3, +63.3]。
  - 同 seed 配對 36 組：`rl` 勝而 `scripted` 沒勝 17 組，反過來 0 組，其餘 19 組結果相同。精確符號檢定雙尾 p ≈ 1.5×10⁻⁵。
- **跨版本比較（事後補充）：新版 `rl` 和上一輪的舊版 `rl` 分不出差別，`scripted` 也一樣。** 詳見下面「跨版本比較」。
- 72/72 場全部打完，0 場錯誤，2 場和局。

### 設定

已寫入 `evaluation/reports/2026-12-23_rl-n1-vs-scripted_harder-veryhard/config.json`：

- 程式碼：HEAD `80d7329caf7c67f095ee0f74dcc9cad18d07a50b` 的 `git archive` 快照，路徑 `~/sc2/eval_snapshots/80d7329`，bot hash `1889ecc40947…`。
  - 和 `fd17462` 相比只多了 README 與 `docs/PLAYING.md`，`bot/` 與 `models/policy.onnx` 都相同，所以結果也適用於第 10 節打包的 zip。
- arm：
  - `scripted`。
  - `rl`：模型 `~/sc2/eval_models/n1_80d7329.onnx`，是從快照複製的 `models/policy.onnx`。sha256 是 `eb74a55822f859e28f91945833ef839250387b27fc0f3c559a6c234ebd7fcb4b`，已核對和 HEAD、zip 內的模型相同。
- 格子和 `2026-12-23_rl-m3-vs-scripted_harder-veryhard` 相同：
  - 地圖：AutomatonLE、KairosJunctionLE。
  - 對手：內建 AI 的 Zerg、Terran、Protoss，難度 Harder、VeryHard，build Macro。
  - 遊戲時間上限 1800 遊戲秒，到上限算和局，和局算沒贏。
- 每格 3 場（場次 0–2），共 72 場。seed 只由「地圖、種族、難度、場次」決定，和 arm、run 名稱無關，所以和上一輪同場次的 seed 相同（例如 AutomatonLE Zerg Harder 第 0 場兩輪都是 543837850）。
- 指令：

```bash
cd ~/sc2/eval_snapshots/80d7329 && SC2PATH=$HOME/sc2/StarCraftII SC2_WSL_DETECT=0 \
  ~/sc2/venv/bin/python -m evaluation.arena run --name 2026-12-23_rl-n1-vs-scripted_harder-veryhard \
  --out-root /mnt/c/Users/USER/sc2-terran-hybrid/evaluation/reports --code-dir . \
  --arm scripted --arm rl=rl:$HOME/sc2/eval_models/n1_80d7329.onnx \
  --maps AutomatonLE,KairosJunctionLE --race Zerg,Terran,Protoss --difficulty Harder,VeryHard \
  --ai-build Macro --games 3 --game-time-limit 1800 --jobs 3
```

### 執行紀錄

- 12/23 19:19 開跑，22:01 結束，約 2 小時 42 分，牆鐘上限 10 小時沒有用到。
- 全程 `--jobs 3`，沒有降過。
  - 每 30 分鐘檢查一次，WSL 的可用記憶體最低約 2.1 GB（總共 5.9 GB），沒有低於 600 MB 的警戒線。
  - 這段時間沒有其他 session 使用星海。
- 錯誤嘗試 0 次，也沒有存 replay 失敗（`post_game_error`）的場次。
- `rl` arm 的 36 場全部是 `final_micro_mode: rl`，`policy_failures: 0`，沒有退回 scripted。

### 勝率

| Arm | 勝場／有效場次 | 勝率 | 95% Wilson 區間 | 和局 | 錯誤 | 長度中位數 |
|---|---|---|---|---|---|---|
| `scripted` | 14/36 | 38.9% | [24.8%, 55.1%] | 1 | 0 | 16.6 分 |
| `rl` | 31/36 | 86.1% | [71.3%, 93.9%] | 1 | 0 | 12.3 分 |

和局：`scripted|KairosJunctionLE|Zerg|VeryHard|002`、`rl|KairosJunctionLE|Protoss|Harder|002`，都是打到 1800 遊戲秒上限。

### 細分

每組 12 或 18 場。依同一個規則（區間不重疊），「對 Protoss」「Harder」「VeryHard」「KairosJunctionLE」這 4 組分得出 `rl` 較好；「對 Zerg」「對 Terran」「AutomatonLE」這 3 組 `rl` 也比較高，但區間重疊。

| 分組 | `scripted` | `rl` |
|---|---|---|
| 對 Zerg | 7/12（58.3%，[32.0, 80.7]） | 12/12（100%，[75.8, 100]） |
| 對 Terran | 4/12（33.3%，[13.8, 60.9]） | 8/12（66.7%，[39.1, 86.2]） |
| 對 Protoss | 3/12（25.0%，[8.9, 53.2]） | 11/12（91.7%，[64.6, 98.5]） |
| Harder | 6/18（33.3%，[16.3, 56.3]） | 15/18（83.3%，[60.8, 94.2]） |
| VeryHard | 8/18（44.4%，[24.6, 66.3]） | 16/18（88.9%，[67.2, 96.9]） |
| AutomatonLE | 11/18（61.1%，[38.6, 79.7]） | 17/18（94.4%，[74.2, 99.0]） |
| KairosJunctionLE | 3/18（16.7%，[5.8, 39.2]） | 14/18（77.8%，[54.8, 91.0]） |

- 這些分組是事後看的，而且同時比了 7 組，沒有做多重比較校正。所以這 4 組「分得出」只當參考。
- `rl` 最弱的是對 Terran（8/12）。KairosJunctionLE 對 Terran VeryHard，兩個 arm 都只有 1/3。
- 每格的勝負見 `evaluation/reports/2026-12-23_rl-n1-vs-scripted_harder-veryhard/summary.md` 的「Per cell」表，24 格每格都是 3 場。

### 跨版本比較（和第 10 節的上一輪比，事後補充）

**注意：這是兩個不同 run 的事後比較，不是事先設計的 A/B。**

- 上一輪是 `5340444` 的 bot 加 m3 模型（`7be733f0…`）。這一輪是 `80d7329` 的 bot（含 a00facd 的 macro）加 n1 模型（`eb74a558…`）。
- 上一輪有 5 格只有 2 場，所以只比兩輪都有打的同格同場次（同 seed）：
  - `rl` 少 3 組：KairosJunctionLE 對 Protoss Harder／VeryHard 第 2 場，以及對 Terran VeryHard 第 2 場。
  - `scripted` 少 2 組：KairosJunctionLE 對 Protoss Harder／VeryHard 第 2 場。
- 兩輪的執行條件不完全一樣：上一輪大多是 1 場並行，這一輪是 3 場並行。推論：對局不是即時模式，並行數照理不影響勝負，但這點沒有驗證。

| 比較 | 共同場次 | 新版勝場 | 舊版勝場 | 差值（Newcombe 95%） | 只有新版勝 | 只有舊版勝 | 符號檢定 p |
|---|---|---|---|---|---|---|---|
| `rl`：n1 + 新 macro 對 m3 + 舊 macro | 33 | 30/33 | 26/33 | +12.1 [−5.8, +29.7] | 5 | 1 | 0.22 |
| `scripted`：新 macro 對舊 macro | 34 | 14/34 | 16/34 | −5.9 [−27.8, +16.9] | 4 | 6 | 0.75 |

- **`rl` 新對舊**：新版多贏 4 場，但差值區間含 0，配對檢定也不顯著。分不出差別。
- **`scripted` 新對舊**：新版少贏 2 場，同樣分不出差別。
  - 推論：a00facd 的 macro 改動在 Harder／VeryHard 沒有看到明顯的正面或負面效果。但每邊只有 34 場，差值區間的半寬約 22 個百分點，比這小的影響量不出來。
- 兩輪都是 `rl` 明顯高於 `scripted`（上一輪 +31.7、這一輪 +47.2 個百分點）。推論：這次能依規則分出高下，主要是因為 `scripted` 這一輪比較低（38.9% 對 47.1%），以及場數從 33–34 增加到 36。這不是 `rl` 自己大幅進步造成的。

### 測試

評估結束後，在 WSL 執行 `~/sc2/venv/bin/python -m pytest -p no:cacheprovider -rfE`（HEAD `80d7329` 加這份報告的修改）：680 項全部通過，結束碼 0。這一輪沒有修改任何程式碼。

### 沒做完或沒驗證的部分

- 只量了內建 AI 的 Harder、VeryHard，以及 2 張地圖。天梯的 AIE 圖池和其他 bot 對手都沒有量過。
- 跨版本比較同時換了 macro 和模型，無法分開各自的貢獻。如果要分開，需要再跑「新 macro + m3 模型」這個 arm。
- 並行數不同（1 對 3）對結果有沒有影響，沒有驗證。
- zip 的實際對局只打 1 場 VeryEasy，只能證明 zip 在模擬天梯的環境下能載入模型並打完一場，不能證明實力。真正的天梯環境（aiarena 的 docker 映像、AIE 地圖、對手是其他 bot）沒有測過。
