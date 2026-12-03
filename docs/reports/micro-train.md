# RL micro 訓練優化報告

範圍：`train/**`、`bot/micro/**`、`scripts/wsl_train*.sh`、`models/policy.onnx` 與對應測試。
觀測（83 維）與動作（13 個）的介面沒有改，舊 checkpoint 與舊 ONNX 仍可載入。

## 結論

- **新的 `models/policy.onnx`（run m3 的 `ckpt_000254149.pt`，356 KiB）在固定協定下明顯強於舊模型、手寫 micro 與純 a-move**：even_fight 59%、slight_disadvantage 49%、outnumbered 9%；原本出貨的模型（`ckpt_001085550`）是 34%／16%／0%，a-move 是 46%／25%／1%。同一批開局的成對比較中，新模型沒有輸掉任何一場基準策略贏過的對局（見第三節）。
- **新模型的整場對局可以正常結束，出貨維持 RL 模型（m3 @254k）**：WSL 4.10 對蟲族 Easy 2 場、MediumHard 2 場全部獲勝，遊戲時間 8:43–9:42，每場 4–6 千筆 micro 指令，沒有和局；零售版 5.0.16 對 Easy 1 場 9:19 獲勝（需先繞過一個與 micro 無關的 macro 卡死，見第七節）。樣本很小（共 5 場），只能說明「不會拖成和局」，不能當勝率。dispatcher 不加重複指令過濾，理由見第六節第 9 項。
- **outnumbered 學不起來的原因是環境與回報計算的錯誤，不是超參數**：敵軍不交戰、Stimpack 從未研發、陣亡單位拿不到後續團隊獎勵（等於獎勵躲在後面）等共十二項，全部修正並有測試。舊訓練的勝率與「過關」紀錄因此不能代表實力。
- **要如實說明的限制**：新模型的增益來自「Stimpack 真的會用」加上「策略從 a-move 附近出發」（動作先驗）；PPO 之後的微調在統計上**沒有**再多帶來可測量的增益——未經訓練、只有先驗的網路在同一協定下是 59%／49%／8%。outnumbered 仍只有約一成。
- 手寫 micro 不是參考上限：它在這些情境輸給 a-move（25%／9%／0%）。
- 訓練總牆鐘時間約 5.5 小時（預算 8 小時）。WSL 完整測試（`~/sc2/venv/bin/python -m pytest -q -p no:cacheprovider`）在匯出新模型後執行：exit code 0，607 個通過、無失敗（工作目錄含其他 session 尚未提交的修改）。


## 一、為什麼 outnumbered 學不起來

主因不是超參數，而是**舊訓練環境量到的不是它宣稱的對戰**。六個原始疑點之外，查證過程另外找到幾個更嚴重的環境錯誤（下表「另外發現」）。舊的訓練曲線與「過關」紀錄因此都不能當作實力證據。

### 原始六個疑點

| # | 疑點 | 查證結果 | 處理 |
|---|---|---|---|
| 1 | 訓練時 `is_stimmed` 固定為 False | **屬實，而且實際更糟**：訓練局從未研發 Stimpack，`STIM` 動作在前三次訓練裡全部是無效指令（探針量到全程 0 個單位帶 Stim buff）。策略等於在學一個沒有效果的動作，上了天梯才第一次真的打針。 | 訓練局用 debug 生成兵營 → 自建科技實驗室 → 真的研發 Stimpack 後才開始回合；遮罩改用訓練與部署共用的 `bot.micro.actions.group_masks`（已打針不可再打、低血不可打、非陸戰隊／掠奪者不可打）。 |
| 2 | 訓練傳單位數、部署傳 supply | **屬實**：掠奪者在訓練端被少算一半，兵力比特徵的意義兩邊不同。 | 新增共用的 `bot.micro.encoder.army_supply`，訓練端改傳 supply。部署端傳的是「全軍／全圖可見敵軍」supply，與訓練的「這場交戰的雙方」仍不同，見「需要整合的事項」。 |
| 3 | 回報沒正規化、value loss 10–170 | **部分屬實**：orthogonal init 原本就有；value normalization 沒有。另外找到兩個 critic 的實作錯誤（見下）。 | 加入 `ValueNorm`（新訓練預設開，舊 checkpoint 預設關以維持原意）；epoch 10→5、minibatch 加大，依 MAPPO 論文建議。 |
| 4 | 沒有手寫 micro 的參考上限 | 屬實。量了之後發現手寫 micro **不是上限**：固定協定下它輸給單純的 a-move（見評估表）。 | 評估協定同時列出 a-move 與手寫 micro 兩條基準線。原本考慮用手寫 micro 做行為複製暖身，因為它比 a-move 還弱而放棄。 |
| 5 | 單一實例收集太慢 | 屬實。 | `train/parallel.py`：多行程同步 PPO，每個 worker 一個星海實例，learner 集中更新後廣播權重。 |
| 6 | 沒有公平的策略評估 | 屬實；訓練時的勝率還混了下列環境錯誤。 | `train/evaluate.py`：固定協定（見第三節）。 |

### 另外發現的環境錯誤（比六個疑點影響更大）

1. **敵軍不會打**。情境的敵方單位生成給 2 號玩家（內建電腦 AI），AI 會接管這些單位並把它們拉回自己基地，而不是與我方交戰。所以「以少打多」實際上常常是在追一群撤退的單位。
   修正：敵軍改生成給 3 號玩家（地圖上的空位，沒有 AI，對我方是敵對），用 `debug_control_enemy` 由環境對它下一次 attack-move（SMAC 的對手也是這個慣例）。
2. **全圖任何敵方單位都算在情境裡**。電腦 AI 自己的工兵與部隊會被編進觀測，也會阻止回合以勝利結束。v8 有 26 次更新「零受傷卻持續擊殺、最後超時」，是在刷 AI 的工兵。
   修正：把電腦 AI 削到只剩一棟補給站（它必須存在遊戲才不會結束），敵軍以 owner 過濾。
3. **每局第一個回合是假勝利**：單位還沒生成出來就判定「敵人全滅」。v8 在 1,781k 步重開局後勝率由 8% 跳到 66% 並通過升級，就是這個效應加上第 1、2 點。
   修正：雙方單位數量完全符合才開始計回合；生成失敗另外計數，不計入回合。
4. **決策間隔不同**：訓練每 16 幀決策一次，天梯 bot 每 8 幀（`MICRO_EVERY_N_STEPS=2` × game_step 4）。
   修正：訓練改 8 幀，並有測試釘住兩邊一致。
5. **戰場永遠朝東、RETREAT 走向敵人**：敵人固定在東邊，策略可以學「往東」而不是「往敵人」；RETREAT 的集結點是地圖中心，也就是雙方中間。
   修正：每回合隨機朝向；集結點在我方後方 10 格。回合版面由 `train/episode.py` 的純函式依種子產生，可離線測試。
6. **critic 的集中式輸入在更新時是錯的**：rollout 時 critic 看到「這一群的平均觀測」，PPO 更新時卻是「這個 minibatch 被打亂後的平均」，兩者分布不同。
   修正：buffer 把每一列的群體 context 存下來，更新時原樣餵回。
7. **rollout 截斷處沒有 bootstrap**：被切斷的軌跡一律當成「回合在這裡結束、後面沒有回報」。
   修正：以尚未入帳那一步的 value 作為 `last_values`。
8. **陣亡單位拿不到之後的團隊獎勵（影響最大的一個）**。獎勵是全隊共享的，但 buffer 在單位死亡的那一步就終止它的軌跡，之後的擊殺與勝利獎勵都不算給它。等於「活得越久拿越多」：衝進戰鬥的單位先死、失去獎勵，躲在後面的全拿。PPO 忠實地學到這件事——從 a-move 先驗出發的策略（m2）在平手局訓練勝率 15 萬步內由 66% 掉到 24%，熵由 0.86 升到 1.56；從零開始的 m1 則在 55 萬步時卡在 12%。這也解釋了舊訓練在「會輸的仗」上為什麼學不起來：打輸時早死反而比撐到最後吃 −20 划算。
   修正：陣亡單位的最後一筆轉移加上該回合之後的折扣團隊獎勵（回合被 rollout 切斷時以存活單位的 bootstrap 平均接續，不會跨回合）。修正後同樣設定的 m3 熵下降、勝率不再崩。
9. **電腦 AI 會把佔位用的補給站降下**，型別變成 `SUPPLYDEPOTLOWERED`，被環境清場時當成「其他建築」殺掉。對局沒有立刻結束是因為 AI 自己剛好有一棟蓋到一半的補給站，但它離戰場近，被我方單位打掉後對局以 Victory 結束，worker 要花約 100 秒重開（訓練速度因此掉了一半以上）。基準評估的四個策略沒有遇到（log 中 0 次提前結束）。
   修正：兩種型別都視為佔位建築，並改放在敵方基地後方（距戰場約 35 格）。
10. **`wsl_train_bg.sh stop` 其實停不了訓練**：以 `&` 從非互動 shell 啟動的行程繼承「忽略 SIGINT」，Python 不會丟 `KeyboardInterrupt`，訓練照跑而 pidfile 被刪掉。
   修正：`train_micro` 明確註冊 SIGINT／SIGTERM。
11. **訓練結束會覆蓋 `models/policy.onnx`**：最後一個 checkpoint 不是最好的，前兩次都把出貨模型換成退化版。
   修正：`--export` 預設關閉；要出貨的模型由評估選出後用 `scripts/export_checkpoint.py` 匯出。
12. **python-sc2 會吞掉 `on_step` 的例外並認輸**，環境的 bug 會表現成「一連串很短的敗局」而不是錯誤。
   修正：環境把例外轉成 `SystemExit(3)`，行程真的會停。

## 二、改了什麼

| 檔案 | 內容 |
|---|---|
| `bot/micro/actions.py` | 新增 `unit_mask`、`group_masks`、`STIM_CAPABLE`（訓練與部署共用的遮罩）。既有 `legal_mask` 不變。 |
| `bot/micro/encoder.py` | 新增 `is_stimmed`、`army_supply`；純量 clamp 由 `np.clip` 改為 Python 比較（`np.clip` 佔了編碼器大部分時間）。輸出數值不變。 |
| `train/episode.py`（新） | 回合規格與版面產生（純函式、由種子決定）、回合結果與 win/loss/timeout/draw 分類。 |
| `train/env.py`（重寫） | `ScenarioBot`（情境環境：研發 Stim、削弱電腦 AI、生成、判定、獎勵）與 `MicroTrainerBot`（收集與更新）。`bot/micro/dispatcher.py`、`rl_policy.py`、`scripted.py` 沒有改。 |
| `train/buffer.py` | 每步儲存 critic 的群體 context；陣亡單位計入該回合剩餘的團隊回報。 |
| `train/mappo.py` | `ValueNorm`、critic 使用儲存的 context、`explained_variance` 指標、checkpoint 帶 value-norm 統計。 |
| `train/scenarios.py` | 課程 replay：以 `replay_prob` 抽前 `replay_depth` 個已過關階段，避免最後只在「該輸的仗」上訓練而忘掉平手局，重播回合不計入升級。另有小隊練習情境 `squad_even`／`squad_mixed`／`squad_down_one`（不屬於課程、不在評估協定內）與 `stages_by_name`。 |
| `train/parallel.py`（新） | worker 行程、權重／批次訊息、逾時重啟；worker 被終止時會先關掉自己的星海實例。 |
| `train/train_micro.py` | 同步 PPO 主迴圈與新參數（`--workers`、`--rollout-steps`、`--replay-prob`、`--replay-depth`、`--stages`、`--stim-prob`、`--attack-prob`、`--action-prior`…）；明確註冊 SIGINT／SIGTERM；`--export` 預設關閉。 |
| `train/evaluate.py`（新） | 固定評估協定與報表。 |
| `scripts/wsl_train*.sh` | 不再預設匯出 ONNX（`EXPORT=路徑` 可恢復）；stop 等待時間加長到 worker 能離開對局。 |
| 測試 | 新增 `test_micro_shared`、`test_episode`、`test_env_static`、`test_parallel`、`test_micro_evaluate`；擴充 `test_buffer`、`test_mappo`、`test_scenarios`、`test_train_micro`。 |

外部來源：

- Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*（NeurIPS 2022）：value normalization、較少的 epoch、較大的 minibatch。
- 其官方實作 <https://github.com/marlbenchmark/on-policy>（MIT 授權）：只參考 `ValueNorm` 的做法（去偏的指數移動平均），`train/mappo.py` 內為獨立以 numpy 重寫，沒有複製程式碼。
- SMAC（<https://github.com/oxwhirl/smac>，MIT）：對手以 attack-move 行動的慣例；沒有使用其程式碼。

## 三、評估協定

`python -m train.evaluate --policy [名稱=]規格 ...`，規格為 `attack`（純 a-move）、`scripted`（手寫 micro）、`ckpt:路徑`、`onnx:路徑`。

- 決定性策略（argmax），每個情境 100 回合，報 Wilson 95% 區間。
- Common random numbers：第 i 回合的版面只由 `(seed, 情境, i)` 決定，所有策略打的是同一批開局。
- 部署條件：8 幀決策、Stimpack 已研發、敵軍 attack-move、隨機朝向、遮罩與 supply 用共用函式。
- 勝利 = 敵軍全滅且我方有單位存活；超時、同歸於盡都不算勝。

結果（種子 20261117；每格 100 回合；括號內為勝場，方括號為 Wilson 95% 區間）：

| 策略 | even_fight | slight_disadvantage | outnumbered |
|---|---|---|---|
| **新模型：m3 @254k（`models/policy.onnx`，以 ONNX 評估）** | **59%** [49%, 68%] (59) | **49%** [39%, 59%] (49) | **9%** [5%, 16%] (9) |
| 僅先驗、未訓練（STIM 5／攻擊最近 4） | 59% [49%, 68%] (59) | 49% [39%, 59%] (49) | 8% [4%, 15%] (8) |
| a-move（`attack`） | 46% [37%, 56%] (46) | 25% [18%, 34%] (25) | 1% [0%, 5%] (1) |
| 舊模型：第一次訓練 `ckpt_001085550`（原本出貨的 ONNX） | 34% [25%, 44%] (34) | 16% [10%, 24%] (16) | 0% [0%, 4%] (0) |
| 手寫 micro（`scripted`） | 25% [18%, 34%] (25) | 9% [5%, 16%] (9) | 0% [0%, 4%] (0) |
| m1 @582k（新環境、無先驗、陣亡回報修正前） | 20% [13%, 29%] (20) | 11% [6%, 19%] (11) | 0% [0%, 4%] (0) |
| 舊模型：v8 `ckpt_001793547` | 17% [11%, 26%] (17) | 5% [2%, 11%] (5) | 0% [0%, 4%] (0) |

同一批開局的成對比較（新模型對各策略；「只有新模型贏／只有對方贏」的場數，exact McNemar）：

| 對手 | even_fight | slight_disadvantage | outnumbered |
|---|---|---|---|
| a-move | 13／0（p=0.0002） | 24／0（p<0.0001） | 8／0（p=0.008） |
| 舊模型 `ckpt_001085550` | 25／0（p<0.0001） | 33／0（p<0.0001） | 9／0（p=0.004） |
| 手寫 micro | 34／0（p<0.0001） | 40／0（p<0.0001） | 9／0（p=0.004） |
| v8 `ckpt_001793547` | 42／0（p<0.0001） | 44／0（p<0.0001） | 9／0（p=0.004） |
| 僅先驗 | 0／0 | 3／3 | 3／2 |

說明：

- 勝負與開局版面高度相關（各策略的逐回合結果幾乎是包含關係），所以成對比較比各自的區間有力得多；單看區間，新模型與 a-move 在 even_fight 是重疊的。
- 新模型與「僅先驗」在 even_fight 的 100 回合結果完全相同，另外兩個情境只差幾場：PPO 沒有改變決定性行為的大方向。
- 可重現性：a-move 在評估最後重跑一次，結果為 46／27／3（第一次 46／25／1）。版面相同，但同一行程內先跑了別的策略、引擎內部亂數不同，每格會有約 2 場的出入。
- 基準四列（a-move、手寫、兩個舊模型）是在佔位補給站修正（e55dc98）之前跑的；那次修正只影響「對局被提前結束」的情況，而這四個策略的 log 中沒有發生過，所以沒有重跑。m1 那一列跑的過程中有一局因部隊走到敵方基地後方打掉佔位建築而提前結束（該回合自動重打）。
- 原始資料：`~/sc2/eval_micro/base_a.json`、`base_b.json`、`final_a.json`、`final_b.json`（WSL 內，未進版控）；重印表格：`python -m train.evaluate --report <json...>`。


## 四、訓練

所有訓練都在 WSL、CPU、2 個星海實例（Windows 實體記憶體不足，上限 2）下進行；checkpoint 在 `~/sc2/ckpt_<run>/`，log 在 `~/sc2/train_<run>.log`。當天訓練牆鐘時間合計約 5.5 小時（17:13–22:38，含中途停下來修 bug 與做選模評估），另加 11/17 中斷前的約 15 分鐘；2 個 worker 在機器沒有其他負載時約 220–250 unit-step／秒。

| run | 設定 | 步數 | 結果 |
|---|---|---|---|
| m1 | 從零開始，標準課程 | 58 萬 | 平手局訓練勝率 0% → 12% 後停滯，熵維持 1.9（近乎隨機）。決定性評估 12/180。**原因是下面兩個 bug，不是超參數。** |
| m2 | 加入 a-move＋Stim 先驗 | 15 萬 | 訓練勝率由 66% 掉到 24%、熵上升：PPO 在反學習先驗。由此找到「陣亡單位拿不到後續團隊獎勵」的 bug（第一節另外發現 8）。 |
| m3 | 修正後，同樣先驗（偏置 4/4），先平手局、後混合三個評估情境 | 101 萬 | 不再崩。學到「能打針就先打針」（合成觀測上 STIM 機率 0.45 → 0.89）。決定性評估與先驗持平。 |
| m4 | 尖銳先驗（6/7）、熵係數 0.001、混合三個評估情境 | 62 萬 | 熵降到 0.05，收斂回先驗的決定性行為；評估與先驗持平。 |
| m5 | 先驗（5/6）、小隊練習情境為主 | 98 萬 | 小隊情境的訓練勝率沒有上升趨勢（每次更新的 KL 約 0.0005，策略幾乎沒動）；評估與先驗持平。 |

出貨的 checkpoint（m3 @254k）是 m3 第一段訓練的結尾，重現指令：

```bash
RUN=m3 EXTRA="--workers 2 --rollout-steps 8192 --minibatch-size 1024 --stim-prob 0.75   --start-stage 2 --action-prior ATTACK_NEAREST=4,STIM=4 --entropy-coef 0.005 --replay-prob 0.3"   bash scripts/wsl_train_bg.sh start 6000000        # 跑到約 25 萬步
RUN=m3 bash scripts/wsl_train_bg.sh stop
~/sc2/venv/bin/python scripts/export_checkpoint.py ~/sc2/ckpt_m3/ckpt_000254149.pt --out models/policy.onnx
```

（續跑時要拿掉 `--start-stage`，否則每次啟動都會把課程強制回該階段。）

**動作先驗**（`--action-prior`，`train/train_micro.py::apply_action_prior`）：新訓練開始時對輸出層偏置加常數，讓初始策略接近「可打針就打針，否則攻擊最近的敵人」。理由：均勻初始策略十三個動作有十個是亂走，平手局必輸；團隊共享獎勵下「這個單位選擇開火」的訊號又很弱。這不是行為複製（沒有資料、沒有老師），只是初始化；之後的權重完全由 PPO 更新。

**訓練過程中另外修掉的問題**（都有 commit 與測試）：`stop` 送出的 SIGINT 被忽略、佔位補給站被 AI 降下後遭環境誤殺、worker 被終止時留下無主的星海行程（一度累積 8 個、約 7 GB，已手動清除並修正；這段時間我方實際存在的星海行程超過了 2 個的上限，但閒置的那幾個沒有在跑對局）。

**選模**：用與最終協定不同的種子（4242，每情境 60 回合）比較各 checkpoint，避免在最終評估的開局上挑模型。結果（三個情境合計勝場／180）：

| 策略 | even | slight | outnumbered | 合計 |
|---|---|---|---|---|
| 先驗（STIM 5／攻擊最近 4，未訓練） | 43 | 34 | 8 | 85 |
| **m3 @254k（選定）** | 46 | 33 | 6 | 85 |
| m3 @369k | 43 | 34 | 7 | 84 |
| m4 @524k、m5 @262k／@787k | 42 | 34 | 8 | 84 |
| m3 @1008k | 43 | 33 | 6 | 82 |
| m4 @262k／@623k、m5 @524k／@983k | 42 | 33 | 6 | 81 |
| 先驗（STIM 4／攻擊最近 4，未訓練） | 42 | 31 | 6 | 79 |
| 先驗：打針＋射程內集火最弱（試驗，未採用） | 39 | 31 | 5 | 75 |
| a-move | 31 | 22 | 3 | 56 |
| 先驗：打針＋全場最弱 | 27 | 15 | 2 | 44 |
| m1 @582k（無先驗） | 5 | 7 | 0 | 12 |

每格 60 回合的 95% 區間約 ±12 個百分點，所以「打針＋攻擊最近」這一群彼此沒有顯著差異；與 a-move、舊模型的差異則是顯著的。


## 五、沒做完／沒驗證

- **PPO 沒有學到超出先驗的行為**。新模型比舊模型與 a-move 強，主要來自兩件事：Stimpack 現在真的會用，以及策略從 a-move 附近出發而不是從亂走出發。PPO 之後的微調在統計上看不出額外增益（見選模表）。我認為瓶頸是功勞分配：十個單位共享一個團隊獎勵，單一單位的決策訊號太弱。小隊練習情境（m5）是針對這點的嘗試，但跑了 98 萬步（約 1.1 萬回合）也沒有看到差異。
- **outnumbered（10 對 14）仍然只有一成左右**。打針的 a-move 在這個兵力差下的上限大概就是這樣；要再高需要風箏、集火、撤退這類協同行為，目前的訓練沒有學出來。這個情境本來就是「不該接的仗」，ladder 上應由戰術層避免。
- **整場對局只做了「能不能正常結束」的驗證，樣本很小**（第七節：新模型 5 場、舊模型 5 場、手寫 2 場，單一地圖、只對蟲族）。整場勝率的 A/B 仍應以 `evaluation.arena` 的大樣本為準，那不在我的範圍。另外，訓練／評估時 Stim 冷卻一到就會再打（血量 >25% 時），長時間交戰是否划算沒有單獨量過。
- **舊模型拖成和局的原因沒有查明**。我在 WSL 對 Easy 重現到一場拖長的對局（16:49、7.8 萬筆指令），但沒有重現和局，也沒有逐步追它在做什麼（它已不是出貨模型）。第七節的解釋標為推論。
- **部署端的輸入與訓練仍有差異**（supply 語意、RETREAT 距離，見第六節），在 `hybrid_bot` 改之前，新模型在實戰看到的兵力比特徵會偏離訓練分布。
- **其他種族／兵種沒有訓練**。情境只有陸戰隊＋掠奪者對同兵種（以及前兩階段的小狗）。對蟲族、神族單位的行為是外推。
- 選模表每格只有 60 回合；`train/evaluate.py` 沒有平行化（一個行程一個實例），也沒有中途存檔（中斷就沒有 JSON）。
- `tests/test_export.py::test_latency_scales_sanely_with_army_size` 在機器同時跑多個星海時曾失敗過一次（延遲量測受負載影響）；最後一次完整測試時通過。
- 未借用任何外部程式碼；只參考了第二節列出的做法。


## 六、需要整合的事項（`bot/hybrid_bot.py`，不在我的範圍）

1. **遮罩改用共用函式**：把逐單位的 `legal_mask(...)` 換成 `group_masks(units, can_stim=can_stim)`（`bot.micro.actions`）。行為與現在相同，但之後兩邊不會再分歧。
2. **supply 改傳本場交戰的雙方**：`encode_group(..., own_supply=army_supply(units), enemy_supply=army_supply(enemies))`（`bot.micro.encoder`）。現在傳的是全軍與全圖可見敵軍，訓練看到的是交戰雙方；兵力比特徵在大後期會偏離訓練分布。
3. **決策間隔**：`tests/test_env_static.py` 會檢查 `DECISION_FRAMES == MICRO_EVERY_N_STEPS × 4`。若調整 `MICRO_EVERY_N_STEPS` 或 game_step，訓練端要一起改。
4. **`enemy_targets`（被誰瞄準）特徵**：訓練與部署都沒有傳，特徵恆為 0。兩邊一致所以不是錯，但是佔位的死特徵；要啟用需兩邊同時改並重訓。
5. **RETREAT 的集結點**：訓練時在我方後方約 10 格；部署時是主基地外的集結點，距離遠得多。方向語意一致（遠離敵人），距離不同。
6. **新模型在實戰的行為**：只要 `can_stim` 為真、單位血量高於 25% 且沒有 Stim buff，就會打針；其餘時間幾乎都是 `ATTACK_NEAREST`。`hybrid_bot` 只在附近有敵人時才呼叫 micro，所以不會空打，但長時間交戰會每 11 秒再打一次。若戰術層想限制（例如沒有醫療艇時不連打），目前只能透過 `can_stim` 參數。我只做了小樣本的整場驗證（第七節）；上線前仍建議用 `evaluation.arena` 跑一輪 `rl:models/policy.onnx` 對 `scripted` 的大樣本 A/B。
7. **README**：訓練指令已變（`RUN=<名稱> EXTRA="--workers 2 ..." bash scripts/wsl_train_bg.sh start <steps>`）；訓練不再自動寫 `models/policy.onnx`（挑好 checkpoint 後用 `scripts/export_checkpoint.py` 匯出）；`wsl_train_bg.sh stop` 現在真的會存檔後停止；新增 `python -m train.evaluate`。README 不在我的範圍，請負責的 session 更新。
8. `tests/test_scenarios.py::test_no_scenario_claims_to_script_the_enemy` 的說明文字（「引擎不接受對敵方單位下指令」）已不準確：`debug_control_enemy` 可以。測試本身仍通過（情境定義裡確實沒有這個欄位，敵軍行為在 `EpisodeSpec.enemy_attacks`），我沒有動它。
9. **dispatcher 不加「略過與目前指令相同的重複指令」**（父 session 12/03 的提問，我判斷不改）。理由：
   - python-sc2 已經做了這件事：`BotAI._do_actions` 送出前會用 `prevent_double_actions`（`sc2/bot_ai_internal.py`）濾掉「ability 相同且目標單位或目標座標相同」的指令。在 dispatcher 再做一次不會減少任何送進遊戲的指令，只會讓 `orders_issued` 這個計數變小。
   - `orders_issued` 數的是 dispatcher 被要求下的指令，不是實際送出的指令，所以「50 萬筆」高估了送出量；但 replay 大小確實跟著它長（第七節：7.8 萬筆時 460 KB，8 千筆時 54 KB），表示舊模型的指令大多**不是**重複指令——它在攻擊、撤退、移動之間來回切換，每一筆都和單位目前的指令不同，去重濾不掉（推論：我沒有逐筆記錄送出的指令）。
   - 濾不掉的那些是刻意的：`MOVE_*` 的目標是「單位目前位置＋固定步長」，每次決策都是新座標；`STIM` 與 `HOLD` 沒有可比對的持續指令。要減少它們得改動作語意，訓練與固定協定的評估都要跟著重跑。
   - 新模型不需要：它幾乎只下 `ATTACK_NEAREST` 與打針，整場 4–6 千筆、replay 36–46 KB，比手寫 micro（7–10 千筆、90–121 KB）還少，離 4 MiB 上限差兩個數量級。
   - 若之後仍想讓 log 的數字反映實際送出量，建議在 `hybrid_bot` 的 `on_end` 另外統計，而不是改 dispatcher。
10. **零售版 5.0.16 上 macro 會卡死，與 micro 無關（`bot/macro/build_order.py`，不在我的範圍，我沒有改）**。12/03 23:37 起我在零售版跑 `run.py --local --map AutomatonLE --race Zerg --difficulty Easy`，`--micro rl` 與 `--micro scripted` 各一場都是 Defeat、`orders=0`（10:53、11:26）。診斷：零售版開局是 8 個工兵、補給 8/13；`MacroConfig.first_depot_supply = 14`，而 `depots_wanted()` 在還沒有補給站時要等 `supply_used >= 14` 才蓋第一座，補給上限 13 時永遠達不到。實測狀態停在 13/13、13 個工兵、只有一座指揮中心，礦一路累積到 6450，planner 每步只發 `TRAIN_WORKER`、`BUILD_BARRACKS`、`RALLY`。WSL 4.10 開局是 12/15，所以不受影響。這與父 session 稍早在零售版跑出 scripted 獲勝的結果不一致，我不知道差別在哪（同一份 `bot/` 程式碼；8df4a6e 之後只有 `run.py` 變動）。在記憶體中把門檻改成 12（不動 repo）之後，零售版對局就正常進行（第七節）。


## 七、整場對局驗證（12/03 23:09–12/04 00:26 補充）

目的：確認出貨模型放進 `hybrid_bot` 後整場對局能正常結束，不會像父 session 回報的舊模型那樣拖成和局。

條件：HEAD `8cf7f12`（`bot/` 與 8df4a6e 的 macro 相同）、AutomatonLE、對內建電腦蟲族（Macro build）、非 realtime。WSL 用 `evaluation.arena run`（遊戲時間上限 1800 秒，超過判 Tie），輸出放在 WSL 的 `~/sc2/micro_fullgame/`，沒有寫進 repo。我方同時最多 2 個星海實例。

| 環境 | 難度 | micro | 結果 | 遊戲時間 | `orders_issued` | replay 大小 |
|---|---|---|---|---|---|---|
| WSL 4.10 | Easy | **新模型 m3 @254k** | Victory | 8:43 | 4,430 | 36 KB |
| WSL 4.10 | Easy | **新模型** | Victory | 9:04 | 4,163 | 40 KB |
| WSL 4.10 | MediumHard | **新模型** | Victory | 9:42 | 6,165 | 46 KB |
| WSL 4.10 | MediumHard | **新模型** | Victory | 9:01 | 5,941 | 42 KB |
| WSL 4.10 | MediumHard | 手寫 micro | Victory | 11:01 | 10,363 | 121 KB |
| WSL 4.10 | MediumHard | 手寫 micro | Victory | 9:31 | 7,321 | 90 KB |
| WSL 4.10 | MediumHard | 舊模型 `ckpt_001085550` | Victory | 11:12 | 19,767 | 127 KB |
| WSL 4.10 | MediumHard | 舊模型 | Victory | 10:07 | 16,990 | 97 KB |
| WSL 4.10 | Easy | 舊模型 | Victory | 9:26 | 8,329 | 54 KB |
| WSL 4.10 | Easy | 舊模型 | Victory | **16:49** | **77,722** | **460 KB** |
| 零售版 5.0.16 | Easy | **新模型**（門檻繞過） | Victory | 9:19 | 3,934 | 未存 |
| 零售版 5.0.16 | Easy | 舊模型（門檻繞過） | Victory | 9:51 | 7,456 | 未存 |
| 零售版 5.0.16 | Easy | 新模型（未繞過） | Defeat | 10:53 | 0 | 17 KB |
| 零售版 5.0.16 | Easy | 手寫 micro（未繞過） | Defeat | 11:26 | 0 | 未存 |

- **新模型 5 場全部正常獲勝**，遊戲時間 8:43–9:42，沒有和局，沒有 policy 失敗退回 scripted（`policy_failures = 0`）。指令量與 replay 都是三組中最小的。
- **舊模型的拖長現象部分重現**：WSL 對 Easy 的第二場打了 16:49、7.8 萬筆指令、replay 460 KB，是同組另一場的近十倍；其餘四場正常。沒有重現父 session 的 39 分鐘和局。
- 推論（未逐步驗證）：舊模型在合成的交戰觀測上有 11–17% 的機率選 `RETREAT`（新模型約 0–1%），而部署時的 RETREAT 是走回基地外的集結點。單位退出交戰半徑後又被戰術層送回前線，再進入交戰，於是長時間處於「交戰中」卻不輸出傷害，指令在攻擊與撤退之間來回切換。新模型幾乎不選 RETREAT，所以沒有這個行為。
- 零售版最後兩列的敗局是第六節第 10 項的 macro 卡死（開局補給 8/13，第一座補給站的門檻 14 達不到），micro 整場沒有被呼叫，與模型無關。「門檻繞過」的兩場是用暫存區的腳本繼承 `TerranHybridBot`，在第一步把 `planner.cfg.first_depot_supply` 換成 12，其餘與 `run.py --local` 相同。
- 限制：單一地圖、只對蟲族、每格 1–2 場；零售版的勝負不能當實力（版本與 4.10 不同）。這些對局只回答「能不能正常結束」。
