# 論文發表規劃與創新性盤點（v1.5.0 / v2.0.0 研究路線）

最後更新：2026-12-29。本文件記錄若未來（預計 v1.5.0 完成聯賽與全層 ONNX、或 v2.0.0 擴展至全兵種後）要將本專案整理為學術論文所需的核心論點、創新性誠實盤點、必補實驗與投稿策略。

---

## 一、誠實盤點：我們有沒有「超越現有論文」的真正創新？

審稿人對 StarCraft II 論文最常問的一句話是：**「AlphaStar (2019) 已經用強化學習打到宗師了，你的科學貢獻是什麼？」**

我們必須誠實區分「**借鏡現有文獻的紮實工程組合**」與「**真正超越現有論文的新穎貢獻**」：

### 1. 屬於現有文獻的組合（不可過度宣稱為首創，應正確引用）
- **DAgger / 監督預熱 + PPO 微調**（Ross et al. 2011; Vinyals et al. 2019 *AlphaStar*）
- **Dueling Advantage 分解 + 保守離線 RL 門檻**（Wang et al. 2016; Kumar et al. 2020 *CQL*）
- **Out-of-fold Temperature Scaling 校準**（Guo et al. 2017）
- **PFSP 動態弱項對手抽樣 + AlphaStar KL 先驗錨點**（Vinyals et al. 2019）

### 2. 我們真正具備發表價值、超越現有 RTS AI 論文的 3 項原創貢獻

#### 創新點 1：建議特徵條件化的「漸進式規則→工具呼叫移交」架構（Progressive Rule-to-Tool-Calling Handoff）
- **與現有論文的差異**：
  - **端對端大模型派**（AlphaStar, DI-star, ROA-Star）：直接從原始空間/單位列表端對端輸出數千維動作，需要數百顆 TPU／GPU 跑數週，且無法單獨驗證或熱抽換某一層。
  - **傳統混合 Bot 派**（Sharpy, Ares, MicroMachine 等）：手寫規則永遠鎖死經營與戰術，最多只在局部微操塞 RL。
- **我們的做法**：將所有非微操層（`strategy`、`macro_tools`、`battle`）抽象為**帶合法性遮罩的序列工具呼叫（Sequential Masked Tool-Calling）**，並把既有規則引擎的建議轉成**輸入特徵（`rule_*` / `advice_*`）而非覆寫權**。
- **核心科學價值**：
  - 在**單台無 GPU 叢集的消費級筆電**（全部 5 層 ONNX 總大小 `< 1 MB`、單核 CPU 推論 `< 1 ms/step`）上，建立出一條**單調安全、可逐層驗證的「0% → 100% 神經網路接管」路徑**——每一層只有在外推測試顯著贏過純規則時才正式接管，徹底解決低算力 RTS RL 常見的「全盤交給神經網路就崩盤」難題。

#### 創新點 2：一顆全程校準勝率網路同時驅動「零誤投加速訓練」＋「跨層 TD($\lambda$) 信用分配」（Dual-Use Calibrated Win-Rate Critic）
- **與現有論文的差異**：
  - 既有 RTS RL 論文不是把必敗局硬撐到 30 分鐘（浪費 30%–50% 訓練算力），就是靠手寫啟發式提早結束；同時每個模組各自訓練未校準的 Value Head。
- **我們的做法**：以 **1:1 勝敗平衡加權 ＋ Out-of-fold 溫度校準** 訓練單一極輕量 `winrate.onnx`（實測 1,286 場 / 41,721 局勢點，開場 51.3%，全程 7 個區間校準誤差僅 **1%–2%**），同時扮演三種角色：
  1. **訓練算力倍增器**：以 0 誤投門檻（`0 won games falsely surrendered`）在敗局平均提早 120+ 秒結束，直接省下大量無效模擬時間。
  2. **跨層共享勢能 Critic**：透過 $V(s_{t+1}) - V(s_t)$ 為 1–2 秒高頻 `macro_tools.onnx` 與 30 秒 `strategy.onnx` 提供低變異數 TD($\lambda$) 優勢訊號，解決 15 分鐘長時程對局的功過歸因（Credit Assignment）。
  3. **人類可解釋介面**：即時輸出已校準的勝率曲線，讓開發者與觀眾直接診斷哪一波團戰或決策導致崩盤。

#### 創新點 3：事件驅動非同步多時間尺度分層決策（Event-Driven Asynchronous Multi-Timescale Hierarchy）
- **與現有論文的差異**：
  - 傳統分層 RL（HRL）採固定週期（例如每 30 秒高層、每 5 秒中層），面臨兩難：週期太長會對快攻／空軍轉型／閃電伏擊反應太慢；週期太短又會讓決策抖動、信用分配崩壞。
- **我們的做法**：保留固定低頻基線週期，但加入**領域突發事件中斷喚醒**（敵軍進家、偵查到大型空軍／隱形／高階科技提前喚醒戰略層並解除 150 秒鎖定；交戰中血量驟降 ≥25%、敵軍突增 ≥12 人口、新架敵方坦克在 1.5 秒內喚醒交戰層），**完全不增加模型參數量與正常狀態下的決策雜訊**，卻將危機反應延遲縮短 4–10 倍。

---

## 二、適合投稿的目標舞台（由高命中率到高影響力）

| 會議 / 期刊 | 領域定位 | 適合時間點 | 關鍵門檻 |
|---|---|---|---|
| **AIIDE**（AAAI 旗下遊戲 AI 頂會） | RTS / SC2 Bot 論文大本營，最重視系統架構與實戰可重現性 | **v1.5.0 完成後** | 完整消融實驗 ＋ AI Arena 天梯 Elo ＋ 開源可重現 |
| **IEEE CoG**（Conference on Games） | 遊戲 AI 核心國際會議，特別歡迎低算力／消費級硬體突破 | **v1.5.0 完成後** | 算力對比表 ＋ 多對手池對戰數據 |
| **IEEE Transactions on Games (ToG)** | 遊戲 AI 領域旗艦期刊（適合長文完整呈現系統＋實驗） | **v2.0.0 完成後** | 加上全兵種微操 ONNX ＋ 跨版本/真人對戰評估 |
| **NeurIPS / ICML / RLC Workshop** | Decision Making / Offline RL / Game AI Workshop | **v1.4.2 – v1.5.0** | 聚焦「保守離線 RL + 校準 Critic + 工具呼叫移交」方法論 |

---

## 三、邁向論文發表必須補齊的實驗清單（v1.5.0 → v2.0.0）

論文的成敗 70% 在實驗章節。我們現在就已經在維護同種子 54 場對照與乾淨 git 紀錄，未來只要系統化補齊以下 **5 組實驗**：

### 實驗 1：完整逐層消融實驗（Ablation Study）
在固定未見地圖與固定隨機種子（建議 ≥108 場，涵蓋三族 × 多難度 × 多開局）下，逐一開關各層模型與訓練技巧，畫出勝率與 95% 信賴區間：
1. `Pure Rules`（全規則基準）
2. `+ policy.onnx`（每 8 格 vs 每 4 格 vs 每 1 格＋殘血後拉）
3. `+ macro_tools.onnx`（模仿 vs 終局 RL vs `winrate.onnx` TD($\lambda$) Critic + KL 錨點）
4. `+ battle.onnx`（原始 Q 學習 vs Dueling + IPW + 保守門檻 vs ＋1.5 秒事件喚醒）
5. `+ strategy.onnx`（固定 30 秒 vs 事件驅動喚醒）
6. `+ Active Vision Tools`（有無 `HOLD_TOWER` / `SCOUT_MAP` 與職業級偵查特徵）

### 實驗 2：外部公開基準（脫離內建作弊電腦）
審稿人一定會質疑「只打內建作弊 AI 不代表真實強度」。必須補上：
- **AI Arena 公開天梯（≥ 150–200 場）**：記錄各版本（v1.2.0 → v1.4.x → v1.5.0 → v2.0.0）的 Elo 成長曲線與分族勝率。
- **開源強 Bot 基準對戰（Gauntlet）**：本機對戰 5–8 支公開開源的 SC2 強 Bot（涵蓋三族與快攻/營運/奇招風格），回報勝率矩陣。
- **新舊版本循環賽（Round-Robin）**：`v1.2.0`, `v1.3.2`, `v1.4.0`, `v1.5.0`, `v2.0.0` 互打，驗證無遺忘且真實壓制力單調上升。

### 實驗 3：算力、延遲與模型規模對比表（Compute-Efficiency Comparison）
製作與 AlphaStar、DI-star、ROA-Star 及主流開源 Bot 的硬體效率對照表：
- 總參數量 / 磁碟大小（MB）
- 推論延遲（ms/step，單核 CPU vs GPU）
- 總訓練成本（Laptop CPU-hours vs TPU/GPU-days）
- 訓練期早停節省比例（有/無 `winrate.onnx` 速投的每小時對局量）

### 實驗 4：校準度與 Critic 品質驗證
- 繪製 `winrate.onnx` 的 **Reliability Diagram（校準曲線）** 與 **ECE（Expected Calibration Error）**：對比「未平衡直接訓練」vs「1:1 平衡＋溫度校準」。
- 展示同局勢下「終局獎勵 RL」vs「`winrate.onnx` TD($\lambda$) Critic RL」的樣本效率曲線（多少場對局就收斂）。

### 實驗 5（v2.0.0 加分項）：跨版本泛化與真人對戰
- 展示同一組權重在 **4.10.0（天梯版）** 與 **5.0.16（最新零售平衡版）** 的零微調泛化能力。
- 若有條件，收集與不同段位人類玩家（白金／鑽石／大師）的匿名對局數據，客觀標定人類相對實力。

---

## 四、建議論文架構（IEEE CoG / AIIDE 8 頁標準格式）

1. **Abstract**：問題（大算力 RTS RL 不可重現 vs 規則 Bot 缺乏適應力）→ 解法（<1 MB 5 層事件驅動 Tool-Calling ONNX ＋ 校準勝率 Critic）→ 關鍵數據（單台筆電訓練、全層超越規則、AI Arena Elo 提升）。
2. **Introduction**：RTS 的長時程、不完全資訊與組合動作空間挑戰；列出上述 3 項原創貢獻。
3. **Related Work**：AlphaStar / DI-star / ROA-Star（大算力端對端）、混合型 SC2 Bot、Offline RL (CQL/AWR/Dueling)、HRL 與校準 Critic。
4. **System Architecture**：5 層 ONNX 介面圖（Mermaid/TikZ）、合法工具遮罩與建議特徵、事件驅動中斷機制。
5. **Training Methodology**：離線職業回放解析、Dueling+IPW 保守交戰學習、雙用途校準 `winrate.onnx`、TD($\lambda$) + KL 錨點 + PFSP + Exploiter 聯賽。
6. **Experiments & Ablations**：上述 5 組實驗圖表、勝率與 Elo 統計顯著性檢定（Wilson CI / 雙尾檢定）。
7. **Limitations & Ethical/Reproducibility Statement**：誠實討論單兵微操上限、對極端奇招的弱點、並公開程式碼、種子與訓練腳本（高度加分！）。

---

## 五、超越現有公開論文的前沿探索（v2.0+ 頂會突破點）

上述 3 項原創屬於「極強的低算力系統整合創新」（足以投稿 AIIDE / IEEE CoG / IEEE ToG）。若要進一步跨進 NeurIPS / ICML 級的原創演算法領域，v2.0+ 規劃兩項公開文獻幾乎尚未在完整 SC2 對局驗證過的前沿方向：

1. **反事實「勝率斷崖」手術訓練（Counterfactual Inflection-Point Branching）**：
   - 利用全程校準 `winrate.onnx` 自動偵測每場敗局中「30 秒內勝率暴跌超過 25% 的轉折斷崖」，直接抽取該時間點的雙方兵力配比與陣型，自動生成局部微操／戰術考場反覆重打 50 次替代策略——把 100% 算力集中在真正決定勝負的 15 秒，而非從 0:00 重演整場。
2. **從職業回放自動演化工具庫（Self-Expanding Tool-Calling RL）**：
   - 直接從職業回放的 `replay.game.events` 自動挖掘高勝率時序組合技（Macro-Options），動態註冊成新的 `Toolbox` 工具並以保守離線 RL 篩選保留或淘汰，讓 Agent 自主擴充工具庫。

---

## 六、何時啟動寫作？
- **現在（v1.4.x）**：維持「每次改動必跑同種子對照＋留存 JSON 紀錄＋不造假不誇大」的實驗紀律即可，暫不花時間寫論文正文。
- **v1.5.0 完成時**（5 層全 ONNX 實戰超越純規則 ＋ Exploiter 聯賽 ＋ AI Arena 150+ 場 Elo 達標）：即可啟動完整消融實驗並撰寫 **AIIDE / IEEE CoG** 投稿初稿。
- **v2.0.0 完成時**（全兵種統一控兵 ONNX ＋ 跨版本/真人測試）：可進一步擴寫投向 **IEEE Transactions on Games (ToG)** 期刊。
