# 實際開遊戲對局測試

這台電腦已經裝好所有需要的東西，照下面的指令就能開局。每一節最後都寫了哪些是實測過的、哪些沒有。

## 0. 先知道的三件事

- **有兩套星海，用途不同，不用切換。**
  - Windows 零售版（`D:\ProgramData\StarCraft II`，5.0.16）：有畫面，用來看 AI 打、自己下場。本文件第 1–4 節都用它。
  - WSL 裡的 headless 版（4.10）：沒有畫面，用來訓練與大量評估（第 5 節）。AI Arena 天梯也是 4.10，所以**勝率以 WSL 的量測為準**，零售版只用來看。
- **所有指令都在專案資料夾執行**，Python 用專案內的 `.venv-win`：

  ```powershell
  cd C:\Users\USER\sc2-terran-hybrid
  ```

- **第一次由指令啟動零售版會很慢。** 星海視窗出現到真正進入對局要 30 秒到 5 分鐘（電腦同時開很多程式時最慢）。如果視窗停在「Preparing game data」下載畫面，指令會以 `TimeoutError: Websocket` 失敗，等它下載完再跑一次即可（這台電腦已經下載過）。

## 1. 看 AI 打內建電腦

```powershell
.\.venv-win\Scripts\python.exe run.py --local --map AutomatonLE --race Zerg --difficulty Easy --micro rl --replay replays\my_game.SC2Replay
```

- 會跳出一個星海視窗，AI 是人族，對手是內建電腦。
- 不加 `--realtime` 時遊戲會盡量快轉，一場約 10 分鐘的對局實際要等 15–25 分鐘（視電腦負載）。
- 想用正常速度看，加上 `--realtime`。
- 結束後終端機會印出 `Result: Result.Victory`（或 `Defeat`、`Tie`），以及 AI 下了多少指令、遊戲時間。

| 參數 | 可用的值 | 說明 |
|---|---|---|
| `--micro` | `rl`、`scripted` | `rl` 用訓練出來的模型控兵，`scripted` 用手寫規則控兵 |
| `--difficulty` | `VeryEasy`、`Easy`、`Medium`、`MediumHard`、`Hard`、`Harder`、`VeryHard`、`CheatVision`、`CheatMoney`、`CheatInsane` | 內建電腦的難度，預設 `Hard` |
| `--race` | `Zerg`、`Protoss`、`Terran`、`Random` | 對手的種族，預設 `Zerg` |
| `--map` | 見下方 | 地圖名稱，預設 `AutomatonLE` |
| `--replay` | 檔案路徑 | 把對局存成 replay |
| `--realtime` | （不用給值） | 用正常速度進行 |
| `--model` | `.onnx` 檔案路徑 | 換一個模型檔，預設 `models\policy.onnx` |

可用地圖（放在專案的 `maps\`）：`AutomatonLE`、`KairosJunctionLE`、`BlueshiftLE`、`CeruleanFallLE`、`ParaSiteLE`、`PortAleksanderLE`、`StasisLE`、`CyberForestLE`、`KingsCoveLE`、`NewRepugnancyLE`、`YearZeroLE`。

**實測過：**
- 2026-12-23，目前的程式與模型：對蟲族 Hard，`--micro rl` 11:16 獲勝，replay 有存下來。
- 2026-12-04，前一版程式與模型：對蟲族 Easy，`--micro rl` 9:07 獲勝、`--micro scripted` 10:17 獲勝。

**沒測過：** 零售版上 Hard 以上的難度、蟲族以外的對手、AutomatonLE 以外的地圖、bot 對電腦時加 `--realtime`；目前的程式在零售版用 `--micro scripted`。

## 2. 自己下場跟 AI 打

```powershell
.\.venv-win\Scripts\python.exe run.py --human --map AutomatonLE --race Zerg --micro rl
```

- 會跳出**兩個**星海視窗：一個是你（`--race` 在這裡是**你的**種族），另一個是 AI 的。操作你自己的那個視窗就好。
- 一定是正常速度。
- 想比較兩種控兵方式，把 `--micro rl` 換成 `--micro scripted`。
- 要存 replay 一樣加 `--replay replays\檔名.SC2Replay`。
- 打完（或按 F10 投降）後兩個視窗會自己關掉。

**實測過（2026-12-04，前一版程式與模型、`--micro rl`）：** 兩個視窗都進入對局，模型載入成功，AI 運作兩分半沒有出錯。目前的程式沒有重測這個模式。
**沒測過：** 真的有人操作打到結束、結束後存 replay。我沒辦法代替你打，這一段要請你實際打一場確認。

## 3. 讓朋友跟 AI 打

| 做法 | 可行性 |
|---|---|
| 朋友來用這台電腦 | 跟第 2 節完全一樣 |
| 朋友在自己的電腦上跑 | 可行但沒測過，步驟見下 |
| AI 在你的電腦跑，朋友從自己的電腦連進來 | 有這個模式，但**沒有在兩台電腦上測過**，見 3.1 |
| 在 Battle.net 的自訂遊戲大廳開房間 | 做不到：bot 只能加入由程式啟動的對局 |

朋友在自己電腦上跑的步驟（**沒有在第二台電腦上測過**）：

1. 安裝星海爭霸 II（免費版即可）並至少啟動過一次。
2. 安裝 Python 3.12 或 3.13。
3. 把整個專案資料夾複製過去，**不要**複製 `.venv-win`（它綁定這台電腦的路徑），`maps\` 不要複製：地圖是暴雪的檔案，請朋友自己下載地圖包（Blizzard 的 s2client-proto 專案 README 有連結），解壓到專案的 `maps\`。
4. 在專案資料夾建立環境：

   ```powershell
   py -m venv .venv-win
   ```

   ```powershell
   .\.venv-win\Scripts\pip install burnysc2==7.3.0 onnxruntime numpy
   ```

5. 執行第 2 節的指令。

### 3.1 AI 在你的電腦，朋友從自己的電腦連進來

**你這台（主機）：**

```powershell
.\.venv-win\Scripts\python.exe run.py --host-game --map AutomatonLE --micro rl
```

- 會開一個星海視窗（AI 的），建立對局後印出你的位址和朋友要執行的指令，然後等朋友加入。
- 印出來的位址是預設網路卡的位址。用 VPN 或有多張網路卡時可能不對，用 `--host-ip 位址` 指定朋友連得到的那一個。
- 要存 replay 一樣加 `--replay replays\檔名.SC2Replay`。

**朋友那台：**

1. 安裝星海爭霸 II 並更新到跟你相同的版本，至少啟動過一次。
2. 安裝 Python 3.12 或 3.13，然後 `pip install burnysc2==7.3.0`。
3. 只需要專案裡的 `run.py` 這一個檔案，不需要模型，也不需要 `bot\`。
4. 把跟你同一張地圖的檔案放在 `run.py` 旁邊的 `maps\` 資料夾（例如 `maps\AutomatonLE.SC2Map`）。這一步是必要的：兩邊的程式會各自把自己那份地圖交給自己的星海。
5. 執行你那邊印出來的那行指令（`--race` 換成朋友要玩的種族，`--map` 要跟你用的相同）：

   ```powershell
   python run.py --join 192.168.1.23 --map AutomatonLE --race Zerg
   ```

**網路條件：**

- 兩台電腦要能直接互連：同一個區域網路，或用 VPN 類的虛擬區網工具。隔著一般家用路由器、沒有做通訊埠轉發的網際網路連線不會通。
- 對局使用 14380 到 14383 這四個連接埠，TCP 和 UDP 都會用到，兩邊都要放行（Windows 防火牆第一次會跳出詢問）。要換連接埠，兩邊都加 `--net-port 數字`，數字要相同。
- 位址只能填數字形式（例如 `192.168.1.23`），不能填電腦名稱。

**出問題時會看到什麼：**

- 位址填錯或網路不通：朋友那邊**不會報錯**，只會一直停在等待；按 Ctrl+C 結束，確認位址和防火牆後再試。
- 朋友那邊沒有地圖、地圖不同或遊戲版本不同：朋友那邊幾秒內結束，並印出 `Could not join the game:` 加上原因（例如 `MapDoesNotExist`）。你這邊會繼續等，朋友修好後可以直接再加入，不用重開。

**實測過（2026-12-25，WSL 的無畫面 4.10 版，同一台電腦開兩個星海，經由非本機迴路的位址）：**

- 朋友端故意不提供地圖：被拒絕並印出 `MapDoesNotExist`，主機端繼續等待。
- 接著朋友端正常加入同一個主機：模型載入成功，AI 在 8 分 31 秒獲勝，兩邊各存一份 replay，都正常結束，沒有殘留的星海。
- 朋友端故意填一個沒有人在的位址：4 分鐘內進不了對局，主機端這段時間一直維持等待、沒有出錯。
- 對局中觀察到 UDP 14380、14382 與 TCP 14381、14383 都有在使用。

**沒測過：** 真的用兩台電腦連線；零售版 5.0.16（上面都是 Linux 4.10）；Windows 防火牆實際的詢問與放行；主機等朋友加入超過 4 分鐘會不會逾時。

## 4. 看 replay

- 零售版打出來的 replay 在專案的 `replays\`。先從 Battle.net 啟動並登入星海，再雙擊 `.SC2Replay` 檔。
- 已經有三個可以看：`replays\retail_final_rl_hard.SC2Replay`（目前的模型，對 Hard）、`replays\retail_rl_easy.SC2Replay`（前一版模型，對 Easy）、`replays\retail_scripted_easy.SC2Replay`（手寫控兵，對 Easy）。
- WSL 批次評估的 replay 在 `evaluation\reports\<名稱>\replays\`，是 4.10 版，零售版要先下載舊版資料才能播，步驟在 `docs\reports\eval-pack.md` 第 6 節。

**沒測過：** 我沒有實際用零售版打開任何一個 replay（需要你登入 Battle.net）。

## 5. 大量對局量勝率（WSL，沒有畫面）

想知道「改了之後有沒有變強」，要用這個，不要用零售版一場一場看。

```powershell
wsl.exe -e bash -lc 'cd /mnt/c/Users/USER/sc2-terran-hybrid && export SC2PATH=$HOME/sc2/StarCraftII SC2_WSL_DETECT=0 && ~/sc2/venv/bin/python -m evaluation.arena run --name my-test --arm scripted --arm rl=rl:models/policy.onnx --maps AutomatonLE --race Zerg --difficulty Harder --games 5 --jobs 2'
```

- 兩個 `--arm` 會用同樣的種子各打 5 場，結果在 `evaluation\reports\my-test\summary.md`，含勝率與 95% 信賴區間。
- 中斷後重跑同一行指令會接著跑。
- 完整用法在 `docs\reports\eval-pack.md` 第 1 節。

只比較控兵（小規模交戰，不打整場）：

```powershell
wsl.exe -e bash -lc 'cd /mnt/c/Users/USER/sc2-terran-hybrid && export SC2PATH=$HOME/sc2/StarCraftII SC2_WSL_DETECT=0 && ~/sc2/venv/bin/python -m train.evaluate --policy attack --policy scripted --policy new=onnx:models/policy.onnx'
```

## 6. 常見問題

| 現象 | 原因與處理 |
|---|---|
| `TimeoutError: Websocket` | 星海還在下載資料或啟動太慢。等視窗裡的下載跑完，再執行一次 |
| `OpenBLAS error: Memory allocation still failed` | 電腦記憶體不夠（同時開太多程式）。先執行下面兩行再跑，或關掉其他程式 |
| 結果是 `Tie` | 對局拖太久沒分出勝負。最早的模型常這樣；之後的模型在 VeryHard 的 33 場裡出現過 2 場 |
| 終端機顯示 `MICRO: scripted` 但你指定了 `rl` | 模型載入失敗，自動改用手寫控兵。確認 `models\policy.onnx` 存在 |

記憶體不足時先執行：

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
```

```powershell
$env:OMP_NUM_THREADS = '1'
```

## 7. 目前的實力（給期望值用）

數字都來自 WSL 4.10、對內建電腦，場數很少，只能看大概位置。詳細在 `docs\reports\` 的三份報告。

更新於 2026-12-25。

- 整場對局，目前的版本，模型控兵對手寫控兵（Harder／VeryHard、三個種族、兩張地圖，72 場）：模型 31/36（86%），手寫 14/36（39%），差距在統計上成立。同樣開局的配對裡，模型贏而手寫沒贏的有 17 組，反過來 0 組。模型最弱的是對人族，8/12。
- 同一組量測用 12/04 的程式與上一版模型跑的結果是模型 26/33、手寫 16/34；新舊兩版之間分不出差別。
- 整場對局，macro 的兩輪改進（手寫控兵）：對 Hard／Harder／VeryHard 從 0/9 到 7/9；再加上快攻防守、偵測、醫療艇後，同樣 12 場從 6/12 到 10/12（每邊只有 12 場，分不出有沒有變好，也排除不了變差）。
- 控兵（小規模交戰，各 100 場）：現行模型對小狗 91%、小狗加毒爆 99%、狂戰士 95%（上一版約 49%）；對蟑螂 40%、刺蛇 47%、追獵者 57%；兵力相等的人族內戰 58%、略少 48%、明顯少 8%。
- 整場對局，對作弊級的內建電腦（模型控兵，兩張地圖、三個種族，54 場，12/25 量）：合計 29/54（54%）。`CheatVision` 14/18、`CheatMoney` 12/18、`CheatInsane` 3/18；對蟲族 15/18、神族 9/18、人族 5/18。每個難度只有 18 場，只能看趨勢。AI 本身沒有用作弊功能。
- 仍然會輸的：VeryHard 的人族快攻、打到礦採完的長局、`CheatInsane`。
- 還沒量過的：對其他人寫的 bot 或真人的實力；AI Arena 天梯用的地圖。
