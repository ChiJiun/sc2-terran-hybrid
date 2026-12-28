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

- 會開**兩個**星海：全螢幕的是你的（`--race` 在這裡是**你的**種族），另一個是 AI 的視窗，不要動它。
- 滑鼠貼到畫面邊緣，鏡頭就會移動（視窗已確認蓋滿螢幕，還沒有用滑鼠實際確認捲動）。如果不動，先在遊戲畫面上點一下；切到別的視窗後，用 `Alt`＋`Tab` 切回來。
- 一定是正常速度。
- 你的熱鍵、滑鼠、介面和音效設定會自動帶入（`run.py` 的 `carry_player_settings`，讀「文件」裡 `StarCraft II/Accounts` 最新的 `Variables.txt`，用命令列參數交給遊戲；程式不寫設定檔，但遊戲自己可能會存檔）。自訂熱鍵檔會複製到 `StarCraft II/Hotkeys`，同名而較舊的檔案會被換掉。畫質、滑鼠速度等存在電腦層的設定，遊戲本來就會讀。
- 遊戲會用你安裝的語言開啟。星海剛更新完的第一次啟動比較慢（實測約 1 分半才進入對局）。
- 想比較兩種控兵方式，把 `--micro rl` 換成 `--micro scripted`。
- 要存 replay 一樣加 `--replay replays\檔名.SC2Replay`。
- 打完（或按 F10 投降）後兩個視窗會自己關掉。
- AI 大勢已去時會打 `gg` 投降，3 秒後離開。條件是第 6 分鐘以後，同時符合兩項並持續 60 秒：它幾乎什麼都不剩、或部隊遠少於你（只算它看到過的）；而且一個小型神經網路估計它的勝率低於 5%。這個網路是從 834 場 AI 對電腦的對局學的，還沒用真人對局驗證。

**實測過（2026-12-04，前一版程式與模型、`--micro rl`）：** 兩個視窗都進入對局，模型載入成功，AI 運作兩分半沒有出錯。
**實測過（2026-12-26，全螢幕版）：** 真人的視窗蓋滿 1920×1080、在 AI 的視窗前面，兩邊都進入對局，模型載入成功。先前是視窗模式，上下邊緣超出螢幕，鏡頭無法上下捲動。
**實測過（2026-12-26，星海 5.0.17）：** 用 v1.2.0 加上中文語言參數開得了局：12 工兵、人口上限 15、礦 1800／900、瓦斯 2250，跟官方改版說明一致。沒帶語言參數時，只裝中文版的電腦會停在下載英文資料，進不了遊戲。
**實測過（2026-12-26，WSL 的 4.10，沒有畫面、沒人操作）：** 真人模式打到分出勝負後有存 replay，檔案裡的單位紀錄讀得出來。
**沒測過：** 真的有人操作打到結束，在零售版的真人模式存 replay，以及自訂的熱鍵檔（內建的「格子」熱鍵在 Windows 零售版試過：帶入後按 Q 會造工兵，不帶則是 S）。我沒辦法代替你打，這一段要請你實際打一場確認。

## 3. 讓朋友跟 AI 打

| 做法 | 可行性 |
|---|---|
| 朋友來用這台電腦 | 跟第 2 節完全一樣 |
| 朋友在自己的電腦上跑（AI 也在他那邊） | 可行，見 3.2 |
| AI 在你的電腦跑，朋友從自己的電腦連進來 | 可行，見 3.1；**還沒有用真正的兩台電腦測過** |
| 在 Battle.net 的自訂遊戲大廳開房間 | 做不到：bot 只能加入由程式啟動的對局 |

後兩種做法，朋友都要先準備這三樣：

1. 安裝星海爭霸 II（免費版即可），更新到最新，至少啟動過一次。
2. 安裝 Python 3.12 或 3.13。
3. 下載地圖包 [Ladder2018Season4.zip](https://blzdistsc2-a.akamaihd.net/MapPacks/Ladder2018Season4.zip)（約 8 MB）。這是暴雪在 [s2client-proto](https://github.com/Blizzard/s2client-proto#map-packs) 提供的檔案，解壓密碼寫在該頁，輸入密碼代表同意暴雪的授權條款。

### 3.1 AI 在你的電腦，朋友從自己的電腦連進來

**你這台（主機）：**

```powershell
.\.venv-win\Scripts\python.exe run.py --host-game --map AutomatonLE --micro rl
```

- 會開一個星海視窗（AI 的），建立對局後印出朋友要執行的指令，然後等朋友加入。
- 指令裡的位址是預設網路卡的位址。用 VPN 或有多張網路卡時可能不對，用 `--host-ip 位址` 換成朋友連得到的那一個。
- Windows 防火牆第一次會跳出詢問，要按允許。只有你這台需要開放一個連接埠：TCP 14380。被占用時兩邊都加 `--net-port 數字`，數字要相同。
- 等待期間，同一個網路上的其他人也連得到這個連接埠，並加入這場對局。不要在公用 Wi-Fi 上開。
- 要存 replay 一樣加 `--replay replays\檔名.SC2Replay`。

**朋友那台：**

1. 建一個資料夾，放進你給他的 `run.py`。不需要模型，也不需要 `bot\`。
2. 把地圖包解壓到 `run.py` 旁邊的 `maps\` 資料夾。
3. 安裝函式庫（只要做一次）：

   ```powershell
   py -m pip install burnysc2==7.3.0
   ```

4. 等你那邊印出 `Waiting for your friend` 之後，執行印出來的那行指令（開頭的 `python` 在 Windows 上可以換成 `py`，`--race` 換成他要玩的種族）：

   ```powershell
   py run.py --join 192.168.1.23 --map AutomatonLE --race Zerg
   ```

**網路條件：** 朋友要連得到你電腦的 TCP 14380：同一個區域網路，或兩邊都裝 VPN 類的虛擬區網工具。隔著一般家用路由器、沒有做通訊埠轉發就連不到。

**連不上時，朋友那邊會印出原因並結束。** 你這邊會繼續等，修好後直接再加入即可：

| 訊息開頭 | 意思 |
|---|---|
| `Cannot reach ...` | 位址不對、你還沒開始等待，或防火牆擋住 |
| `The two computers run different versions of StarCraft II` | 兩邊星海版本不同，都更新到最新 |
| `The two computers use different map files` | 地圖檔內容不同，把你的地圖檔直接給他 |
| `The two copies of run.py are from different versions` | 把你的 `run.py` 重新給他 |

**運作方式：** 星海不能直接連到另一台電腦的對局，所以兩邊的星海都只連自己的電腦，由兩邊的 `run.py` 在中間轉送資料。

**實測過（2026-12-25，Linux 4.10，用兩個互相隔離的虛擬網路模擬兩台電腦，朋友那邊只有 `run.py` 和地圖）：**

- 完整打完兩場：朋友執行指令後 30–55 秒進入對局，AI 在 8 分 45 秒與 8 分 55 秒獲勝，存下 replay，兩邊都正常結束。朋友那邊沒有人操作，只驗證連線。
- 地圖內容不同、位址錯誤：朋友那邊印出上表的訊息，你這邊繼續等，之後正確的朋友可以加入。
- 朋友在對局中按 Ctrl+C：你這邊約 12 秒後判勝並存檔。

**沒測過：** 真正的兩台電腦；零售版 5.0.16 的網路對局；Windows 防火牆的詢問；網路延遲高時的手感。

### 3.2 朋友整套自己跑

**最簡單的做法：** 把 `dist\sc2-terran-ai.zip` 傳給他（用 `python scripts/one_click/build.py` 產生），解壓縮後點兩下 `play.bat`。Python、套件和地圖都會自動準備，說明在 [scripts/one_click/README.md](../scripts/one_click/README.md)。

**實測過（2026-12-25 至 26，在這台電腦、含中文與空格的全新資料夾）：** 安裝約 4 分鐘完成，選種族後兩邊都進入對局（選種族到進場這段是改成全螢幕之前測的）。地圖包用相同加密格式、內容相同的本機檔案代替下載。
**自動測試（GitHub Actions，`one-click-install`）：** PR 改到 AI 或安裝程式時會在乾淨的 Windows、macOS（Apple 與 Intel）、Linux 機器上從 zip 安裝一次，Windows 那台包含自動安裝 Python。那裡沒有星海，所以遊戲資料夾和地圖包是假的，不會開對局。
**沒測過：** 從暴雪網站實際下載地圖包、第二台真人用的電腦、macOS 與 Wine 上的對局。

想自己一步一步來的話：

1. 把整個專案資料夾複製過去，**不要**複製 `.venv-win`（它綁定這台電腦的路徑）和 `maps\`（請朋友自己下載地圖包）。
2. 把地圖包解壓到專案的 `maps\`。
3. 在專案資料夾建立環境（只要做一次）：

   ```powershell
   py -m venv .venv-win
   ```

   ```powershell
   .\.venv-win\Scripts\pip install burnysc2==7.3.0 onnxruntime numpy
   ```

4. 執行第 2 節的指令。

**實測過（2026-12-25，在這台電腦的全新資料夾與全新環境，Python 3.13）：** 照上面的步驟安裝成功，模型能載入。
**沒測過：** 在第二台電腦上安裝；用這個新環境實際打一場。

## 4. 看 replay

- 零售版打出來的 replay 在專案的 `replays\`。先從 Battle.net 啟動並登入星海，再雙擊 `.SC2Replay` 檔。
- 自己下場打的對局（`--human`、朋友的一鍵程式）會另外複製一份到星海帳號的回放清單，登入遊戲後在「回放」裡找。清單裡看不看得到還沒有實際確認過。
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

更新於 2026-12-28。

- **目前的版本（v1.3.2）**：對三級作弊的內建電腦 42/54（`CheatVision` 18/18、`CheatMoney` 16/18、`CheatInsane` 8/18）；v1.3.1 在同樣的對局是 41/54，v1.3.0 是 39/54，分不出差別。
- v1.3.0：對內建電腦 VeryHard 發展型，12 張地圖（含 5 張天梯地圖）各打三族一場，36/36；對八種偷襲的陪練 bot 24/24（用 `standard` 開局；其中三種人族偷襲用預設的機械化開局另外打，9/9）；對有額外資源的 `CheatMoney` 25/30，同一版程式配上一版控兵模型是 16/30。細節在 `macro.md` 第 18 節與 `micro-train.md` 第九節。
- 以下是更早的版本。
- v1.2.0（加入防偷襲與偵查，12/26 量）：對內建電腦 Harder／VeryHard 發展型 34/36、快攻型 16/18，跟改動前分不出差別；對五種偷襲的陪練 bot 15/15，改動前 7/15。
- 以下是防偷襲改動之前量的。
- 整場對局，模型控兵對手寫控兵（Harder／VeryHard、三個種族、兩張地圖，72 場）：模型 31/36（86%），手寫 14/36（39%），差距在統計上成立。同樣開局的配對裡，模型贏而手寫沒贏的有 17 組，反過來 0 組。模型最弱的是對人族，8/12。
- 同一組量測用 12/04 的程式與上一版模型跑的結果是模型 26/33、手寫 16/34；新舊兩版之間分不出差別。
- 整場對局，macro 的兩輪改進（手寫控兵）：對 Hard／Harder／VeryHard 從 0/9 到 7/9；再加上快攻防守、偵測、醫療艇後，同樣 12 場從 6/12 到 10/12（每邊只有 12 場，分不出有沒有變好，也排除不了變差）。
- 控兵（小規模交戰，各 100 場）：v1.2.0 以前的模型對小狗 91%、小狗加毒爆 99%、狂戰士 95%（上一版約 49%）；對蟑螂 40%、刺蛇 47%、追獵者 57%；兵力相等的人族內戰 58%、略少 48%、明顯少 8%。
- 整場對局，對作弊級的內建電腦（模型控兵，兩張地圖、三個種族，54 場，12/25 量）：合計 29/54（54%）。`CheatVision` 14/18、`CheatMoney` 12/18、`CheatInsane` 3/18；對蟲族 15/18、神族 9/18、人族 5/18。每個難度只有 18 場，只能看趨勢。AI 本身沒有用作弊功能。
- 仍然會輸的：VeryHard 的人族快攻、打到礦採完的長局、`CheatInsane`。
- 還沒量過的：對其他人寫的 bot 或真人的實力；`CheatVision` 與 `CheatInsane` 用新模型的成績；四人地圖。
