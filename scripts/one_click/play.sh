#!/usr/bin/env bash
# macOS and Linux version of play.bat. Run it with:  bash play.sh
# First run: installs everything into this folder. Later runs: straight to the game.
# Has to work with the bash 3.2 that macOS ships.
#
# Overrides: SC2PATH (game folder), WINE (wine binary, Linux), MAP_URL.
set -u -o pipefail

UV_VERSION=0.13.17
MAP_URL=${MAP_URL:-https://blzdistsc2-a.akamaihd.net/MapPacks/Ladder2018Season4.zip}
setup_only=0
[ "${1:-}" = --setup-only ] && setup_only=1

say() { printf '\n%s\n' "$1"; }
fail() {
    printf '\n出錯了：%s\n解決不了的話，把這個視窗的內容截圖，傳給給你這個檔案的人。\n' "$1" >&2
    exit 1
}

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
root=$PWD
py=$root/.venv/bin/python
[ -f run.py ] || fail '這個資料夾少了 AI 的程式。請從這裡下載 sc2-terran-ai.zip，解壓縮後再執行：https://github.com/ChiJiun/sc2-terran-hybrid/releases/latest'
temp=$root/.sc2-terran-ai-download
# Keep Python and every cache inside this folder: deleting it uninstalls everything.
export UV_PYTHON_INSTALL_DIR=$root/.python UV_CACHE_DIR=$temp/uv-cache UV_NO_CONFIG=1
export PYTHONUTF8=1 PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV

download() { # url file
    mkdir -p "$temp"
    curl -fL --retry 3 --connect-timeout 20 --progress-bar -o "$2" "$1" || fail "下載失敗：$1"
}

system=$(uname -s)
case $system in
Darwin)
    # A terminal running under Rosetta reports x86_64 on an Apple chip.
    if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
        target=aarch64-apple-darwin sum=12d7e5283a4107716389940d8b7b9eff3e5e8152edf3cf51b26d3a7b6736b4ab
    else
        target=x86_64-apple-darwin sum=eb37547e938896bcaa35fb0d7e52b41cb5f62cf4e41f5ea5cc676216e8ef25ff
    fi
    # What onnxruntime is built for.
    case $target in aarch64*) needs=14 ;; *) needs=13 ;; esac
    macos=$(sw_vers -productVersion)
    [ "${macos%%.*}" -ge $needs ] || fail "需要 macOS $needs 以上，這台是 ${macos}。" ;;
Linux)
    [ "$(uname -m)" = x86_64 ] || fail '星海爭霸 II 只能在 x86_64 的電腦上執行。'
    target=x86_64-unknown-linux-gnu sum=aed32e5d7f83da8d91dc5cd266791282eb2c4d0393ae825d26786d1cf72ac55c ;;
*) fail "不支援這個系統：${system}。Windows 請改點 play.bat。" ;;
esac

install_python() {
    say '第一次執行，開始安裝。需要網路，大約幾分鐘，請不要關掉視窗。'
    download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$target.tar.gz" "$temp/uv.tar.gz"
    if command -v sha256sum >/dev/null; then actual=$(sha256sum "$temp/uv.tar.gz"); else actual=$(shasum -a 256 "$temp/uv.tar.gz"); fi
    [ "${actual%% *}" = "$sum" ] || fail '安裝工具的檢查碼不正確，已停止。請重新執行一次。'
    tar -xzf "$temp/uv.tar.gz" -C "$temp" || fail '安裝工具解壓縮失敗。'
    uv=$temp/uv-$target/uv
    say '安裝 Python 3.13 與套件...'
    rm -rf "$root/.venv"
    "$uv" venv --managed-python --python 3.13 "$root/.venv" || fail '安裝 Python 失敗，多半是網路問題。請重新執行一次。'
    "$uv" pip install --python "$py" -r "$root/requirements-play.txt" || fail '套件安裝失敗，多半是網路問題。請重新執行一次。'
}

imports='import sc2.main, numpy, scipy, aiohttp, onnxruntime'
if ! "$py" -c "$imports" >/dev/null 2>&1 </dev/null; then
    install_python
    "$py" -c "$imports" </dev/null || fail '套件裝好了但無法載入。刪掉這裡的 .venv 資料夾再執行一次。'
fi

find_game() { # Linux only: the Windows game inside a Wine or Lutris prefix
    local base dir
    for base in "$HOME"/Games/* "$HOME/.wine" "$HOME"/.local/share/lutris/prefixes/* "$HOME"/.local/share/wineprefixes/*; do
        for dir in "$base/drive_c/Program Files (x86)/StarCraft II" "$base/drive_c/Program Files/StarCraft II"; do
            [ -d "$dir/Versions" ] && { printf '%s\n' "$dir"; return; }
        done
    done
}

find_wine() {
    local wine newest=
    for wine in "$HOME"/.local/share/lutris/runners/wine/*/bin/wine; do
        # The one installed last: version names of different builds do not compare.
        if [ -x "$wine" ] && { [ -z "$newest" ] || [ "$wine" -nt "$newest" ]; }; then newest=$wine; fi
    done
    # A Lutris game was installed with a Lutris runner; ~/.wine with the system's.
    case $SC2PATH in "$HOME/.wine/"*) command -v wine || printf '%s\n' "$newest" ;; *) [ -n "$newest" ] && printf '%s\n' "$newest" || command -v wine ;; esac
}

maps=$root/maps
if [ "$system" = Linux ] && [ "${SC2PF:-WineLinux}" = WineLinux ]; then
    [ -n "${SC2PATH:-}" ] || SC2PATH=$(find_game)
    [ -n "$SC2PATH" ] || fail '找不到星海爭霸 II。暴雪沒有 Linux 版，要先用 Lutris 或 Wine 安裝 Battle.net 與星海，並且開過一次。裝在別的地方的話：SC2PATH="/路徑/StarCraft II" bash play.sh'
    [ -n "${WINE:-}" ] || WINE=$(find_wine)
    [ -n "$WINE" ] || fail '找不到 Wine。請指定：WINE=/路徑/bin/wine bash play.sh'
    case $WINE in
    */*) ;;
    *) WINE=$(command -v "$WINE") || fail '找不到 WINE 指定的程式，請寫完整路徑。' ;;
    esac
    # The prefix is where the game is, whatever the environment says.
    case $SC2PATH in
    */drive_c/*) WINEPREFIX=${SC2PATH%%/drive_c/*} ;;
    *) [ -n "${WINEPREFIX:-}" ] || fail 'SC2PATH 不在 Wine 的 drive_c 裡，請一併指定 WINEPREFIX=/路徑。' ;;
    esac
    # python-sc2 closes the games with the wineserver it finds on PATH.
    export SC2PF=WineLinux SC2PATH WINE WINEPREFIX PATH="$(dirname "$WINE"):$PATH"
    echo "使用的 Wine：${WINE}（要換的話：WINE=/路徑/bin/wine bash play.sh）"
    # The Windows game cannot be relied on to open a Linux path, so the map goes
    # into its own Maps folder, where it is found by name.
    maps=$SC2PATH/Maps
    [ -d "$SC2PATH/maps" ] && maps=$SC2PATH/maps
fi
"$py" -c 'import sys, run; run.ensure_sc2_path(); from sc2.paths import Paths; sys.exit(not Paths.EXECUTABLE.exists())' >/dev/null 2>&1 </dev/null ||
    fail '找不到星海爭霸 II。請確認已安裝、更新到最新版，並且開過一次。'

# The names the game itself uses. All from the one map pack.
map_files=(AutomatonLE BlueshiftLE CeruleanFallLE KairosJunctionLE ParaSiteLE PortAleksanderLE StasisLE)
map_names=(自動化 藍移 天藍降臨 凱羅斯交會點 空降地點 亞歷克桑德港 靜滯)
# The second one is for folders set up when there was only one map.
if [ ! -f "$maps/AutomatonLE.SC2Map" ] || [ ! -f "$maps/KairosJunctionLE.SC2Map" ]; then
    say '下載地圖（7 張，約 8 MB，暴雪官方地圖包）'
    echo '使用這個地圖包必須同意暴雪的 AI and Machine Learning License：'
    echo 'https://github.com/Blizzard/s2client-proto#map-packs'
    printf '同意請輸入 Y 再按 Enter：'
    answer=
    read -r answer
    case $answer in y | Y | ｙ | Ｙ | yes | YES | Yes) ;; *) fail '沒有同意授權，無法下載地圖。' ;; esac
    download "$MAP_URL" "$temp/maps.zip"
    mkdir -p "$maps"
    "$py" - "$temp/maps.zip" "$maps" "${map_files[@]}" <<'PY' || fail '地圖解壓縮失敗，請重新執行一次。'
import os, sys, zipfile
pack = zipfile.ZipFile(sys.argv[1])
for item in pack.namelist():
    name = item.rsplit("/", 1)[-1]
    if name.endswith(".SC2Map") and name[:-7] in sys.argv[3:]:
        target = os.path.join(sys.argv[2], name)
        with open(target + ".part", "wb") as part:
            part.write(pack.read(item, pwd=b"iagreetotheeula"))  # checks the CRC
        os.replace(target + ".part", target)  # a half-written map never counts
PY
    [ -f "$maps/AutomatonLE.SC2Map" ] || fail '地圖包裡沒有需要的地圖，請重新執行一次。'
fi
rm -rf "$temp"
if [ $setup_only = 1 ]; then say '安裝完成。'; exit 0; fi

say '你要玩哪個種族？'
echo '  1 = 蟲族    2 = 神族    3 = 人族'
race=
while [ -z "$race" ]; do
    printf '輸入 1、2 或 3：'
    read -r pick || fail '讀不到鍵盤輸入。'
    case $pick in 1 | １) race=Zerg ;; 2 | ２) race=Protoss ;; 3 | ３) race=Terran ;; esac
done

say '你要玩哪張地圖？'
have=()
for i in "${!map_files[@]}"; do
    [ -f "$maps/${map_files[$i]}.SC2Map" ] || continue
    have+=("$i")
    echo "  ${#have[@]} = ${map_names[$i]}（${map_files[$i]%LE}）"
done
echo '  0 = 隨機'
map=
while [ -z "$map" ]; do
    printf '輸入 0 到 %s，直接按 Enter 是 1：' "${#have[@]}"
    read -r pick || fail '讀不到鍵盤輸入。'
    case $pick in
    '') pick=1 ;;
    0 | ０) pick=$((RANDOM % ${#have[@]} + 1)) ;;
    １) pick=1 ;; ２) pick=2 ;; ３) pick=3 ;; ４) pick=4 ;; ５) pick=5 ;; ６) pick=6 ;; ７) pick=7 ;;
    [1-9]) ;;
    *) continue ;;
    esac
    [ "$pick" -le ${#have[@]} ] && index=${have[$((pick - 1))]} && map=${map_files[$index]}
done
say "地圖：${map_names[$index]}"

say '開始載入，可能要一兩分鐘。'
echo '會開兩個星海：全螢幕的是你的，另一個是 AI 的視窗，不要動也不要關。'
echo '如果滑鼠貼到畫面邊緣時鏡頭不動，先在遊戲畫面上點一下。'
echo '這個視窗也要開著，關掉對局就會中斷。'
replay=$root/replays/$(date +%Y-%m-%d_%H%M%S)_$race-vs-AI_$map.SC2Replay
"$py" run.py --human --map "$map" --race "$race" --micro rl --replay "$replay"; status=$?
# The replay is written once the game is decided, so a failure after that is
# only the two games closing at different moments.
if [ -f "$replay" ]; then
    echo "回放存在：$replay"
    if [ $status -ne 0 ]; then echo '結束時有錯誤訊息；如果遊戲是中途突然關掉，請把這個視窗截圖。'; fi
elif [ $status -ne 0 ]; then fail '對局沒有正常結束。'
fi
say '對局結束。想再打一場就重新執行 bash play.sh。'
