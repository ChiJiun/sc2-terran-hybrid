# First run: installs everything into this folder. Later runs: straight to the game.
param(
    [ValidateSet('', 'Zerg', 'Protoss', 'Terran', 'Random')][string]$Race = '',
    [string]$MapUrl = 'https://blzdistsc2-a.akamaihd.net/MapPacks/Ladder2018Season4.zip',
    [switch]$SetupOnly
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # the progress bar makes 5.1 downloads crawl
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$Root = $PSScriptRoot
$Venv = Join-Path $Root '.venv'
$Py = Join-Path $Venv 'Scripts\python.exe'
$Map = Join-Path $Root 'maps\AutomatonLE.SC2Map'
$Temp = Join-Path $Root '.sc2-terran-ai-download'
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
Remove-Item Env:PYTHONHOME, Env:PYTHONPATH -ErrorAction SilentlyContinue

# Read-Host gives nothing at all when there is no keyboard behind it. That must
# never count as an answer, least of all to the license question.
function Ask($prompt) {
    $answer = Read-Host $prompt
    if ($null -eq $answer) { throw '讀不到鍵盤輸入。請直接點兩下 play.bat 執行。' }
    # Chinese input methods type full-width letters and digits.
    return ([string]$answer).Normalize([Text.NormalizationForm]::FormKC).Trim()
}

function Say($text) { Write-Host "`n$text" -ForegroundColor Cyan }

function Get-File($url, $path) {
    New-Item -ItemType Directory -Force $Temp | Out-Null
    foreach ($try in 1..3) {
        # Not Invoke-WebRequest: its -OutFile takes [ and ] in the path for wildcards.
        try { (New-Object Net.WebClient).DownloadFile($url, $path); return }
        catch { if ($try -eq 3) { throw "下載失敗：$url`n$($_.Exception.Message)" }; Start-Sleep 3 }
    }
}

# True when the command runs and exits 0. Its output is dropped: 5.1 would turn
# stderr text into a terminating error.
function Test-Run($exe, [string[]]$arguments) {
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try { $null | & $exe @arguments *> $null; return $LASTEXITCODE -eq 0 } catch { return $false }
    finally { $ErrorActionPreference = $old }
}

function Find-Python {
    $check = 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) and sys.maxsize > 2**32 else 1)'
    $found = @("$env:LOCALAPPDATA\Programs\Python\Python313\python.exe", "$env:ProgramFiles\Python313\python.exe")
    foreach ($hive in 'HKCU:', 'HKLM:') {
        $key = Get-Item "$hive\SOFTWARE\Python\PythonCore\3.13\InstallPath" -ErrorAction SilentlyContinue
        if ($key) { $found += [string]$key.GetValue('ExecutablePath') }
    }
    foreach ($exe in $found) {
        if ($exe -and (Test-Path -LiteralPath $exe) -and (Test-Run $exe @('-c', $check))) { return $exe }
    }
}

function Install-Python {
    Say '安裝 Python 3.13（約 27 MB，從 python.org 下載，只裝在你的帳號底下）...'
    $exe = Join-Path $Temp 'python-3.13.3-amd64.exe'
    Get-File 'https://www.python.org/ftp/python/3.13.3/python-3.13.3-amd64.exe' $exe
    $sig = Get-AuthenticodeSignature -LiteralPath $exe
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notlike '*Python Software Foundation*') {
        throw 'Python 安裝檔的簽章不正確，已停止。請重新執行一次。'
    }
    $p = Start-Process $exe -ArgumentList '/passive InstallAllUsers=0 Include_launcher=0 Include_test=0 PrependPath=0' -Wait -PassThru
    if ($p.ExitCode -notin 0, 3010) { throw "Python 安裝失敗（代碼 $($p.ExitCode)）。" }
}

function Install-Map {
    Say '下載地圖（約 8 MB，暴雪官方地圖包）'
    Write-Host '使用這個地圖包必須同意暴雪的 AI and Machine Learning License：'
    Write-Host 'https://github.com/Blizzard/s2client-proto#map-packs'
    if ((Ask '同意請輸入 Y 再按 Enter') -notin 'y', 'yes') { throw '沒有同意授權，無法下載地圖。' }
    $zip = Join-Path $Temp 'maps.zip'
    Get-File $MapUrl $zip
    New-Item -ItemType Directory -Force (Split-Path $Map) | Out-Null
    # Python rather than tar: older Windows tar cannot open password-protected zips.
    # zipfile checks the CRC, and the rename means a half-written map never counts.
    $code = 'import os,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); n=[i for i in z.namelist() if i.endswith(''/AutomatonLE.SC2Map'')][0]; d=z.read(n,pwd=b''iagreetotheeula''); open(sys.argv[2]+''.part'',''wb'').write(d); os.replace(sys.argv[2]+''.part'',sys.argv[2])'
    & $Py -c $code $zip $Map
    if ($LASTEXITCODE -ne 0) { throw '地圖解壓縮失敗，請重新執行一次。' }
}

try {
    if (-not (Test-Path -LiteralPath (Join-Path $Root 'run.py'))) {
        throw "這個資料夾少了 AI 的程式。請從這裡下載 sc2-terran-ai.zip，解壓縮後再執行：`nhttps://github.com/ChiJiun/sc2-terran-hybrid/releases/latest"
    }
    $imports = 'import sc2.main, numpy, scipy, aiohttp'
    if (-not ((Test-Path -LiteralPath $Py) -and (Test-Run $Py @('-c', $imports)))) {
        Say '第一次執行，開始安裝。需要網路，大約幾分鐘，請不要關掉視窗。'
        $base = Find-Python
        if (-not $base) { Install-Python; $base = Find-Python }
        if (-not $base) { throw '找不到 Python 3.13，安裝可能沒有完成。請重新開機後再執行一次。' }
        Say '安裝套件...'
        & $base -m venv --clear $Venv
        if ($LASTEXITCODE -ne 0) { throw '建立執行環境失敗。' }
        & $Py -m pip install --disable-pip-version-check --retries 10 -r (Join-Path $Root 'requirements-play.txt')
        if ($LASTEXITCODE -ne 0) { throw '套件安裝失敗，多半是網路問題。請重新執行一次。' }
        if (-not (Test-Run $Py @('-c', $imports))) { throw '套件裝好了但無法載入。' }
    }
    if (-not (Test-Run $Py @('-c', 'import onnxruntime'))) {
        throw "模型的執行套件無法載入。請安裝微軟的 Visual C++ 套件，再執行一次：`nhttps://aka.ms/vs/17/release/vc_redist.x64.exe`n裝過還是不行，就刪掉這裡的 .venv 資料夾再執行一次。"
    }
    if (-not (Test-Path -LiteralPath $Map)) { Install-Map }
    if (Test-Path -LiteralPath $Temp) { Remove-Item -LiteralPath $Temp -Recurse -Force }

    Push-Location -LiteralPath $Root
    if (-not (Test-Run $Py @('-c', 'import sys, run; run.ensure_sc2_path(); from sc2.paths import Paths; sys.exit(0 if Paths.EXECUTABLE else 1)'))) {
        throw '找不到星海爭霸 II。請確認已安裝、更新到最新版，並且開過一次。'
    }
    if ($SetupOnly) { Say '安裝完成。'; exit 0 }

    if (-not $Race) {
        Say '你要玩哪個種族？'
        Write-Host '  1 = 蟲族    2 = 神族    3 = 人族'
        do { $pick = Ask '輸入 1、2 或 3' } until ($pick -in '1', '2', '3')
        $Race = @{ '1' = 'Zerg'; '2' = 'Protoss'; '3' = 'Terran' }[$pick]
    }
    Say '開始載入，可能要一兩分鐘。'
    Write-Host '會開兩個星海：全螢幕的是你的，另一個是 AI 的視窗，不要動也不要關。'
    Write-Host '如果滑鼠貼到畫面邊緣時鏡頭不動，先在遊戲畫面上點一下。'
    Write-Host '這個視窗也要開著，關掉對局就會中斷。'
    $Replay = Join-Path $Root "replays\$(Get-Date -Format 'yyyy-MM-dd_HHmmss')_$Race-vs-AI.SC2Replay"
    & $Py run.py --human --map AutomatonLE --race $Race --micro rl --replay $Replay
    # The replay is written once the game is decided, so a failure after that is
    # only the two games closing at different moments.
    if (Test-Path -LiteralPath $Replay) {
        Write-Host "回放存在：$Replay"
        if ($LASTEXITCODE -ne 0) { Write-Host '結束時有錯誤訊息；如果遊戲是中途突然關掉，請把這個視窗截圖。' }
    }
    elseif ($LASTEXITCODE -ne 0) { throw "對局沒有正常結束（代碼 $LASTEXITCODE）。" }
    Say '對局結束。想再打一場就重新執行 play.bat。'
}
catch {
    Write-Host "`n出錯了：$($_.Exception.Message)" -ForegroundColor Red
    Write-Host '解決不了的話，把這個視窗的內容截圖，傳給給你這個檔案的人。'
    exit 1
}
