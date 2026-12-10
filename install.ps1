# Instala o King no Windows a partir dos binarios prontos do GitHub (so precisa do driver da NVIDIA, 580 ou mais novo).
#   irm https://raw.githubusercontent.com/agpinheiro/King/main/install.ps1 | iex
# Com opcoes:
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/agpinheiro/King/main/install.ps1))) -Dir D:\King -Models
#   -Dir PASTA   destino (padrao %LOCALAPPDATA%\King; ou KING_DIR)
#   -Version V   um release (padrao: o ultimo)
#   -Models      baixa tambem o modelo (32 GB) e o drafter DFlash2 (754 MB) com o `hf` (pip install -U huggingface_hub)
#   -From ZIP    instala de um pacote local (o .sha256 ao lado, se existir, e conferido)
# O .env da pasta nunca e sobrescrito; na primeira instalacao ele sai do .env.example com os caminhos do modelo.

function Install-King {
    param([string]$Dir = $(if ($env:KING_DIR) { $env:KING_DIR } else { Join-Path $env:LOCALAPPDATA 'King' }),
          [string]$Version = 'latest', [switch]$Models, [string]$From)
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'   # o Invoke-WebRequest fica 10x mais lento com a barra
    $repo = 'agpinheiro/King'

    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw 'nvidia-smi nao encontrado: instale o driver da NVIDIA (580 ou mais novo)' }
    $q = @((& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits | Select-Object -First 1).Split(',') | ForEach-Object { $_.Trim() })
    if ([int]$q[1].Split('.')[0] -lt 580) { throw "driver $($q[1]): o King precisa do 580 ou mais novo (CUDA 13)" }
    if ([int]$q[2] -lt 23000) { Write-Warning "$($q[0]) com $($q[2]) MiB: o King foi feito para 24 GB (RTX 3090)" }
    Write-Host "GPU: $($q[0]), driver $($q[1])"

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("king-" + [guid]::NewGuid())
    New-Item -ItemType Directory $tmp | Out-Null
    try {
        if ($From) {
            $zip = (Resolve-Path $From).Path
            $sum = if (Test-Path "$zip.sha256") { "$zip.sha256" } else { $null }
        } else {
            $tag = if ($Version -eq 'latest') { (Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest").tag_name } else { 'v' + $Version.TrimStart('v') }
            $name = "king-$($tag.TrimStart('v'))-windows-x64.zip"
            $zip, $sum = (Join-Path $tmp $name), (Join-Path $tmp "$name.sha256")
            Write-Host "baixando $name ($tag)"
            Invoke-WebRequest "https://github.com/$repo/releases/download/$tag/$name" -OutFile $zip -UseBasicParsing
            Invoke-WebRequest "https://github.com/$repo/releases/download/$tag/$name.sha256" -OutFile $sum -UseBasicParsing
        }
        if ($sum) {
            $want = ((Get-Content $sum -Raw).Trim() -split '\s+')[0]
            $got = (Get-FileHash $zip -Algorithm SHA256).Hash
            if ($got -ne $want.ToUpper()) { throw "SHA256 nao confere: $got, esperado $want" }
            Write-Host 'SHA256 ok'
        }
        Expand-Archive $zip (Join-Path $tmp 'x') -Force
        $src = Get-ChildItem (Join-Path $tmp 'x') -Directory | Select-Object -First 1
        New-Item -ItemType Directory -Force $Dir | Out-Null
        Copy-Item (Join-Path $src.FullName '*') $Dir -Recurse -Force
    } finally { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }
    Write-Host "King em $Dir"

    $md = Join-Path $Dir 'models'
    $gguf = Join-Path $md 'UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
    $dfl = Join-Path $md 'Qwen4-35B-A3B-Dflash2'
    if ($Models) {
        if (-not (Get-Command hf -ErrorAction SilentlyContinue)) { throw 'para -Models: pip install -U huggingface_hub (o comando hf)' }
        $free = (Get-PSDrive ((Resolve-Path $Dir).Drive.Name)).Free
        if ($free -lt 34GB) { throw ("o modelo precisa de ~33 GB livres; ha {0:N0} GB em {1}" -f ($free / 1GB), $Dir) }
        & hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-IQ4_XS/*' --local-dir $md
        if ($LASTEXITCODE) { throw 'hf download do modelo falhou' }
        & hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $dfl
        if ($LASTEXITCODE) { throw 'hf download do DFlash2 falhou' }
    }

    $envf = Join-Path $Dir '.env'
    if (-not (Test-Path $envf)) {
        $t = Get-Content (Join-Path $Dir '.env.example') -Raw
        $t = $t -replace '(?m)^KING_MODEL=.*$', ('KING_MODEL=' + ($gguf -replace '\\', '/'))
        if (Test-Path $dfl) {
            $t = $t -replace '(?m)^# KING_SPEC=1', 'KING_SPEC=1'
            $t = $t -replace '(?m)^# KING_DFLASH2=.*$', ('KING_DFLASH2=' + ($dfl -replace '\\', '/'))
        }
        [IO.File]::WriteAllText($envf, $t)
        Write-Host "config em $envf"
    }
    if (-not (Test-Path $gguf)) { Write-Host "falta o modelo: rode de novo com -Models, ou ajuste KING_MODEL em $envf" }
    Write-Host "para subir: $(Join-Path $Dir 'king.bat')  (UI em http://127.0.0.1:8090/)"
}

Install-King @args
