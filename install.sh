#!/bin/sh
# Instala o King no Linux a partir dos binarios prontos do GitHub (so precisa do driver da NVIDIA, 580 ou mais novo, e
# glibc 2.35 ou mais nova: Ubuntu 22.04+; no WSL2 vale o driver do Windows).
#   curl -fsSL https://raw.githubusercontent.com/agpinheiro/King/main/install.sh | sh
# Com opcoes:
#   curl -fsSL https://raw.githubusercontent.com/agpinheiro/King/main/install.sh | sh -s -- --dir ~/king --models
#   --dir PASTA    destino (padrao ~/king; ou KING_DIR)
#   --version V    um release (padrao: o ultimo)
#   --models       baixa tambem o modelo (32 GB) e o drafter DFlash2 (754 MB) com o `hf` (pip install -U huggingface_hub)
#   --from TGZ     instala de um pacote local (o .sha256 ao lado, se existir, e conferido)
# O .env da pasta nunca e sobrescrito; na primeira instalacao ele sai do .env.example com os caminhos do modelo.
set -e
REPO=agpinheiro/King
DIR=${KING_DIR:-$HOME/king} VER=latest MODELS=0 FROM=
while [ $# -gt 0 ]; do
    case $1 in
        --dir) DIR=$2; shift ;;
        --version) VER=$2; shift ;;
        --models) MODELS=1 ;;
        --from) FROM=$2; shift ;;
        *) echo "opcao desconhecida: $1"; exit 1 ;;
    esac
    shift
done
die() { echo "$*" >&2; exit 1; }

command -v nvidia-smi >/dev/null || die "nvidia-smi nao encontrado: instale o driver da NVIDIA (580 ou mais novo)"
q=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits | head -n 1)
gpu=$(echo "$q" | cut -d, -f1) drv=$(echo "$q" | cut -d, -f2 | tr -d ' ') mem=$(echo "$q" | cut -d, -f3 | tr -d ' ')
[ "${drv%%.*}" -ge 580 ] || die "driver $drv: o King precisa do 580 ou mais novo (CUDA 13)"
[ "$mem" -ge 23000 ] || echo "aviso: $gpu com $mem MiB; o King foi feito para 24 GB (RTX 3090)"
echo "GPU: $gpu, driver $drv"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [ -n "$FROM" ]; then
    pkg=$FROM
    [ -f "$FROM.sha256" ] && sum=$FROM.sha256 || sum=
else
    if [ "$VER" = latest ]; then
        tag=$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)
        [ -n "$tag" ] || die "nao achei o ultimo release de $REPO"
    else
        tag=v${VER#v}
    fi
    name=king-${tag#v}-linux-x64.tar.gz
    pkg=$tmp/$name sum=$tmp/$name.sha256
    echo "baixando $name ($tag)"
    curl -fL -o "$pkg" "https://github.com/$REPO/releases/download/$tag/$name"
    curl -fsSL -o "$sum" "https://github.com/$REPO/releases/download/$tag/$name.sha256"
fi
if [ -n "$sum" ]; then
    want=$(cut -d' ' -f1 "$sum") got=$(sha256sum "$pkg" | cut -d' ' -f1)
    [ "$want" = "$got" ] || die "SHA256 nao confere: $got, esperado $want"
    echo "SHA256 ok"
fi
tar -C "$tmp" -xzf "$pkg"
mkdir -p "$DIR"
cp -R "$tmp"/king-*-linux-x64/. "$DIR"/
echo "King em $DIR"

md=$DIR/models
gguf=$md/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
dfl=$md/Qwen4-35B-A3B-Dflash2
if [ $MODELS = 1 ]; then
    command -v hf >/dev/null || die "para --models: pip install -U huggingface_hub (o comando hf)"
    free=$(df -Pk "$DIR" | awk 'NR == 2 { print int($4 / 1048576) }')
    [ "$free" -ge 34 ] || die "o modelo precisa de ~33 GB livres; ha $free GB em $DIR"
    hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-IQ4_XS/*' --local-dir "$md"
    hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$dfl"
fi

if [ ! -f "$DIR/.env" ]; then
    if [ -d "$dfl" ]; then spec="s|^# KING_SPEC=1|KING_SPEC=1|; s|^# KING_DFLASH2=.*|KING_DFLASH2=$dfl|"; else spec=; fi
    sed "s|^KING_MODEL=.*|KING_MODEL=$gguf|; $spec" "$DIR/.env.example" > "$DIR/.env"
    echo "config em $DIR/.env"
fi
[ -f "$gguf" ] || echo "falta o modelo: rode de novo com --models, ou ajuste KING_MODEL em $DIR/.env"
echo "para subir: $DIR/king.sh  (UI em http://127.0.0.1:8090/)"
