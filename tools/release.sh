#!/bin/sh
# Empacota os binarios de um release: tools/release.sh VERSAO
#   Windows (Git Bash): dist/king-VERSAO-windows-x64.zip     Linux (WSL ou nativo): dist/king-VERSAO-linux-x64.tar.gz
# e ao lado o .sha256 de cada um. Compila em target/dist (kernels para sm_86 e sm_120, ~10 min na primeira vez), sem
# mexer no target/ de desenvolvimento. No Windows o runtime do C vai estatico: o pacote so precisa do driver da NVIDIA.
set -e
V=${1:?uso: tools/release.sh VERSAO (p. ex. 0.1.0)}
cd "$(dirname "$0")/.."
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) os=windows; exe=.exe; export RUSTFLAGS="-C target-feature=+crt-static" ;;
    Linux) os=linux; exe= ;;
    *) echo "sistema nao suportado: $(uname -s)"; exit 1 ;;
esac
export CARGO_TARGET_DIR=target/dist QR_CUDA_ARCHS=86,120
cargo build --release -p king-server
cargo build --release -p king-model --example king
cargo build --release -p king-quant --bin king-convert
name=king-$V-$os-x64
out=dist/$name
rm -rf "$out" && mkdir -p "$out"
cp target/dist/release/king-server$exe target/dist/release/examples/king$exe target/dist/release/king-convert$exe "$out/"
cp .env.example LICENSE THIRD_PARTY.md README*.md "$out/"
mkdir -p "$out/docs" && cp docs/convert.md "$out/docs/"
if [ $os = windows ]; then
    # lancador: sobe o king-server com o .env desta pasta; argumentos extras vencem o .env
    printf '%s\r\n' '@echo off' 'rem Sobe o king-server com o .env desta pasta. Argumentos extras vencem o .env: king.bat --ctx 65536' \
        'cd /d "%~dp0"' 'if not exist ".env" copy ".env.example" ".env" >nul' 'king-server.exe %*' > "$out/king.bat"
    (cd dist && rm -f "$name.zip" && powershell -NoProfile -Command "Compress-Archive -Path '$name' -DestinationPath '$name.zip'")
    pkg=$name.zip
else
    printf '%s\n' '#!/bin/sh' '# Sobe o king-server com o .env desta pasta. Argumentos extras vencem o .env: ./king.sh --ctx 65536' \
        'cd "$(dirname "$0")"' '[ -f .env ] || cp .env.example .env' 'exec ./king-server "$@"' > "$out/king.sh"
    chmod +x "$out/king.sh" "$out/king-server" "$out/king" "$out/king-convert"
    tar -C dist -czf "dist/$name.tar.gz" "$name"
    pkg=$name.tar.gz
fi
(cd dist && sha256sum "$pkg" > "$pkg.sha256" && cat "$pkg.sha256")
ls -la "dist/$pkg"
