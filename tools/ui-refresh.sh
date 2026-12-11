#!/usr/bin/env bash
# Troca a web UI embutida no king-server (crates/king-server/ui/) por um build novo da UI do llama.cpp:
#   tools/ui-refresh.sh <llama.cpp>/build/ui/apps/chat/dist
# Ficam de fora as telas de splash e o icone da Apple, os icones e o manifest do PWA e os dois service workers da UI
# (o king-server serve o proprio, que nao guarda nada); o index.html perde os links para eles. Tudo vai em gzip -9 -n
# (sem nome nem data: o mesmo build da os mesmos bytes). O build.rs do king-server gera a tabela a partir de ui/.
# A UI se chama King Engine e tem o modo conversa por voz (tools/ui-king.patch: o titulo da busca, antes fixo em
# "Search · llama.cpp", e o KingVoiceMode, que aparece quando /props.king_voice diz que ha transcricao e fala).
# O patch vale para o llama.cpp c3e91d61a (b12994); o build sai de ui/apps/chat com
#   git apply <King>/tools/ui-king.patch   (na raiz do llama.cpp)
#   npm install && VITE_PUBLIC_APP_NAME="King Engine" LLAMA_BUILD_NUMBER=b<build> npm run build
# O script recusa um build que ainda se chame Llama Chat.
set -euo pipefail
dist=${1:?uso: tools/ui-refresh.sh <llama.cpp>/build/ui/apps/chat/dist}
out="$(cd "$(dirname "$0")/.." && pwd)/crates/king-server/ui"
[ -f "$dist/index.html" ] || { echo "$dist/index.html nao existe" >&2; exit 1; }
grep -rqF 'King Engine' "$dist/_app" && ! grep -rqF 'Search · llama.cpp' "$dist/_app" \
    || { echo "$dist nao e o build King Engine (veja o comeco deste script)" >&2; exit 1; }
rm -rf "$out"
mkdir -p "$out"
cd "$dist"
find . -type f ! -name 'apple-*' ! -name 'pwa-*' ! -name 'maskable-*' ! -name manifest.webmanifest \
    ! -name sw.js ! -name service-worker.js | sed 's|^\./||' | sort | while read -r f; do
    mkdir -p "$out/$(dirname "$f")"
    if [ "$f" = index.html ]; then
        grep -v -e 'rel="apple-touch-startup-image"' -e 'rel="apple-touch-icon"' -e 'rel="manifest"' "$f" | gzip -9 -n > "$out/$f.gz"
    else
        gzip -9 -n -c "$f" > "$out/$f.gz"
    fi
done
echo "$(find "$out" -type f | wc -l) arquivos, $(du -sb "$out" | cut -f1) bytes em gzip; versao $(cat build.json)"
