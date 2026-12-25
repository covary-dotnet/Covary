#!/bin/sh
# Writes site.css into the folder of the finished site: build-css.sh <output folder> [--watch]
# Tailwind is one program and needs no Node. The first run downloads it, and later runs need no network.
set -eu

version=v4.3.5
case "$(uname -s) $(uname -m)" in
    'Darwin arm64')
        program=tailwindcss-macos-arm64
        checksum=f3f4f5d1727e2b693b8f1c9a1492b5dd87008c86ea286bee1589cb458e6235fc ;;
    'Linux x86_64')
        program=tailwindcss-linux-x64
        checksum=e47695cee3f0d90623a91f3939b08bdee610eb5ad99340adff9d4145b284d6cc ;;
    *)
        echo "Add the name and checksum of Tailwind $version for this kind of computer" >&2
        exit 1 ;;
esac

output=${1:?usage: build-css.sh <output folder> [--watch]}
shift
project=$(dirname "$0")
tailwind=$project/obj/$program-$version

if [ ! -x "$tailwind" ]; then
    mkdir -p "$project/obj"
    curl -fsSL -o "$tailwind.part" "https://github.com/tailwindlabs/tailwindcss/releases/download/$version/$program"
    echo "$checksum  $tailwind.part" | shasum -a 256 -c -
    chmod +x "$tailwind.part"
    mv "$tailwind.part" "$tailwind"
fi

exec "$tailwind" --input "$project/styles/site.css" --output "$output/site.css" --minify "$@"
