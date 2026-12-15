#!/bin/bash
set -e
D=/tmp/fleet-artifacts/k1
chmod -R a+rX $D
tar -C $D -cf - k1-hang-deep-dive.html k1-hang-deep-dive-media | ssh pablos-4800gt 'tar -C /volume1/personal/html-artifacts/k1 -xf - && chmod -R u+rwX,go+rX /volume1/personal/html-artifacts/k1'
L=$(sha256sum $D/k1-hang-deep-dive.html | cut -c1-16); R=$(curl -fsS "https://artifacts.ilish-ruler.ts.net/k1/k1-hang-deep-dive.html?nc=$RANDOM" | sha256sum | cut -c1-16)
echo "local $L remote $R"; [ "$L" = "$R" ]
for f in k1-hang-deep-dive-media/k1-versions.txt k1-hang-deep-dive-media/k1-depth-544-htp-vs-5090.webp; do curl -s -o /dev/null -w "%{http_code} $f\n" https://artifacts.ilish-ruler.ts.net/k1/$f; done
