#!/usr/bin/env bash
# Download the DROID 1.0.1 files of the 16 evaluation observations (LeRobot copy cadene/droid_1.0.1 at a pinned
# revision; DROID is CC-BY-4.0 upstream), sha256-checked, into ${COSMOS3_POLICY_DATA:-./data}/droid101, then cut the
# observations with prepare_droid.py into ${COSMOS3_POLICY_DATA:-./data}/samples. The shipped sample in
# code/tt_cosmos3_policy/samples needs no download.
set -euo pipefail
DEST="${COSMOS3_POLICY_DATA:-./data}/droid101"
REPO="https://huggingface.co/datasets/cadene/droid_1.0.1/resolve/56b622ac23335c2bb5909e1e3c72416033c65acf"

sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {  # fetch <sha256> <path in the dataset>
  local sum="$1" rel="$2"
  mkdir -p "$(dirname "$DEST/$rel")"
  if [ -f "$DEST/$rel" ] && [ "$(sha256 "$DEST/$rel")" = "$sum" ]; then
    echo "ok      $rel"; return
  fi
  curl -fL --retry 3 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} -o "$DEST/$rel.part" "$REPO/$rel"
  [ "$(sha256 "$DEST/$rel.part")" = "$sum" ] || { echo "sha256 mismatch: $rel" >&2; rm -f "$DEST/$rel.part"; exit 1; }
  mv "$DEST/$rel.part" "$DEST/$rel"; echo "fetched $rel"
}

fetch 410a90ae3dae52d3a1b88e4054a4e81764b67cfa27453a991834c89dd3a245a9 meta/episodes.jsonl
fetch b914f7970ce0a682f17fd23ec0c0468f9c7390f92e161172ced302e286fd259d data/chunk-000/episode_000001.parquet
fetch ab1564d86de01c366d03e019d28f9f3702a7b08bec0f73d44028966a68c5f7a8 videos/chunk-000/observation.images.wrist_left/episode_000001.mp4
fetch bbaa42e9a946e33dc1864667e080f9c837cd17922771bc9470ee318269a19c7e videos/chunk-000/observation.images.exterior_1_left/episode_000001.mp4
fetch 29b3517f4cc72cbbda4e227fd6bfc3bd71127598d8bcd749fa8f5cf1b62c3efd videos/chunk-000/observation.images.exterior_2_left/episode_000001.mp4
fetch d6a7811f357e0a373f12d77d094cad0351fdb1e6b2a5bd6272fa40095f99b508 data/chunk-000/episode_000002.parquet
fetch 38b3138ee89786de0fb9318a690929a95012c8481d2b2c892fe54753cc8b81ee videos/chunk-000/observation.images.wrist_left/episode_000002.mp4
fetch d4a8a801c6b2b92b42a33a8d04530bebc1d013c9d60bdca80fdfb70c831837c2 videos/chunk-000/observation.images.exterior_1_left/episode_000002.mp4
fetch 9fb15665ed11cd7ee1735157cf3c21ed2dc80e6f4afb59aa84eb358a316851be videos/chunk-000/observation.images.exterior_2_left/episode_000002.mp4
fetch d204c2327aa9a2a7e705e3e5db0ebc5f0985a2a15163ea80ccead86aef6ff5d7 data/chunk-000/episode_000003.parquet
fetch f296dcd7c2003563d7eaa0df2de021126e265ea1e77663eb6d4ca997bb96fefb videos/chunk-000/observation.images.wrist_left/episode_000003.mp4
fetch 2b43269a13a9eb7eeccddedad14171013068e13a7a7028a034d986c7acf5299d videos/chunk-000/observation.images.exterior_1_left/episode_000003.mp4
fetch 05c56321f2db9c1e107b58fb12b62889cc16ea4f81c6a158f55a53e63aed23d8 videos/chunk-000/observation.images.exterior_2_left/episode_000003.mp4
fetch 914d3afb3786172d26d97dd49abb02748b22eb75d8cbdf3f87a9001f063a752d data/chunk-000/episode_000007.parquet
fetch ac73491b06921f45482c75f4df75006f7f21938edba86f9e0dfe39f4b88871f9 videos/chunk-000/observation.images.wrist_left/episode_000007.mp4
fetch 646204a42435e16e03e3c4609562a94708dd942262c838874dbfca477455bc67 videos/chunk-000/observation.images.exterior_1_left/episode_000007.mp4
fetch 09a0cd14de7b936d69869335f5b6eab194fe3d0f18d197a74733fb7ceeafa383 videos/chunk-000/observation.images.exterior_2_left/episode_000007.mp4
fetch cf6e668ff0a2f3ff39813b24a3d872431f1f84b4ffa4d230158360aed213118c data/chunk-000/episode_000008.parquet
fetch 207e42d89a5a7c4f55521087cc91038f85746f0dd394de8e7e924f007cabb6fc videos/chunk-000/observation.images.wrist_left/episode_000008.mp4
fetch ddfa3324ab282bb8941b0e89200489ec54df9b8c8b2569af5afc0a4f73fd606f videos/chunk-000/observation.images.exterior_1_left/episode_000008.mp4
fetch adad8fa7bb9863f0098a8d94bb7d1a76c1ae46389a9ff8afbcd083a050c42cb6 videos/chunk-000/observation.images.exterior_2_left/episode_000008.mp4
fetch 919c804ed82252b74edde80d6fe635232041161ecb1461b96bb52290641244ed data/chunk-000/episode_000009.parquet
fetch 6b89eaa1fd410a3bc7cf59e0ac0def0322d368beab0fa2e5cae770441d497582 videos/chunk-000/observation.images.wrist_left/episode_000009.mp4
fetch e256ceaba34305bd4b70fd2aa62ac7e098f84347aa89e2e9f3fe0aafd0a57e3a videos/chunk-000/observation.images.exterior_1_left/episode_000009.mp4
fetch 16c6ec08068cc77b9c3cd3fdc0f679be58762a6d6d294e23874fc82180d1554d videos/chunk-000/observation.images.exterior_2_left/episode_000009.mp4
fetch 903c140ef608336c37795a8c3b1e9174d69d0123a48270f97716d772053355dc data/chunk-000/episode_000010.parquet
fetch 243b8c708c80b96f9333aeda744712d40c1afccdc5ec0eea72141ed54be0fce5 videos/chunk-000/observation.images.wrist_left/episode_000010.mp4
fetch 56c693a382525cea27bfae0edd1fd854ad83d9579070a036abd07f37fe074fd3 videos/chunk-000/observation.images.exterior_1_left/episode_000010.mp4
fetch 0f16b0ece2d96df9a04f07f6a4692437c0ef73a4a2396eec9870482f30b8c559 videos/chunk-000/observation.images.exterior_2_left/episode_000010.mp4
fetch 8166efd15badfd809c10d6dff9af1f4e5cbbb26bb6bd1d2ff72a07e42e079ff0 data/chunk-000/episode_000011.parquet
fetch 75d7c25613ccd3478f6acd0af855668e71a00f248d1fef9471ac4c8f09c91f11 videos/chunk-000/observation.images.wrist_left/episode_000011.mp4
fetch 137a9ef3bed6d25f81fd451b6535d1aaff993d464e1a5209a0f4e1e3eca09733 videos/chunk-000/observation.images.exterior_1_left/episode_000011.mp4
fetch c358511f8edfc893291812ae21a6532708b3c1e578f8a74a0961ed5713dc7cab videos/chunk-000/observation.images.exterior_2_left/episode_000011.mp4
fetch f2fc61c38204846a43f6ba4cea8098b41c49bba2b47094e4b931d1ff7fc3857b data/chunk-000/episode_000012.parquet
fetch 75b5633325af84612eaf86f6b1b1b3db4b2a50e58f5394d5ff73dc7e811c166e videos/chunk-000/observation.images.wrist_left/episode_000012.mp4
fetch a4ed111871073b6856871d7bc44bd884f18af9d514fd7357f6ddaa20aacd6753 videos/chunk-000/observation.images.exterior_1_left/episode_000012.mp4
fetch c15c16cd667fe55f950998d506ce7c38e00a2016980e5e19b600cb67e7ec3799 videos/chunk-000/observation.images.exterior_2_left/episode_000012.mp4
fetch d7b9d200621be53730e55449652e0f37e56cbdd65fbba1a59abcdea23d3704b2 data/chunk-000/episode_000013.parquet
fetch 294cb31a209f711fb432d975828c66c5bcf3d41c2517342b287c6930163ad173 videos/chunk-000/observation.images.wrist_left/episode_000013.mp4
fetch 3e8d6aecc1cc0de0b1ad5e6c75e08749dc6f7b53e462791cf6a50f98c56681d6 videos/chunk-000/observation.images.exterior_1_left/episode_000013.mp4
fetch 06ae29d042fc32d31e047e1fd7db4bd2464311634c2982dc922264dab7208f71 videos/chunk-000/observation.images.exterior_2_left/episode_000013.mp4
fetch 139a4407449fcbf276ef99af71b05d846413a30d4f8381c1ca9aac9c16955e8f data/chunk-000/episode_000014.parquet
fetch a4390919fe0454253ca9b0cdd622c45d1deb37bdf572b3b660a6c806c66357ba videos/chunk-000/observation.images.wrist_left/episode_000014.mp4
fetch a8ae9e6f914852bfb3058a4c4b229d22e02cb28b05adfb15ef190b117c7049b5 videos/chunk-000/observation.images.exterior_1_left/episode_000014.mp4
fetch 23ae3079f8632f017f4d6a33c8e86a905e3500892bb2fd6f53ac9828f710f3d0 videos/chunk-000/observation.images.exterior_2_left/episode_000014.mp4
fetch 36a6601b47519d4695a2f1810d3c9e34474233edfa04e6d12bd417d8e94fde05 data/chunk-000/episode_000015.parquet
fetch e7bc1eff78e3be920c0170d235b5dc33dec7b1c718d4074fa999e27a8783ec35 videos/chunk-000/observation.images.wrist_left/episode_000015.mp4
fetch 5fb40848b2dcb6ca95b75cb91c51f954a07f81c4c9757c825f14454012dde54a videos/chunk-000/observation.images.exterior_1_left/episode_000015.mp4
fetch e3e85e72ffbf78b67910b9e9ce037e5ad2b5334382f69a1a0e35b8cab3b7c34e videos/chunk-000/observation.images.exterior_2_left/episode_000015.mp4
fetch 75a3879690a641e6421484e840223c95bd6e3d627dd85ca93f22decfc84f08cc data/chunk-000/episode_000016.parquet
fetch a6d0bdb7a2b3f65e635a60003b99cc5877c17ef5101e7fc74210571077023f98 videos/chunk-000/observation.images.wrist_left/episode_000016.mp4
fetch cb741d4fe949807a13416ad4a0ce251d5a397800f459bac5096677ce9ade7253 videos/chunk-000/observation.images.exterior_1_left/episode_000016.mp4
fetch 9683237bd3e12c30f9081cd293cd5cc7a16522d606cb60a535aa33c300146de3 videos/chunk-000/observation.images.exterior_2_left/episode_000016.mp4
fetch 40a7c0ad64dbac0851cd320e6c9868587c2a27a72bf53a74bf364343709bf944 data/chunk-000/episode_000017.parquet
fetch 4c8e48a9212b19e88e359b0c3a2f2419d9f807b3a6f84d551b3a1bb26232094a videos/chunk-000/observation.images.wrist_left/episode_000017.mp4
fetch 6e856a4432421c0d176e366f8a539d4dd12c411040478d83e0fcbbe8dca30e79 videos/chunk-000/observation.images.exterior_1_left/episode_000017.mp4
fetch 74b2e0b105698a477b76d75e701871c24ffceeef29f59e63708621ba651729db videos/chunk-000/observation.images.exterior_2_left/episode_000017.mp4
fetch 88256378f0445f0e9ae41405f0dbc4f75a2a2bc6dd2a61ba7fb37f7f63606d00 data/chunk-000/episode_000018.parquet
fetch 29489668d23c60f1eaa6cf1248979760ac3b44f00805e5418ca3ee28c50ca47e videos/chunk-000/observation.images.wrist_left/episode_000018.mp4
fetch 18dea629c64f92783c1da68a988f29ecb8e18b05effef49e0bee9cfcf79bc99d videos/chunk-000/observation.images.exterior_1_left/episode_000018.mp4
fetch f1eef63ffbb873593eab2f83842b1f01b3252a9ed125cc9d560be1042f89ee51 videos/chunk-000/observation.images.exterior_2_left/episode_000018.mp4
fetch a5949c25ffaf09a8219598a56a9229f1c228e8126e1b3e9d58e04545b854f520 data/chunk-000/episode_000019.parquet
fetch bc776d6998bca03ee647cb6aead9240d717e58d6cefb87966ce4c97066e75215 videos/chunk-000/observation.images.wrist_left/episode_000019.mp4
fetch 174b219ac9e2815346eecd4e7c588edbd5638dcbc6154fb950cbeba7cafe5852 videos/chunk-000/observation.images.exterior_1_left/episode_000019.mp4
fetch e4c2e0fc96bca519278885697c0d7a5afd9b35e1e6cf33ee30b95b97adad209f videos/chunk-000/observation.images.exterior_2_left/episode_000019.mp4

python3 "$(dirname "$0")/prepare_droid.py" --root "$DEST" --out "${COSMOS3_POLICY_DATA:-./data}/samples"
