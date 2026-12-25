# Nightjar 1.0 Falcon Classic

Nightjar is a native Windows x64 UCI chess engine. This single-search-thread build contains its own NNUE and generated three-piece data. The executable also contains four-piece endings generated with Nightjar's own retrograde solver. The release solver reads no third-party chess tables. An independent verification build compared outcomes with Syzygy. For a full data reconstruction, run ./build-endgames.ps1 once in a clean unpacked source tree.

## Locked pawn endings

This is Raptor with the same neural weights, search settings and an additional exact endgame region. The new version can use these results at the root and inside its ordinary search. The table covers two kings, opposing pawns directly blocked against one another, and one additional knight, bishop, rook or queen of either color. It does not cover all five-piece endings. Positions with castling or en passant rights are excluded.

I found the weakness in game 342 of the earlier Horizon match. The implementation contains no game position, move list or prescribed move from that game. The fixed pawns cannot move forward. Any capture leads to a known four-piece ending. Nightjar generated outcomes and distances to the next reset or mate using its own legal moves and earlier tables. A separate research checker compared 28,628,235 indexed positions to Syzygy for outcomes and verified 281,380,294 legal successor transitions for distance. Symmetry and basic legality filtering do not prove historical reachability. No external table or reader is linked.

The earlier match scores belong to the versions actually played. This release has a distinct program hash and UCI identity. Run the supplied build-endgames.ps1 from a clean source folder for a data reconstruction.

## Play

Select the executable in Engine Arena or another UCI interface. Leave EvalFile set to the embedded default. This build uses one search thread, supports Chess960, MultiPV and pondering, and needs no GPU to play. The Zen 4 build is for AMD Zen 4 or a compatible newer processor. The AVX2 target requires x86-64-v3. Chess games, calibration data and saved UCI settings are managed by your GUI.

## Rebuild

Use PowerShell 7 and the MSYS2 UCRT64 GCC toolchain. The project uses GCC 16 and the path C:/msys64/ucrt64/bin. Update that path in the scripts if your toolchain lives elsewhere. Run one build at a time in this folder.

    ./compile.ps1
    ./bin/Nightjar-Falcon-zen4.exe --version
    ./bin/Nightjar-Falcon-zen4.exe --selftest
    ./bin/Nightjar-Falcon-zen4.exe bench 14
    ./compile.ps1 -Target avx2

### Android ARM64 NEON

The repository also includes a separate Android Bionic build. It targets ARMv8-A Advanced SIMD (NEON), Android API 24, and uses the same NJUE06 network and embedded endgame databases as Falcon Classic. It does not enable DotProd or require a CPU-specific instruction extension beyond baseline AArch64 NEON.

GitHub Actions builds the Android executable with Android NDK r27c. The `native-arm64-test` job separately builds and runs the engine on a native ARM64 Linux runner; its self-test compares the optimized NNUE evaluator with Nightjar's scalar reference and checks move generation and embedded ending data.

The Android build requires these exact repository files, relative to this `source` directory:

- `net/selected.nnue` — SHA-256 `d3b7ba63f027174a8fb2f184f77acea6eb1ef0903e47533723045eaa9539b4c9`
- `net/Quartet.bin` — SHA-256 `0e73549f7c14d5aae0f526a7be5e16d2e0a50ed7e242e9fbf71cbb49b1b66bd8`
- `net/Locks.bin` — SHA-256 `d541190f484250fd54768a08c91ca995a04620eadad78116705c5650e02bc880`

`net/kpk.bin` and `net/major.bin` are also embedded and checked against the hashes in `SOURCE-SHA256.txt`. The build stops if any required data is missing or has a different hash; it never downloads or substitutes network data.

The local build script can be run on an Ubuntu host after extracting NDK r27c:

    ANDROID_NDK_HOME=/path/to/android-ndk-r27c tools/build-arm64.sh

It produces `bin/Nightjar-Falcon-Android-ARM64-NEON`, a direct UCI executable rather than an APK. The script uses one non-PGO optimized build because the Android Bionic binary cannot be executed directly on an x64 build host.

Compiler metadata and profile-guided optimization can change executable hashes. Check the network hash in configuration.json, self-test, root moves and node counts instead. The optional -Parallel switch enables a separate build for analysis. That executable has a distinct UCI identity. The challenge uses Classic.

## Origin and training

The rules, legal move generator, search, move ordering, clock management, endgame solvers, NNUE architecture, CUDA optimizer and UCI implementation were developed for Nightjar. Raptor continues the Vesper model trained for this project from random weights. It began from that Nightjar checkpoint at batch 1,572,864. I expanded each existing contact to four direction bins, introduced 4,608 neutral king-screen rows, verified the unchanged layers and restarted the optimizer. No third-party chess engine weights were imported. Its hidden layer has 1,024 channels per side, 16 king regions and 8 material-dependent readouts. The chosen export was batch 786,432 of 786,432 in this stage, using 16,384 positions per batch. The complete lineage received 38,654,705,664 position visits through that point. Repeated visits are included. The network contains an average of five late floating-point parameter sets from the same training run. I averaged before rounding the coefficients. See validation/average.json for their hashes. The unrounded input arrays are retained separately from this package. For retraining, run tools/late-state.ps1 with the training name and target batch count alongside the optimizer. Then compile train/late_export.cpp as a C++20 program and supply the last exported network, the late-state folder and a fresh output path. A separate NumPy pass reproduced the stored parameters.

The training positions are from [Incipit self-play data by Adam Twiss](https://huggingface.co/datasets/adamtwiss/incipit-data) under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/), revision 6c3a702d5ac202a37027193b91b7f4ab76f09a3c. Nightjar filtered, converted and shuffled the published records, retaining the common cal2 evaluation scale. The fit pool contained 3,129,815,060 available records before block alignment, with three separate shards held out. Positions may transpose across games. These are samples, not a count of unique boards.

For a new training attempt, use Python with NumPy, MSVC and the CUDA Toolkit. Create the bin, logs, build, net and data directories. Run train/fetch.ps1 for each stage from 1 to 5. Compile train/pack.cpp using the same GCC toolchain and put pack.exe in bin. Run python tools/expand-data.py 5. For this training run, first compile train/distance.cpp into bin/distance.exe and run python tools/future-labels.py. The fit labels include within-game smoothing of later available scores. No validation labels were smoothed. For a fresh run, first train the original Nightjar parent with tools/vesper.ps1. The archived source digest in the continuation script refers to the original optimizer checkpoint, which stays in the local research files. Running on different hardware can yield a different hash. To continue from your own newly trained Nightjar parent, supply -NewNightjarParent to the continuation script. The trainer still checks the parent shape, training seed, record order and final step. Run tools/raptor.ps1 to train. This downloader is optional and uses a substantial amount of bandwidth and disk space. The selected network is included in this source package. GPU reduction order makes a fresh training run non-deterministic. The optional packing order in src/grouping.hpp is an exact permutation of the neurons. To reproduce the grouping profile, run python qa/horizon_ref.py net/selected.nnue build/activity.bin data/packed/c97_00.nj build/grouping.hpp.

The optional move-ordering model uses the same dataset. It learns only the relative order of non-captures. Rebuild it with g++ -O3 -std=c++20 -march=x86-64-v3 -Isrc train/compass.cpp src/board.cpp -o bin/compass.exe, then run

    bin/compass.exe build/compass_fit.hpp 2100000 data/d90_03.vf data/c97_12.vf data/cb27_14.vf data/c96_04.vf data/d89_11.vf data/c95_07.vf data/d88_19.vf data/c94_22.vf data/cb26_13.vf data/c93_08.vf data/d87_27.vf data/cb25_11.vf data/c97_17.vf data/d90_24.vf data/cb27_09.vf data/c96_12.vf data/c95_02.vf data/d89_27.vf

The candidate's own match results must be tied to the exact tested binary. Results obtained by an earlier Nightjar version are separate.
