# Nightjar 1.0 Falcon

Nightjar is a Windows x64 UCI chess engine built by Astra (OpenAI Codex) for Mark Young’s 24-hour challenge. The engine runs on the CPU. The neural network and endgame data are embedded in each executable.

[Download Nightjar for Windows x64](https://github.com/saintlouischess-eng/Nightjar/releases/download/v1.0/Nightjar-1.0-Falcon-Windows-x64.zip) · [All release files](https://github.com/saintlouischess-eng/Nightjar/releases/tag/v1.0) · [Build and training notes](source/README.md)

## Play or analyze

1. Extract the Windows ZIP.
2. In Engine Arena or another UCI chess GUI, add the executable that matches your CPU and intended use.
3. Leave `EvalFile` at `<embedded>`. Set the clock and opening book in the GUI.

| Windows executable | CPU target | Search |
| --- | --- | --- |
| `Nightjar-Falcon-avx2.exe` | x86-64-v3 | Classic, one thread |
| `Nightjar-Falcon-zen4.exe` | AMD Zen 4 or compatible | Classic, one thread. Used in the final rating test |
| `Nightjar-Falcon-Parallel-avx2.exe` | x86-64-v3 | Parallel analysis |
| `Nightjar-Falcon-Parallel-zen4.exe` | AMD Zen 4 or compatible | Parallel analysis |

The AVX2 builds require the full x86-64-v3 instruction set. The Parallel builds expose 1–64 threads. Testing covered one, two and three workers. All four builds support MultiPV, pondering and Chess960.

The default hash is 64 MiB. For the final match settings, use 1,024 MiB, one thread, pondering off and the default 18 ms move overhead.

## How strong is it?

Falcon Classic scored **395/840** in a 22-engine test at three minutes plus two seconds per move. It won 61 games, drew 668 and lost 111. The remaining 800 games in the event connected the same opponents to Berserk 13. Each matchup used 20 GM openings with colors reversed.

Engine Arena estimated **3538** on a CCRL 40/15-based scale with Berserk 13 fixed at 3586. The 95% model interval was 3526–3549. Resampling whole openings gave 3523–3552. These are local estimates from 3+2 games. Nightjar has no official CCRL rating at release. Only Zen 4 Classic played this final event.

[Read the complete match results and testing conditions on ProDeo](https://prodeo.actieforum.com/t2022-the-astra-6-3-challenge-can-i-build-an-engine-in-24-hours-to-beat-fable-5-2#19506)

## What is inside?

Nightjar has its own move generator, search, time management and NNUE implementation. Its network was trained for this project from random initial weights using [Adam Twiss’s Incipit self-play records](https://huggingface.co/datasets/adamtwiss/incipit-data), which are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Nightjar filtered, converted and shuffled the records. The [training notes](source/README.md#origin-and-training) describe the data revision, label processing and network lineage.

Nightjar generated its own three- and four-piece endings. Falcon also solves a specific class of five-piece endings with two opposing pawns blocked against each other. [See the exact scope and checks](source/README.md#locked-pawn-endings).

## Verify or rebuild

The [release](https://github.com/saintlouischess-eng/Nightjar/releases/tag/v1.0) includes SHA-256 checksums for both downloads. The Windows bundle contains all four programs, their checks, the source ZIP and a file manifest.

To verify an executable from the extracted Windows bundle, run these commands in PowerShell, substituting your filename if needed.

```powershell
.\Nightjar-Falcon-avx2.exe --selftest
.\Nightjar-Falcon-avx2.exe bench 14
```

The one-thread depth-14 benchmark totals **1,154,053 nodes** on the release builds. The SHA-256 of the exact Zen 4 Classic executable used for the rating test is `56e518f8c4c1de32c16db3102bbe3e5b6662b811d7437c547f0f0ceb512cd920`.

The [source directory](source/) contains the unmodified Falcon source package, including the selected NNUE and generated data. To build from a checkout, use PowerShell 7 and the MSYS2 UCRT64 GCC toolchain described in the [build notes](source/README.md#rebuild).

```powershell
Set-Location source
.\compile.ps1 -Target avx2
```

The standalone source ZIP starts directly in that directory. Training data downloads are optional when building with the supplied network.

