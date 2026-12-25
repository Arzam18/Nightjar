#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BUILD_TARGET="${BUILD_TARGET:-android}"
OUT="${OUT:-}"

verify_sha() {
    local expected="$1" file="$2"
    if [[ ! -f "$file" ]]; then
        echo "ERROR: required repository asset is missing: $file" >&2
        exit 2
    fi
    if ! printf '%s  %s\n' "$expected" "$file" | sha256sum --check --status; then
        echo "ERROR: SHA-256 mismatch for $file" >&2
        exit 2
    fi
    echo "Verified $file"
}

# These are the exact data paths and hashes recorded by SOURCE-SHA256.txt.
# Keep the network and the ending databases from the repository unchanged.
verify_sha d3b7ba63f027174a8fb2f184f77acea6eb1ef0903e47533723045eaa9539b4c9 net/selected.nnue
verify_sha 0e73549f7c14d5aae0f526a7be5e16d2e0a50ed7e242e9fbf71cbb49b1b66bd8 net/Quartet.bin
verify_sha d541190f484250fd54768a08c91ca995a04620eadad78116705c5650e02bc880 net/Locks.bin
verify_sha e4aed45328ae6188fc25699e3d80633f85b3e40dbe0ad5af9de4f76d435d0a6b net/kpk.bin
verify_sha 1a143a2fd16dae3cd7d6de1459c1742a8058bc3f904b24077cca32703c2d6223 net/major.bin

python3 - <<'PY'
import pathlib, struct
p = pathlib.Path('net/selected.nnue')
raw = p.read_bytes()
if len(raw) < 40:
    raise SystemExit('NNUE file is shorter than its 40-byte header')
ident, hidden, buckets, heads, qa, qb, step, checksum = struct.unpack('<8s6iQ', raw[:40])
expected = (b'NJUE06', 1024, 16, 8, 255, 160)
actual = (ident.rstrip(b'\0'), hidden, buckets, heads, qa, qb)
if actual != expected:
    raise SystemExit(f'Unexpected network header: {actual!r}')
print(f'Network header OK: NJUE06, width={hidden}, buckets={buckets}, heads={heads}, step={step}, bytes={len(raw)}')
PY

mkdir -p build bin

if [[ "$BUILD_TARGET" == "android" ]]; then
    : "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the extracted Android NDK r27c directory}"
    CXX="${CXX:-$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++}"
    [[ -x "$CXX" ]] || { echo "ERROR: Android API 24 compiler not found: $CXX" >&2; exit 2; }
    VERSION='1.0 Falcon Classic Android ARM64 NEON'
    OUT="${OUT:-bin/Nightjar-Falcon-Android-ARM64-NEON}"
    TARGET_FLAGS=(-march=armv8-a+simd -mtune=generic -static-libstdc++ -Wl,-z,max-page-size=16384)
elif [[ "$BUILD_TARGET" == "linux" ]]; then
    CXX="${CXX:-g++}"
    command -v "$CXX" >/dev/null 2>&1 || { echo "ERROR: C++ compiler not found: $CXX" >&2; exit 2; }
    VERSION='1.0 Falcon Classic Linux ARM64 NEON test'
    OUT="${OUT:-bin/Nightjar-Falcon-Linux-ARM64-NEON-test}"
    TARGET_FLAGS=(-march=armv8-a+simd -mtune=generic)
else
    echo "ERROR: BUILD_TARGET must be 'android' or 'linux'" >&2
    exit 2
fi

printf 'Compiler: %s\nTarget: %s\n' "$CXX" "$BUILD_TARGET"
"$CXX" --version | head -n 1

cat > build/arm64-tag.hpp <<EOF_TAG
#define NJ_VERSION "$VERSION"
EOF_TAG

cat > build/arm64-embedded.s <<'EOF_ASM'
.section .rodata,"a",%progbits
.balign 64
.global nightjar_weights
nightjar_weights:
.incbin "net/selected.nnue"
.global nightjar_end
nightjar_end:
.balign 64
.global nj_pawn_ending
nj_pawn_ending:
.incbin "net/kpk.bin"
.balign 64
.global nj_major_ending
nj_major_ending:
.incbin "net/major.bin"
.balign 64
.global nj_quartet
nj_quartet:
.incbin "net/Quartet.bin"
.global nj_quartet_end
nj_quartet_end:
.balign 64
.global nj_locks
nj_locks:
.incbin "net/Locks.bin"
.global nj_locks_end
nj_locks_end:
EOF_ASM

DEFINES=(
    -DNJ_EVALCACHE -DNJ_LOOKAHEAD -DNJ_CHALLENGE -DNJ_GROUPS
    -DNJ_SPARSE -DNJ_FUSED -DNJ_QUARTET -DNJ_LOCKS -DNJ_COMPASS
    -DNJ_HORIZON -DNJ_ANGLES -DNJ_XRAY
    -DNJ_WIDTH=1024 -DNJ_BUCKETS=16 -DNJ_RECIPE=3752
)
COMMON=(
    -std=c++20 -O3 "${TARGET_FLAGS[@]}"
    -DNDEBUG -fno-math-errno -ffp-contract=fast
    -ffunction-sections -fdata-sections -pthread
    -Isrc -include build/arm64-tag.hpp
    "${DEFINES[@]}"
    -Wl,--gc-sections -Wl,-z,relro -Wl,-z,now
)
if [[ "$BUILD_TARGET" == "android" ]]; then
    COMMON+=(-Wl,--build-id=none)
fi

"$CXX" "${COMMON[@]}" \
    src/board.cpp src/eval.cpp src/platform.cpp src/search.cpp src/uci.cpp \
    build/arm64-embedded.s -o "$OUT"

if [[ ! -s "$OUT" ]]; then
    echo "ERROR: compiler did not produce $OUT" >&2
    exit 2
fi

file "$OUT"
if [[ "$BUILD_TARGET" == "android" ]]; then
    readelf -h "$OUT" | grep -q 'AArch64' || { echo 'ERROR: output is not an AArch64 ELF' >&2; exit 2; }
    readelf -l "$OUT" | grep -q '/system/bin/linker64' || { echo 'ERROR: Android Bionic linker was not selected' >&2; exit 2; }
    if readelf -d "$OUT" | grep -q 'libc++_shared.so'; then
        echo 'ERROR: output unexpectedly depends on libc++_shared.so' >&2
        exit 2
    fi
    echo "Android ARM64 API 24 ELF validated: $OUT"
else
    readelf -h "$OUT" | grep -q 'AArch64' || { echo 'ERROR: output is not an AArch64 ELF' >&2; exit 2; }
    echo "Native Linux ARM64 test executable built: $OUT"
fi

sha256sum "$OUT"
