# Bevel RE — Sub-agent brief

Goal: reconstruct Bevel's on-device scoring formulas from Ghidra-decompiled Swift, port to Python.

## Files (in this dir, /home/user/git/whoop/algorithms/bevel_re/)
- `bevel_closure.c` — 180 decompiled functions: the 2 daily-score calculators + their callees (2 levels deep). Functions delimited by `// ===== <addr>  size=<n>  <name>`.
- `bevel_closure_index.txt` — addr / size / name list.
- `bevel_calc.c` — the top-level calculator functions (ScoreCalculator.swift, SleepCalculator.swift, EnergyBank, etc.)
- `FINDINGS.md` — the data model: which inputs feed each score (verified from Swift reflection metadata).
- `resolve_dat.py` — resolve a virtual address to the double/float stored there in the binary:
  `python3 -c "import resolve_dat as r; print(r.dbl(0x1042bd5c0))"`  → reads constant tables.
- `sections.txt` — section map (paddr vaddr size) used by resolve_dat.
- Binary: `/home/user/git/whoop/bevel/extracted/Payload/Superset.app/Superset` (arm64). Use `r2` for raw disasm of any address: `r2 -q -c 's 0x100122168; pdf' <binary>` when decompile is too noisy.

## Decompile quirks (IMPORTANT)
- Constants appear inline either as decimals (`50.0`, `* 0.3`) OR as 16-hex-digit IEEE754 doubles
  (`0x3fd3333333333333` = 0.3). Decode hex doubles: `struct.unpack('<d', struct.pack('<Q', 0x3fd3333333333333))[0]`.
- **Constant TABLES** are loaded from `_DAT_<addr>` / `_UNK_<addr>` into local arrays — resolve each 8-byte slot
  with `resolve_dat.dbl(addr)`. These tables hold the per-component WEIGHTS. Example already found:
  table @0x1042bd5c0 = [0.05,0.1,0.0,0.05,0.0,0.09,0.0,0.07,0.0,0.03,0.0,0.06,0.0,0.1].
- Score aggregators follow the pattern: `score = baseline (e.g. 50.0); for each component: score += weight*deviation; clamp [1,100]`.
- Swift uses swiftself/error regs; Ghidra shows `param_2` as the data struct, fields at `+0x30`,`+0x38`,`+0x40`.
- Ignore retain/release/bridgeObject/chkstk/swift_* noise. Focus on float math and DAT tables.

## Deliverable per agent
1. A markdown doc: inputs, the exact formula with resolved constants, confidence level per part.
2. A Python function porting it (pure, takes the documented inputs → score). Put in this dir.
3. Note explicitly where decompile was ambiguous (we validate against real Whoop ground-truth data later).
