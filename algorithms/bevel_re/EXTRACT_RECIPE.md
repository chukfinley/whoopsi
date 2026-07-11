# Remote Ghidra extraction recipe (for sub-agents)

A fully-analyzed Ghidra project of the Bevel binary lives on the remote host `claudecode`
(`ssh root@claudecode`, no password). Reuse it — do NOT re-analyze (that took an hour).

## Locating a function by its Swift source-file or method-name string
The binary is stripped; functions are `FUN_<addr>`. Ghidra DID label C-strings, including
Swift source filenames (`Foo.swift`) and method-name metadata. Functions that reference a
`Foo.swift` string are defined in Foo.swift. Use this to locate.

## Recipe — write a postScript, run it isolated, pull results
1. Write your Ghidra Java script LOCALLY, e.g. `/tmp/MyScript.java` (public class name == filename).
   IMPORTANT OSGi gotcha: put EACH script ALONE in its own dir (a 2nd .java in the dir poisons the
   whole bundle and fails to compile). Use `ghidra.program.model.symbol.*`, `ghidra.app.decompiler.*`.
2. Copy + run (isolated dir, reuse saved project, NO re-analysis):
   ```
   ssh root@claudecode 'mkdir -p /root/myx'
   scp /tmp/MyScript.java root@claudecode:/root/myx/
   ssh root@claudecode 'cd /root/bevel/ghidra_12.1.2_PUBLIC; export MAXMEM=12G; \
     ./support/analyzeHeadless /root/bevel/proj BevelProj -process Superset -noanalysis \
     -scriptPath /root/myx -postScript MyScript.java 2>&1 | grep -iE "<your markers>|ERROR REPORT SCRIPT"'
   ```
3. Have your script write output to `/tmp/out.c` on the remote, then `scp root@claudecode:/tmp/out.c /tmp/`.

## Reusable scripts (already on remote / in this dir)
- `SwiftFileXrefs.java` pattern: find `*.swift` filename string symbols matching a regex, decompile all
  functions that reference them. Adapt the regex to your target (e.g. `Workout|Strain|Calorie|TDEE`).
- `CallClosure.java` pattern: given seed function addresses, decompile their callees 2 levels deep.
- The decompiled closure of the 2 daily-score calculators is already local: `bevel_closure.c`.

## Decoding constants
- `resolve_dat.py` (this dir): `python3 -c "import resolve_dat as r; print(r.dbl(0x1042bd5c0))"` reads the
  double stored at a vaddr. Constant TABLES (per-component weights) are loaded from `_DAT_<addr>`.
- Inline hex doubles: `struct.unpack('<d', struct.pack('<Q', 0x3fd3333333333333))[0]` = 0.3.
- Raw disasm when decompile is noisy: `r2 -q -c 's 0x<addr>; pdf' <binary>` (binary path in AGENT_BRIEF.md).

## Deliverable
Per target: a `<name>.md` (inputs + formula + resolved constants + confidence) and a `<name>.py`
(pure Python port) in /home/user/git/whoop/algorithms/bevel_re/.
