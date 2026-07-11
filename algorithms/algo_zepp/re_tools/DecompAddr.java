import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.*;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.*;
import ghidra.util.task.ConsoleTaskMonitor;
import java.io.*;
import java.util.*;

public class DecompAddr extends GhidraScript {
    DecompInterface dec; ConsoleTaskMonitor mon; String outdir; long base;
    Set<Long> seen = new HashSet<>(); PrintWriter idx;
    public void run() throws Exception {
        long[] offs = {0x31408L,0x30124L,0x306bcL,0x30824L,0x313a8L,0x36988L,0x36688L,0x2cae8L,0x2cdc8L,0x2ccccL};
        base = currentProgram.getImageBase().getOffset();
        outdir = "/root/zepp_re/decomp2"; new File(outdir).mkdirs();
        dec = new DecompInterface(); dec.openProgram(currentProgram);
        mon = new ConsoleTaskMonitor();
        idx = new PrintWriter(new FileWriter(outdir+"/index.txt"));
        idx.println("# imagebase=0x"+Long.toHexString(base));
        for (long o: offs) decompAt(base+o, 2);
        idx.close();
        println("DECOMP2 DONE");
    }
    void decompAt(long a, int depth) throws Exception {
        if (seen.contains(a)) return; seen.add(a);
        Address addr = toAddr(a);
        Function f = getFunctionAt(addr);
        if (f==null) f = getFunctionContaining(addr);
        if (f==null) f = createFunction(addr, null);
        if (f==null) { idx.println("NOFUNC @"+Long.toHexString(a)); return; }
        DecompileResults res = dec.decompileFunction(f, 150, mon);
        if (res!=null && res.decompileCompleted()) {
            String c = res.getDecompiledFunction().getC();
            String nm = f.getName();
            PrintWriter w = new PrintWriter(new FileWriter(outdir+"/"+nm+"_"+Long.toHexString(a)+".c"));
            w.print(c); w.close();
            idx.println("OK "+nm+" @"+Long.toHexString(a)+" ("+c.length()+"B)");
            if (depth>0) for (Function c2: f.getCalledFunctions(mon)) {
                String n2=c2.getName();
                if (n2.startsWith("_")||n2.equals("memcpy")||n2.equals("memset")||n2.equals("malloc")||n2.equals("free")||n2.startsWith("__")) continue;
                decompAt(c2.getEntryPoint().getOffset(), depth-1);
            }
        } else idx.println("FAIL @"+Long.toHexString(a));
    }
}
