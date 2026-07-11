import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.*;
import ghidra.program.model.listing.*;
import ghidra.util.task.ConsoleTaskMonitor;
import java.io.*;
import java.util.*;

public class DecompileFuncs extends GhidraScript {
    public void run() throws Exception {
        String[] targets = {
          "csRunSleepAlgo","isCurrentMinuteSleepByHrAndActive","isLongSleepValidByHrStatistics",
          "coreAlgoForGetSleepTime","csSleepFiltering","cSSetSleepResultOfLastThirtyDays",
          "adjust_stage_free","adjust_stage_free_segment","adjust_stage_patr","adjust_stage_qsort",
          "adjust_stage_result","adjust_stage_segment_filter","cs_activity_process","cs_step_data_process",
          "Java_com_xiaomi_hm_health_dataprocess_DataAnalysis_initData",
          "Java_com_xiaomi_hm_health_dataprocess_DataAnalysis_initHRData",
          "Java_com_xiaomi_hm_health_dataprocess_DataAnalysis_processData",
          "Java_com_xiaomi_hm_health_dataprocess_DataAnalysis_getData"
        };
        String outdir = System.getenv("GH_OUT");
        if (outdir==null) outdir="/root/zepp_re/decomp";
        new File(outdir).mkdirs();
        DecompInterface dec = new DecompInterface();
        dec.openProgram(currentProgram);
        ConsoleTaskMonitor mon = new ConsoleTaskMonitor();
        FunctionManager fm = currentProgram.getFunctionManager();
        Map<String,Function> all = new HashMap<>();
        for (Function f : fm.getFunctions(true)) all.put(f.getName(), f);
        PrintWriter idx = new PrintWriter(new FileWriter(outdir+"/index.txt"));
        Set<String> done = new HashSet<>();
        for (String name : targets) {
            Function f = all.get(name);
            if (f==null) { for (String k: all.keySet()) if (k.contains(name)) { f=all.get(k); break; } }
            if (f==null) { idx.println("MISSING "+name); continue; }
            if (done.contains(f.getName())) continue;
            done.add(f.getName());
            DecompileResults res = dec.decompileFunction(f, 120, mon);
            if (res!=null && res.decompileCompleted()) {
                String c = res.getDecompiledFunction().getC();
                PrintWriter w = new PrintWriter(new FileWriter(outdir+"/"+f.getName()+".c"));
                w.print(c); w.close();
                idx.println("OK "+name+" -> "+f.getName()+".c ("+c.length()+" bytes)");
            } else idx.println("FAIL "+name);
        }
        idx.close();
        println("DECOMP DONE -> "+outdir);
    }
}
