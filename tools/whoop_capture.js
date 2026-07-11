// whoop_capture.js — Capture ALL HTTPS traffic (HTTP/2)
// Saves raw binary to files using Frida's native write

var OUTPUT_DIR = "/data/local/tmp/whoop_traffic/";
var counter = 0;

var mod = Process.findModuleByName("libssl.so");
var exps = mod.enumerateExports();
function findExp(n) { for (var i=0;i<exps.length;i++) if(exps[i].name===n) return exps[i].address; return null; }

// Native file functions from libc
var libc = Process.findModuleByName("libc.so");
var libcExps = libc.enumerateExports();
function findLibc(n) { for (var i=0;i<libcExps.length;i++) if(libcExps[i].name===n) return libcExps[i].address; return null; }
var nOpen = new NativeFunction(findLibc("open"), 'int', ['pointer', 'int', 'int']);
var nWrite = new NativeFunction(findLibc("write"), 'int', ['int', 'pointer', 'int']);
var nClose = new NativeFunction(findLibc("close"), 'int', ['int']);

function saveRaw(name, buf, len) {
    var path = Memory.allocUtf8String(name);
    var fd = nOpen(path, 0x241, 0o666); // O_WRONLY|O_CREAT|O_TRUNC
    if (fd >= 0) {
        nWrite(fd, buf, len);
        nClose(fd);
    }
}

var sslWriteAddr = findExp("SSL_write");
var sslReadAddr = findExp("SSL_read");
console.log("[+] SSL_write: " + sslWriteAddr);
console.log("[+] SSL_read:  " + sslReadAddr);

Interceptor.attach(sslWriteAddr, {
    onEnter: function(args) { this.buf = args[1]; this.len = args[2].toInt32(); },
    onLeave: function(retval) {
        var n = retval.toInt32();
        if (n <= 0) return;
        counter++;
        // ASCII preview
        var preview = "";
        try {
            var bytes = new Uint8Array(ArrayBuffer.wrap(this.buf, Math.min(n, 300)));
            for (var i = 0; i < bytes.length; i++)
                preview += (bytes[i] >= 32 && bytes[i] < 127) ? String.fromCharCode(bytes[i]) : ".";
        } catch(e) {}
        console.log(">>> #" + counter + " UP (" + n + "b) " + preview.substring(0, 200));
        saveRaw(OUTPUT_DIR + Date.now() + "_" + counter + "_UP.bin", this.buf, n);
    }
});

Interceptor.attach(sslReadAddr, {
    onEnter: function(args) { this.buf = args[1]; },
    onLeave: function(retval) {
        var n = retval.toInt32();
        if (n <= 0) return;
        counter++;
        var preview = "";
        try {
            var bytes = new Uint8Array(ArrayBuffer.wrap(this.buf, Math.min(n, 300)));
            for (var i = 0; i < bytes.length; i++)
                preview += (bytes[i] >= 32 && bytes[i] < 127) ? String.fromCharCode(bytes[i]) : ".";
        } catch(e) {}
        console.log("<<< #" + counter + " DN (" + n + "b) " + preview.substring(0, 200));
        saveRaw(OUTPUT_DIR + Date.now() + "_" + counter + "_DN.bin", this.buf, n);
    }
});

console.log("[+] Capture active — navigate in Whoop app to generate traffic");
