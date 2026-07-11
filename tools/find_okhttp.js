// find_okhttp.js — Scan Whoop app for OkHttp/Retrofit/networking classes
Java.perform(function () {
    console.log("[*] Scanning loaded classes...");

    var found = [];
    Java.enumerateLoadedClasses({
        onMatch: function (name) {
            // Look for OkHttp-related classes (obfuscated or not)
            if (name.indexOf("okhttp3") !== -1 ||
                name.indexOf("okhttp") !== -1 ||
                name.indexOf("OkHttp") !== -1 ||
                name.indexOf("Interceptor") !== -1 ||
                name.indexOf("retrofit") !== -1 ||
                name.indexOf("Retrofit") !== -1) {
                found.push(name);
            }
        },
        onComplete: function () {
            console.log("[*] Found " + found.length + " networking classes:");
            found.sort();
            for (var i = 0; i < found.length; i++) {
                console.log("  " + found[i]);
            }
            console.log("[*] Done.");
        }
    });
});
