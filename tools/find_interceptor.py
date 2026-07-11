#!/usr/bin/env python3
"""Find obfuscated OkHttp RealInterceptorChain in Whoop APK."""

from androguard.core.apk import APK
from androguard.core.dex import DEX
import zipfile, sys

apk_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/whoop.apk"

print(f"Analyzing {apk_path}...")
with zipfile.ZipFile(apk_path) as zf:
    dex_names = [n for n in zf.namelist() if n.endswith(".dex")]
    print(f"Found {len(dex_names)} dex files")

    for dex_name in sorted(dex_names):
        print(f"\n--- {dex_name} ---")
        data = zf.read(dex_name)
        try:
            dex = DEX(data)
        except Exception as e:
            print(f"  Error: {e}")
            continue

        for cls in dex.get_classes():
            name = cls.get_name()

            # Look for classes with proceed method that takes Request-like param
            for method in cls.get_methods():
                mname = method.get_name()
                proto = str(method.get_descriptor())

                # RealInterceptorChain.proceed takes a Request and returns Response
                if mname == "proceed" and "Response" in proto:
                    print(f"  FOUND proceed->Response: {name}.{mname}{proto}")

                # Also look for intercept(Chain) methods (Interceptor implementations)
                if mname == "intercept" and "Chain" in proto:
                    src = name.replace("L", "").replace(";", "").replace("/", ".")
                    print(f"  interceptor: {src}.{mname}{proto}")

print("\nDone.")
