# Physical Android Device Connection & Smoke Test Guide

## 1. Preparing Your Android Phone (No Root Required)

1. Open **Settings → About phone** and tap **Build number** 7 times to enable **Developer options**.
2. Open **Settings → System → Developer options** and enable **USB debugging**.
3. Connect the phone to your Windows PC using a data-capable USB cable.
4. Unlock the phone and tap **Allow** on the *"Allow USB debugging?"* prompt.

## 2. Verifying Device & Recording Hardware Specs

```powershell
$adb = "C:\Users\marat\AppData\Local\Android\Sdk\platform-tools\adb.exe"
& $adb devices
& $adb shell getprop ro.product.model
& $adb shell getprop ro.hardware
& $adb shell getprop ro.build.version.release
& $adb shell getprop ro.build.version.sdk
& $adb shell getprop ro.product.cpu.abi
```

## 3. Installing & Running EdgeASR (Offline)

1. Install the debug APK:
   ```powershell
   & $adb install -r mobile\app\build\outputs\apk\debug\app-debug.apk
   ```
2. Turn on **Airplane Mode** (or disable Wi-Fi/mobile data) to verify 100% offline inference.
3. Launch **EdgeASR**, select `Dynamic INT8 + INT8 Embeddings`, and tap **Run Bundled Test Audio (sample.wav)**.
4. Repeat with **Compact FP32 ONNX (Reference)**.

## 4. Capturing Logs, Memory & Benchmark Results

```powershell
& $adb logcat -d -s EdgeASR
& $adb shell dumpsys meminfo com.edgeasr.app
& $adb pull /sdcard/Android/data/com.edgeasr.app/files/results results/mobile/
```

## 5. Pushing External Model Variants (Phase 7B)

```powershell
& $adb shell mkdir -p /sdcard/Android/data/com.edgeasr.app/files/models
& $adb push data/android_staged_models/<model_id> /sdcard/Android/data/com.edgeasr.app/files/models/
```
