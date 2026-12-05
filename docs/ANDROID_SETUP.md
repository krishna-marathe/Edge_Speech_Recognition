# Android Toolchain Setup & Build Guide (`EdgeASR`)

## 1. Audited Local Toolchain (Windows)

- **Java / JDK**: Android Studio JBR **OpenJDK 21.0.9** (`C:\Program Files\Android\Android Studio\jbr`) — recommended for Gradle/AGP; system `java`/`javac` is `24.0.1`.
- **Android Studio**: Installed at `C:\Program Files\Android\Android Studio`.
- **Android SDK**: `C:\Users\marat\AppData\Local\Android\Sdk`
  - Installed platforms: `android-34`, `android-35`, `android-36`, `android-36.1`, `android-37.0`
  - Installed build-tools: `35.0.0`, `36.0.0`, `36.1.0`, `37.0.0`
- **Gradle Wrapper**: `mobile/gradlew.bat` (`Gradle 8.11.1`, AGP `8.7.3`, Kotlin `2.0.21`).
- **ADB**: `C:\Users\marat\AppData\Local\Android\Sdk\platform-tools\adb.exe` (`1.0.41`).

## 2. Reproducible Staging & Build Commands

1. **Generate reference fixtures (from repo root)**:
   ```powershell
   .\.venv\Scripts\python.exe scripts/generate_android_fixtures.py
   ```
2. **Stage Android models & DSP assets**:
   ```powershell
   .\.venv\Scripts\python.exe scripts/stage_android_models.py
   ```
   - Stages `dyn_int8_embed_int8` (`64.35 MB` mobile asset subset) and `fp32_compact` (`152.97 MB` mobile asset subset) + `manifest.json`, `sample.wav`, and `mel_filters_201x80.f32` into `mobile/app/src/main/assets/`.
3. **Build Debug APK**:
   ```powershell
   $env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
   cd mobile
   .\gradlew.bat assembleDebug --no-daemon
   ```
   - Output APK: `mobile/app/build/outputs/apk/debug/app-debug.apk` (`330,912,258` bytes / `330.91 MB`, bundling `dyn_int8_embed_int8`, `fp32_compact`, and `libonnxruntime.so` for `arm64-v8a`, `armeabi-v7a`, `x86_64`).
