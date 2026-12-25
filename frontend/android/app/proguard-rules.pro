# Правила R8 / ProGuard для релизной сборки reederFB (Google Play)

# Сохраняем собственные классы приложения, фоновый медиасервис и нативные мосты Capacitor.
-keep class ru.reederfb.app.** { *; }

# Сохраняем плагины и методы Capacitor, вызываемые через рефлексию из WebView.
-keep @com.getcapacitor.annotation.CapacitorPlugin class * { *; }
-keepclassmembers class * {
    @com.getcapacitor.PluginMethod <methods>;
}

# Сохраняем JNI-обёртки Microsoft ONNX Runtime (используются из libonnxruntime4j_jni.so).
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Сохраняем номера строк для понятных стектрейсов в отчётах Google Play Console.
-keepattributes SourceFile,LineNumberTable
