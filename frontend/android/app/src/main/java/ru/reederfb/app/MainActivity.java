package ru.reederfb.app;

import android.Manifest;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import com.getcapacitor.BridgeActivity;

/**
 * Главная активность Android-приложения reederFB.
 * Регистрирует нативный плагин SileroReaderPlugin до инициализации моста Capacitor
 * и запрашивает разрешение на уведомления (Android 13+) для медиаконтроллера на экране блокировки.
 */
public class MainActivity extends BridgeActivity {

    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(SileroReaderPlugin.class);
        super.onCreate(savedInstanceState);

        // На Android 13+ разрешение POST_NOTIFICATIONS необходимо для отображения
        // панели управления воспроизведением на экране блокировки.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                    != PackageManager.PERMISSION_GRANTED) {
                ActivityCompat.requestPermissions(
                        this,
                        new String[]{Manifest.permission.POST_NOTIFICATIONS},
                        1001
                );
            }
        }
    }
}
