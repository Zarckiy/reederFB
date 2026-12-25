/**
 * Конфигурация Capacitor для упаковки Angular 21 приложения reederFB в нативный Android APK.
 */

import type { CapacitorConfig } from '@capacitor/cli';

const config: CapacitorConfig = {
  appId: 'ru.reederfb.app',
  appName: 'reederFB',
  webDir: 'dist/reeder-fb/browser',
  android: {
    allowMixedContent: false,
    backgroundColor: '#0f1219',
  },
};

export default config;
