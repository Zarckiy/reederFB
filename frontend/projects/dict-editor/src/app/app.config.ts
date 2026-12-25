/**
 * Базовая конфигурация отдельного Angular 21 приложения редактора словаря.
 */

import { ApplicationConfig, provideBrowserGlobalErrorListeners } from '@angular/core';

export const appConfig: ApplicationConfig = {
  providers: [provideBrowserGlobalErrorListeners()],
};
