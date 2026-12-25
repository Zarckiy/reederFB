/**
 * Точка входа отдельного Angular 21 приложения «Редактор общего словаря reederFB».
 */

import { bootstrapApplication } from '@angular/platform-browser';
import { appConfig } from './app/app.config';
import { App } from './app/app';

bootstrapApplication(App, appConfig).catch((err) => console.error(err));
