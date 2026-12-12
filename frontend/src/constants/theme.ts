/**
 * Below are the colors that are used in the app. The colors are defined in the light and dark mode.
 * There are many other ways to style your app. For example, [Nativewind](https://www.nativewind.dev/), [Tamagui](https://tamagui.dev/), [unistyles](https://unistyl.es/), etc.
 */

import '@/global.css';

import { Platform } from 'react-native';

export const StylistaColors = {
  butterYellow: '#F3EEC8',
  coffeeBean: '#473835',
  sageGreen: '#A3B18A',
  background: '#FBF9EC',
  surface: '#FFFEF7',
  surfaceSoft: '#F7F4DF',
  textSecondary: '#70665D',
  border: '#DED7B7',
  error: '#A34343',
  errorBackground: '#F6E8E6',
  errorBorder: '#E4CFCC',
  success: '#54735A',
  successBackground: '#EAF0E8',
  warning: '#805F20',
  warningBackground: '#F5EFD7',
  overlay: 'rgba(71, 56, 53, 0.48)',
} as const;

export const Colors = {
  light: {
    text: StylistaColors.coffeeBean,
    background: StylistaColors.background,
    backgroundElement: StylistaColors.surface,
    backgroundSelected: StylistaColors.butterYellow,
    textSecondary: StylistaColors.textSecondary,
  },
  dark: {
    text: StylistaColors.coffeeBean,
    background: StylistaColors.background,
    backgroundElement: StylistaColors.surface,
    backgroundSelected: StylistaColors.butterYellow,
    textSecondary: StylistaColors.textSecondary,
  },
} as const;

export type ThemeColor = keyof typeof Colors.light & keyof typeof Colors.dark;

export const Fonts = Platform.select({
  ios: {
    /** iOS `UIFontDescriptorSystemDesignDefault` */
    sans: 'system-ui',
    /** iOS `UIFontDescriptorSystemDesignSerif` */
    serif: 'ui-serif',
    /** iOS `UIFontDescriptorSystemDesignRounded` */
    rounded: 'ui-rounded',
    /** iOS `UIFontDescriptorSystemDesignMonospaced` */
    mono: 'ui-monospace',
  },
  default: {
    sans: 'normal',
    serif: 'serif',
    rounded: 'normal',
    mono: 'monospace',
  },
  web: {
    sans: 'var(--font-display)',
    serif: 'var(--font-serif)',
    rounded: 'var(--font-rounded)',
    mono: 'var(--font-mono)',
  },
});

export const Spacing = {
  half: 2,
  one: 4,
  two: 8,
  three: 16,
  four: 24,
  five: 32,
  six: 64,
} as const;

export const BottomTabInset = Platform.select({ ios: 50, android: 80 }) ?? 0;
export const MaxContentWidth = 800;
