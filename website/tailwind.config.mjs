import typography from '@tailwindcss/typography';

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./src/**/*.{astro,html,js,jsx,md,mdx,ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Inter"', 'system-ui', '-apple-system', 'sans-serif'],
        serif: ['"Lora"', 'Georgia', 'serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      colors: {
        ink: '#0b0d12',
        paper: '#fafaf7',
        accent: '#b91c1c',     // poker red — for callouts + highlights
        muted: '#6b7280',
        rule: '#e6e3da',
      },
      typography: ({ theme }) => ({
        DEFAULT: {
          css: {
            color: theme('colors.ink'),
            a: { color: theme('colors.accent'), textDecoration: 'underline' },
            'h1,h2,h3': { color: theme('colors.ink') },
            code: { color: theme('colors.ink') },
          },
        },
      }),
    },
  },
  plugins: [typography],
};
